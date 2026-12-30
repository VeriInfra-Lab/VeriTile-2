import VeriTile.Dist.Judgment
import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.TileLang.Scale.BlockTransferProgram
import VeriTile.TileLang.Scale.BlockTransferProgramMeta
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! UNSIGNED (#2596). Addendum `8207814199` items **B1b** and **B1c** regression and witness suite:

### Part 1 — B1b: Two-thread unsynchronized `T.put_block` / `T.get_block` W1 data race

- Builds a concrete 2-thread `Dist.Launch (Except String Cursor)` (`conflictLaunch`):
  - Thread 0 (`t0 = .thread ⟨0, [0]⟩ 0 0`, 1-thread block on rank 0) runs
    `Cursor.programWithPutBlock` executing `T.put_block(src[0], dst[0], 1, dst_pe=1)` — a W1 plain
    load of `⟨.global 0, "src", 0⟩` followed by a W1 plain store of `.of .int 42` to the shared
    symmetric global cell `dst0 = ⟨.global 1, "dst", 0⟩`.
  - Thread 1 (`t1 = .thread ⟨1, [0]⟩ 0 0`, 1-thread block on rank 1) runs
    `Cursor.programWithGetBlock` executing `T.get_block(dst[0], out[0], 1, src_pe=-1)` — a W1 plain
    load from the exact same cell `dst0 = ⟨.global 1, "dst", 0⟩` followed by a W1 plain store to
    `out0 = ⟨.global 1, "out", 0⟩`, with NO synchronization between `t0` and `t1`.
- Constructs an explicit executable 6-step `Dist.Run` (`conflict_run`) witnessing `t0`'s plain
  store to `dst0` (history index 3) and `t1`'s plain load from `dst0` (history index 5) with no
  happens-before edge between them (every event in the trace is a W1 plain access forming zero
  `SyncEdge`).
- Proves `two_thread_put_get_conflict_race : Dist.DataRace conflictLaunch conflictFinal.history`
  and `two_thread_put_get_conflict_not_drf : ¬ Dist.DRF conflictLaunch initMem`.
- Positive contrast (`two_thread_put_get_disjoint_no_conflict`): when `t1` reads from a disjoint
  cell `other0 = ⟨.global 1, "other", 0⟩`, one complete 10-step `Dist.Run` reaches `Dist.Complete`
  with `¬ Dist.DataRace disjointLaunch disjointFinal.history` and expected final cell values
  (this witnesses a single race-free run, not `Dist.DRF disjointLaunch initMem`).

### Part 2 — B1c: Multi-step `T.get_block` inside `T.serial` loops

- Exact concrete loop geometry: a **2-iteration** `for i in T.serial(2):` loop where each iteration
  issues `T.get_block(T.address_of(a[i * 4]), T.address_of(b[i * 4]), 2, src_pe=peer_rank)` on
  `.int` buffers (`c = 4` elements per 16-byte chunk) for thread 0 of a 2-thread block (`B = 2`),
  owning `GetBlockCut.elems 2 4 2 0 = [0, 1]` (**2 elements = 4 events per iteration × 2 iterations
  = 8 load/store events total**, at offsets `0, 1` in iteration `i = 0` and offsets `4, 5` in
  iteration `i = 1`).
- **Fail-closed baseline (`unroll_getBlock_stops_after_step0`)**: existing
  `Unroll.programWithGetBlock` (`#3109`) emits step 0 (first plain load) and then refuses the step-1
  continuation with `Unroll.scopeRefusal`, terminating at `.finish` on the next step.
- **Full multi-step multi-iteration witness (`unroll_getBlockMulti_full_trace`)**:
  `Unroll.programWithBlockTransfer` (`#3116`, `BlockTransferProgram`) drives all 8 load/store events
  across both iterations (checking every event, address, stored cell value) and terminates cleanly at
  `.finish`.
- **Negative control (`neg_getBlockMulti_rebind_still_refused`)**: `Unroll.exitAtWithBlockTransfer`
  still refuses any non-reserved user-variable mutation (alone or combined with `PutCut.reserved`
  progress bindings) and any `fixed`-set change with `Unroll.scopeRefusal`.
- **Symbolic metatheorem instantiations**: `FootprintSound` on `Unroll.threadLaunchWithBlockTransfer`
  / `Unroll.threadLaunchLibWithBlockTransfer`, frozen `Unroll.program` agreement via
  `Unroll.programWithBlockTransfer_eq_program`, `#axiomsClean`, and
  `#guard_msgs in #print_trust_assumptions: none`. -/

namespace VeriTile.Tests.TileScaleGetBlockRaceAndLoop
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Triton (MemCell TileDType)

/-! ## Part 1 (B1b): Two-Thread Unsynchronized `T.put_block` / `T.get_block` W1 Data Race -/

section B1b

private def cta0 : Cta := ⟨0, [0]⟩
private def cta1 : Cta := ⟨1, [0]⟩
private def t0 : Agent := .thread cta0 0 0
private def t1 : Agent := .thread cta1 0 0

private def worker0 : Worker :=
  ⟨{ mode := .tileScale, rounding := .triv, support := Ops.supportConservative, allocs := [], cta := cta0 },
    some (0, 0)⟩

private def worker1 : Worker :=
  ⟨{ mode := .tileScale, rounding := .triv, support := Ops.supportConservative, allocs := [], cta := cta1 },
    some (0, 0)⟩

private def sigLayout : Addr → Option Frontend.SignalRegion.Reading := fun _ => some .int32

private def reg (rank : Rank) (name : String) (shape : List Nat) (dtype : TileDType) : Expr.Scalar :=
  .region ⟨⟨.global rank, ⟨name⟩, 0⟩, Expr.denseAxes shape, dtype, Bool.false⟩

private def addr0 (b : Name) : Value :=
  .call `T.address_of [.pos (.index b [.atIndex (.integer 0)])]

private def srcAddr : Addr := ⟨.global 0, ⟨"src"⟩, 0⟩
private def dstAddr : Addr := ⟨.global 1, ⟨"dst"⟩, 0⟩
private def outAddr : Addr := ⟨.global 1, ⟨"out"⟩, 0⟩
private def otherAddr : Addr := ⟨.global 1, ⟨"other"⟩, 0⟩

private def frame0 : Expr.Frame :=
  { memory := .single default,
    fixed := [],
    floats := none,
    names := [(SyncCut.threadsName, .integer 1),
              (MemCut.ranksName, .integer 2),
              (`dst_pe, .integer 1),
              (`src, reg 0 "src" [4] .int),
              (`dst, reg 0 "dst" [4] .int)] }

private def frame1 : Expr.Frame :=
  { memory := .single default,
    fixed := [],
    floats := none,
    names := [(SyncCut.threadsName, .integer 1),
              (MemCut.ranksName, .integer 2),
              (`dst, reg 1 "dst" [4] .int),
              (`other, reg 1 "other" [4] .int),
              (`out, reg 1 "out" [4] .int)] }

private def putStmt : Statement :=
  .invoke `T.put_block [.pos (addr0 `src), .pos (addr0 `dst), .pos (.integer 1),
    .keyword `dst_pe (.ident `dst_pe)]

private def getConflictStmt : Statement :=
  .invoke `T.get_block [.pos (addr0 `dst), .pos (addr0 `out), .pos (.integer 1),
    .keyword `src_pe (.neg (.integer 1))]

private def getDisjointStmt : Statement :=
  .invoke `T.get_block [.pos (addr0 `other), .pos (addr0 `out), .pos (.integer 1),
    .keyword `src_pe (.neg (.integer 1))]

private def cellWrites : CellWrites where
  put := DistState.putCell
  read_same := DistState.cell_putCell
  read_other := fun s p q v h => DistState.cell_putCell_ne s h v
  local_frame := by intro s p v a; cases a <;> rfl
  commute := fun s p q u v h => DistState.putCell_commute s h u v

private def initMem : DistState :=
  DistState.putCell (DistState.putCell (.single default) srcAddr (.of .int 42))
    otherAddr (.of .int 99)

private def blockedProg (a : Agent) : AgentProgram (Except String Cursor) :=
  ⟨fun _ => ⟨a, fun _ => none, fun _ => ∅, fun _ => ∅⟩, fun _ _ => .finish⟩

private def start0 : Cursor := Cursor.start frame0 [putStmt]
private def start1Conflict : Cursor := Cursor.start frame1 [getConflictStmt]
private def start1Disjoint : Cursor := Cursor.start frame1 [getDisjointStmt]

/-- Concrete 2-thread launch with `t0` running `Cursor.programWithPutBlock` writing `dst0` and
`t1` running `Cursor.programWithGetBlock` reading the same cell `dst0` without synchronization. -/
noncomputable def conflictLaunch : Launch (Except String Cursor) where
  program a :=
    if a = t0 then Cursor.programWithPutBlock worker0 sigLayout
    else if a = t1 then Cursor.programWithGetBlock worker1 sigLayout
    else blockedProg a
  start a :=
    if a = t0 then some (.ok start0)
    else if a = t1 then some (.ok start1Conflict)
    else none
  symm r := r == ⟨"dst"⟩
  reach := .ownRank
  gridRank _ := 1
  abstractInitial _ := 0
  roster _ := none
  cells := cellWrites

/-- Disjoint 2-thread launch where `t1` reads `other0` instead of `dst0`. -/
noncomputable def disjointLaunch : Launch (Except String Cursor) :=
  { conflictLaunch with
    start := fun a =>
      if a = t0 then some (.ok start0)
      else if a = t1 then some (.ok start1Disjoint)
      else none }

private theorem t0_ne_t1 : t0 ≠ t1 := by decide
private theorem t1_ne_t0 : t1 ≠ t0 := by decide

private def e0Load : Emission := ⟨t0, .access .load srcAddr .plain, .noValue⟩
private def e0Store : Emission := ⟨t0, .access .store dstAddr .plain, .store (.of .int 42)⟩
private def e1LoadConflict : Emission := ⟨t1, .access .load dstAddr .plain, .noValue⟩
private def e1LoadDisjoint : Emission := ⟨t1, .access .load otherAddr .plain, .noValue⟩
private def e1StoreDisjoint : Emission := ⟨t1, .access .store outAddr .plain, .store (.of .int 99)⟩

-- Intermediate cursors for `t0` (put_block) and `t1` (get_block).
private def p0AfterLoad : Cursor :=
  (Cursor.start frame0 [] []).putNext putStmt 1 (some (.integer 42))

private def p0Done : Cursor :=
  (Cursor.start (p0AfterLoad.frame initMem) [] []).putDone

private def p1ConflictAfterLoad : Cursor :=
  (Cursor.start frame1 [] []).putNext getConflictStmt 1 (some (.integer 42))

private def p1DisjointAfterLoad : Cursor :=
  (Cursor.start frame1 [] []).putNext getDisjointStmt 1 (some (.integer 99))

private def p1DisjointDone : Cursor :=
  (Cursor.start (p1DisjointAfterLoad.frame initMem) [] []).putDone

private theorem put0_step0_cut (σ : DistState) :
    start0.cutAfterWithPutBlock worker0 sigLayout (start0.frame σ) =
      .ok (.emitGroup e0Load [] (PutCut.loadResult ((Cursor.start frame0 [] []).putNext putStmt 1))) := by
  rfl'

private theorem put0_step1_cut (σ : DistState) :
    p0AfterLoad.cutAfterWithPutBlock worker0 sigLayout (p0AfterLoad.frame σ) =
      .ok (.emitGroup e0Store [] fun _ => .ok p0Done) := by
  rfl'

private theorem get1_conflict_step0_cut (σ : DistState) :
    start1Conflict.cutAfterWithGetBlock worker1 sigLayout (start1Conflict.frame σ) =
      .ok (.emitGroup e1LoadConflict []
        (PutCut.loadResult ((Cursor.start frame1 [] []).putNext getConflictStmt 1))) := by
  rfl'

private theorem get1_disjoint_step0_cut (σ : DistState) :
    start1Disjoint.cutAfterWithGetBlock worker1 sigLayout (start1Disjoint.frame σ) =
      .ok (.emitGroup e1LoadDisjoint []
        (PutCut.loadResult ((Cursor.start frame1 [] []).putNext getDisjointStmt 1))) := by
  rfl'

private theorem get1_disjoint_step1_cut (σ : DistState) :
    p1DisjointAfterLoad.cutAfterWithGetBlock worker1 sigLayout (p1DisjointAfterLoad.frame σ) =
      .ok (.emitGroup e1StoreDisjoint [] fun _ => .ok p1DisjointDone) := by
  rfl'

private theorem put0_done_cut (σ : DistState) :
    p0Done.cutAfterWithPutBlock worker0 sigLayout (p0Done.frame σ) = .ok .finish := by
  rfl'

private theorem get1_disjoint_done_cut (σ : DistState) :
    p1DisjointDone.cutAfterWithGetBlock worker1 sigLayout (p1DisjointDone.frame σ) = .ok .finish := by
  rfl'

-- Generic helper: an empty-prefix cursor whose cut succeeds has an empty-footprint segment
-- returning the same memory.
private theorem seg_put_empty (p : Cursor) (σ : DistState)
    (hc : p.code = []) (hp : p.pending = none)
    {nx : Next (Except String Cursor)}
    (hcut : p.cutAfterWithPutBlock worker0 sigLayout (p.frame σ) = .ok nx) :
    ((Cursor.programWithPutBlock worker0 sigLayout).segment (.ok p)).agent = t0 ∧
    ((Cursor.programWithPutBlock worker0 sigLayout).segment (.ok p)).reads σ = ∅ ∧
    ((Cursor.programWithPutBlock worker0 sigLayout).segment (.ok p)).writes σ = ∅ ∧
    ((Cursor.programWithPutBlock worker0 sigLayout).segment (.ok p)).run σ = some σ ∧
    (Cursor.programWithPutBlock worker0 sigLayout).next (.ok p) σ = nx := by
  have hlp : p.localPrefix = .ok [] := by
    simp [Cursor.localPrefix, hc, Macro.anyNestedList]
  have heff : ∀ f, (p.effect worker0).run f = .ok f := fun f => by
    simp [Cursor.effect, hlp, hp, LocalWord.writeback, Fx.seq, Fx.ok, stmtsFx, bind, Except.bind]
  have hreads : (p.effect worker0).reads (p.frame σ) = ∅ := by
    simp [Cursor.effect, hlp, hp, LocalWord.writeback, Fx.seq, Fx.ok, stmtsFx]
  have hwrites : (p.effect worker0).writes (p.frame σ) = ∅ := by
    simp [Cursor.effect, hlp, hp, LocalWord.writeback, Fx.seq, Fx.ok, stmtsFx]
  refine ⟨rfl, ?_, ?_, ?_, ?_⟩
  · show (p.checkedEffectWithPutBlock worker0 sigLayout).reads (p.frame σ) = ∅
    simp [Cursor.checkedEffectWithPutBlock, Cursor.checkedEffectWith, Fx.seq, Fx.cond,
      hreads, heff, hcut, Fx.ok]
  · show (p.checkedEffectWithPutBlock worker0 sigLayout).writes (p.frame σ) = ∅
    simp [Cursor.checkedEffectWithPutBlock, Cursor.checkedEffectWith, Fx.seq, Fx.cond,
      hwrites, heff, hcut, Fx.ok]
  · show ((p.checkedEffectWithPutBlock worker0 sigLayout).run (p.frame σ)).toOption.map (·.memory) = some σ
    simp only [Cursor.checkedEffectWithPutBlock, Cursor.checkedEffectWith, Fx.seq, Fx.cond,
      heff, hcut, Fx.ok, bind, Except.bind, Option.map_some, Except.toOption]
    rfl
  · show (((p.effect worker0).run (p.frame σ) >>= p.cutAfterWithPutBlock worker0 sigLayout).toOption.getD .finish) = nx
    simp only [heff, hcut, bind, Except.bind]
    rfl

private theorem seg_get_empty (p : Cursor) (σ : DistState)
    (hc : p.codeWithGetBlock = []) (hp : p.pending = none)
    {nx : Next (Except String Cursor)}
    (hcut : p.cutAfterWithGetBlock worker1 sigLayout (p.frame σ) = .ok nx) :
    ((Cursor.programWithGetBlock worker1 sigLayout).segment (.ok p)).agent = t1 ∧
    ((Cursor.programWithGetBlock worker1 sigLayout).segment (.ok p)).reads σ = ∅ ∧
    ((Cursor.programWithGetBlock worker1 sigLayout).segment (.ok p)).writes σ = ∅ ∧
    ((Cursor.programWithGetBlock worker1 sigLayout).segment (.ok p)).run σ = some σ ∧
    (Cursor.programWithGetBlock worker1 sigLayout).next (.ok p) σ = nx := by
  have hlp : p.localPrefixWithGetBlock = .ok [] := by
    simp [Cursor.localPrefixWithGetBlock, hc, Macro.anyNestedList]
  have heff : ∀ f, (p.effectWithGetBlock worker1).run f = .ok f := fun f => by
    simp [Cursor.effectWithGetBlock, hlp, hp, LocalWord.writeback, Fx.seq, Fx.ok, stmtsFx, bind, Except.bind]
  have hreads : (p.effectWithGetBlock worker1).reads (p.frame σ) = ∅ := by
    simp [Cursor.effectWithGetBlock, hlp, hp, LocalWord.writeback, Fx.seq, Fx.ok, stmtsFx]
  have hwrites : (p.effectWithGetBlock worker1).writes (p.frame σ) = ∅ := by
    simp [Cursor.effectWithGetBlock, hlp, hp, LocalWord.writeback, Fx.seq, Fx.ok, stmtsFx]
  refine ⟨rfl, ?_, ?_, ?_, ?_⟩
  · show (p.checkedEffectWithGetBlock worker1 sigLayout).reads (p.frame σ) = ∅
    simp [Cursor.checkedEffectWithGetBlock, Fx.seq, Fx.cond, hreads, heff, hcut, Fx.ok]
  · show (p.checkedEffectWithGetBlock worker1 sigLayout).writes (p.frame σ) = ∅
    simp [Cursor.checkedEffectWithGetBlock, Fx.seq, Fx.cond, hwrites, heff, hcut, Fx.ok]
  · show ((p.checkedEffectWithGetBlock worker1 sigLayout).run (p.frame σ)).toOption.map (·.memory) = some σ
    simp only [Cursor.checkedEffectWithGetBlock, Fx.seq, Fx.cond, heff, hcut, Fx.ok,
      bind, Except.bind, Option.map_some, Except.toOption]
    rfl
  · show (((p.effectWithGetBlock worker1).run (p.frame σ) >>= p.cutAfterWithGetBlock worker1 sigLayout).toOption.getD .finish) = nx
    simp only [heff, hcut, bind, Except.bind]
    rfl

private theorem no_inFlight_of_noInit {h : Dist.History}
    (hno : ∀ x ∈ h, ∀ a t, Occurrence.event? x ≠ some (a, Event.initiate t)) (p : Addr) :
    ¬ InFlight (h.filterMap Occurrence.event?) p := by
  intro ⟨t, ht, _⟩
  unfold Transfer.pending at ht
  have hzero : (h.filterMap Occurrence.event?).countP (fun x => decide (x.2 = Event.initiate t)) = 0 := by
    rw [List.countP_eq_zero]
    intro ae hae
    simp only [decide_eq_true_eq]
    intro heq
    obtain ⟨x, hx, hxe⟩ := List.mem_filterMap.mp hae
    exact hno x hx ae.1 t (by rw [hxe]; cases ae; simp at heq; subst heq; rfl)
  rw [hzero] at ht
  omega

private theorem not_pendingFence_empty {m : Machine} {x : Emission} (hp : m.pending = []) :
    ¬ PendingFence m x := by
  intro h
  rcases h with ⟨old, hold, _⟩ | ⟨_, old, hold, _⟩ <;> simp [hp] at hold

private theorem fire_singleton {l : Launch (Except String Cursor)} {a : Agent}
    {m : Machine} {x : Emission} {mem : DistState} {v : Option MemCell}
    (hacc : x.event.AccessibleBy l.symm x.actor)
    (hnoInit : ∀ o ∈ m.history, ∀ a' t', Occurrence.event? o ≠ some (a', Event.initiate t'))
    (hp : m.pending = [])
    (hfire : Fire l m x mem [] v) :
    FireGroup l a m [x] ⟨mem, m.history ++ [.issued a x], []⟩ [v] :=
  .cons hacc (fun _ p _ _ => no_inFlight_of_noInit hnoInit p)
    (not_pendingFence_empty hp) hfire (.nil _)

private theorem step_empty_seg {l : Launch (Except String Cursor)}
    {s : Config (Except String Cursor)} {a : Agent} {p : Cursor}
    {nx : Next (Except String Cursor)}
    (hpc : s.pc a = some (.ready (.ok p)))
    (hseg : ((l.program a).segment (.ok p)).agent = a ∧
            ((l.program a).segment (.ok p)).reads s.mem = ∅ ∧
            ((l.program a).segment (.ok p)).writes s.mem = ∅ ∧
            ((l.program a).segment (.ok p)).run s.mem = some s.mem ∧
            (l.program a).next (.ok p) s.mem = nx) :
    step l s (.agent a)
      { s with history := s.history ++ [.segment a ∅ ∅],
               pc := Function.update s.pc a nx.cursor } := by
  obtain ⟨hag, hr, hw, hrun, hnx⟩ := hseg
  have hmv := step.segment (l := l) (s := s) (a := a) (pc := .ok p)
    (seg := (l.program a).segment (.ok p)) (mem := s.mem)
    hpc rfl hag (fun q hq => by rw [hr, hw] at hq; simp at hq) hrun
  simpa only [hr, hw, hnx] using hmv

private theorem step_fire_one {l : Launch (Except String Cursor)}
    {s : Config (Except String Cursor)} {a : Agent} {x : Emission}
    {k : List (Option MemCell) → Except String Cursor}
    {mem : DistState} {v : Option MemCell} {pc' : Except String Cursor}
    (hpc : s.pc a = some (.waiting x [] k))
    (hact : x.actor = a)
    (hacc : x.event.AccessibleBy l.symm x.actor)
    (hnoInit : ∀ o ∈ s.history, ∀ a' t', Occurrence.event? o ≠ some (a', Event.initiate t'))
    (hp : s.pending = [])
    (hfire : Fire l s.toMachine x mem [] v)
    (hcont : k [v] = pc') :
    step l s (.agent a)
      { mem := mem,
        history := s.history ++ [.issued a x],
        pending := [],
        pc := Function.update s.pc a (some (.ready pc')) } := by
  have hfg : FireGroup l a s.toMachine [x] ⟨mem, s.history ++ [.issued a x], []⟩ [v] :=
    fire_singleton hacc hnoInit hp hfire
  have hown : ∀ y ∈ [x], y.actor.within a := fun y hy => by
    simp only [List.mem_singleton] at hy
    subst hy; rw [hact]; cases a <;> simp [Agent.within, Agent.rankOf, Agent.cta?]
  have hmv := step.fire (l := l) (s := s) (a := a) hpc hown hfg
  simpa only [hcont] using hmv

private theorem initMem_src : initMem.cell srcAddr = .of .int 42 := by
  unfold initMem
  rw [DistState.cell_putCell_ne _ (by decide : srcAddr ≠ otherAddr), DistState.cell_putCell]

private theorem initMem_other : initMem.cell otherAddr = .of .int 99 := by
  unfold initMem
  rw [DistState.cell_putCell]

private def memAfterPut : DistState := DistState.putCell initMem dstAddr (.of .int 42)

private theorem memAfterPut_dst : memAfterPut.cell dstAddr = .of .int 42 :=
  DistState.cell_putCell initMem dstAddr (.of .int 42)

private theorem memAfterPut_other : memAfterPut.cell otherAddr = .of .int 99 := by
  unfold memAfterPut
  rw [DistState.cell_putCell_ne _ (by decide : otherAddr ≠ dstAddr)]
  exact initMem_other

private def conflictHistory : Dist.History :=
  [.segment t0 ∅ ∅,
   .issued t0 e0Load,
   .segment t0 ∅ ∅,
   .issued t0 e0Store,
   .segment t1 ∅ ∅,
   .issued t1 e1LoadConflict]

private def conflictSched : Schedule :=
  [.agent t0, .agent t0, .agent t0, .agent t0, .agent t1, .agent t1]

private theorem acc_src : e0Load.event.AccessibleBy conflictLaunch.symm e0Load.actor := by
  intro k p m hmem
  simp only [e0Load, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hmem
  obtain ⟨-, rfl, -⟩ := hmem
  exact ⟨trivial, Or.inl rfl⟩

private theorem acc_dst : e0Store.event.AccessibleBy conflictLaunch.symm e0Store.actor := by
  intro k p m hmem
  simp only [e0Store, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hmem
  obtain ⟨-, rfl, -⟩ := hmem
  exact ⟨trivial, Or.inr (by decide)⟩

private theorem acc_dst_t1 : e1LoadConflict.event.AccessibleBy conflictLaunch.symm e1LoadConflict.actor := by
  intro k p m hmem
  simp only [e1LoadConflict, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hmem
  obtain ⟨-, rfl, -⟩ := hmem
  exact ⟨trivial, Or.inl rfl⟩

private theorem acc_other_t1 : e1LoadDisjoint.event.AccessibleBy disjointLaunch.symm e1LoadDisjoint.actor := by
  intro k p m hmem
  simp only [e1LoadDisjoint, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hmem
  obtain ⟨-, rfl, -⟩ := hmem
  exact ⟨trivial, Or.inl rfl⟩

private theorem acc_out_t1 : e1StoreDisjoint.event.AccessibleBy disjointLaunch.symm e1StoreDisjoint.actor := by
  intro k p m hmem
  simp only [e1StoreDisjoint, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hmem
  obtain ⟨-, rfl, -⟩ := hmem
  exact ⟨trivial, Or.inl rfl⟩

/-- **B1b executable `Dist.Run` witness.** Thread 0 runs `T.put_block` (segment + plain load of
`src[0]` + segment + plain store of `42` to `dst[0]`), and thread 1 runs `T.get_block` (segment +
plain load from the same `dst[0]`) without any synchronization. -/
theorem conflict_run_exists :
    ∃ final : Config (Except String Cursor),
      Run conflictLaunch (conflictLaunch.initial initMem) conflictSched final ∧
      final.history = conflictHistory ∧
      final.mem = memAfterPut := by
  have hprog0 : conflictLaunch.program t0 = Cursor.programWithPutBlock worker0 sigLayout := by
    simp [conflictLaunch]
  have hprog1 : conflictLaunch.program t1 = Cursor.programWithGetBlock worker1 sigLayout := by
    simp [conflictLaunch, t1_ne_t0]
  -- Step 1: t0 segment 0
  have st1 := step_empty_seg (l := conflictLaunch) (s := conflictLaunch.initial initMem)
    (a := t0) (p := start0)
    (by simp [Launch.initial, conflictLaunch])
    (by rw [hprog0]; exact seg_put_empty start0 initMem rfl rfl (put0_step0_cut initMem))
  -- Step 2: t0 fires load src[0] -> 42
  set c1 : Config (Except String Cursor) :=
    { conflictLaunch.initial initMem with
      history := (conflictLaunch.initial initMem).history ++ [.segment t0 ∅ ∅],
      pc := Function.update (conflictLaunch.initial initMem).pc t0
        (Next.emitGroup e0Load [] (PutCut.loadResult ((Cursor.start frame0 [] []).putNext putStmt 1))).cursor }
  have st2 := step_fire_one (l := conflictLaunch) (s := c1) (a := t0) (x := e0Load)
    (k := PutCut.loadResult ((Cursor.start frame0 [] []).putNext putStmt 1))
    (mem := initMem) (v := some (.of .int 42)) (pc' := .ok p0AfterLoad)
    (by simp [c1, Next.cursor]) rfl acc_src
    (fun o ho a' t' => by
      simp [c1, Launch.initial] at ho; subst ho; simp [Occurrence.event?])
    rfl
    (by simpa [c1, Launch.initial, initMem_src] using
      Fire.load (l := conflictLaunch) (s := c1.toMachine) t0 srcAddr .plain)
    rfl
  -- Step 3: t0 segment 1
  set c2 : Config (Except String Cursor) :=
    { mem := initMem, history := c1.history ++ [.issued t0 e0Load], pending := [],
      pc := Function.update c1.pc t0 (some (.ready (.ok p0AfterLoad))) }
  have st3 := step_empty_seg (l := conflictLaunch) (s := c2) (a := t0) (p := p0AfterLoad)
    (by simp [c2])
    (by rw [hprog0]; exact seg_put_empty p0AfterLoad initMem rfl rfl (put0_step1_cut initMem))
  -- Step 4: t0 fires store dst[0] := 42
  set c3 : Config (Except String Cursor) :=
    { c2 with
      history := c2.history ++ [.segment t0 ∅ ∅],
      pc := Function.update c2.pc t0 (Next.emitGroup e0Store [] (fun _ => .ok p0Done)).cursor }
  have st4 := step_fire_one (l := conflictLaunch) (s := c3) (a := t0) (x := e0Store)
    (k := fun _ => .ok p0Done)
    (mem := memAfterPut) (v := none) (pc' := .ok p0Done)
    (by simp [c3, Next.cursor]) rfl acc_dst
    (fun o ho a' t' => by
      simp [c3, c2, c1, Launch.initial] at ho
      rcases ho with rfl | rfl | rfl <;> simp [Occurrence.event?, e0Load])
    rfl
    (Fire.store (l := conflictLaunch) (s := c3.toMachine) t0 dstAddr .plain (.of .int 42))
    rfl
  -- Step 5: t1 segment 0
  set c4 : Config (Except String Cursor) :=
    { mem := memAfterPut, history := c3.history ++ [.issued t0 e0Store], pending := [],
      pc := Function.update c3.pc t0 (some (.ready (.ok p0Done))) }
  have hpc1 : c4.pc t1 = some (.ready (.ok start1Conflict)) := by
    simp [c4, c3, c2, c1, Launch.initial, conflictLaunch, t1_ne_t0]
  have st5 := step_empty_seg (l := conflictLaunch) (s := c4) (a := t1) (p := start1Conflict)
    hpc1
    (by rw [hprog1]; exact seg_get_empty start1Conflict memAfterPut rfl rfl (get1_conflict_step0_cut memAfterPut))
  -- Step 6: t1 fires plain load of dst[0] -> reads 42 (unsynchronized!)
  set c5 : Config (Except String Cursor) :=
    { c4 with
      history := c4.history ++ [.segment t1 ∅ ∅],
      pc := Function.update c4.pc t1
        (Next.emitGroup e1LoadConflict []
          (PutCut.loadResult ((Cursor.start frame1 [] []).putNext getConflictStmt 1))).cursor }
  have st6 := step_fire_one (l := conflictLaunch) (s := c5) (a := t1) (x := e1LoadConflict)
    (k := PutCut.loadResult ((Cursor.start frame1 [] []).putNext getConflictStmt 1))
    (mem := memAfterPut) (v := some (.of .int 42)) (pc' := .ok p1ConflictAfterLoad)
    (by simp [c5, Next.cursor]) rfl acc_dst_t1
    (fun o ho a' t' => by
      simp only [c5, c4, c3, c2, c1, Launch.initial, List.nil_append, List.mem_append,
        List.mem_singleton] at ho
      rcases ho with ((((rfl | rfl) | rfl) | rfl) | rfl) <;>
        simp [Occurrence.event?, e0Load, e0Store])
    rfl
    (by simpa [c5, c4, memAfterPut_dst] using
      Fire.load (l := conflictLaunch) (s := c5.toMachine) t1 dstAddr .plain)
    rfl
  exact ⟨_, .cons st1 (.cons st2 (.cons st3 (.cons st4 (.cons st5 (.cons st6 (.nil _)))))), rfl, rfl⟩

/-- Every direct happens-before edge in a history containing only segments and W1 plain accesses is
necessarily intra-thread program order (no `RoundEdge`, `SyncEdge`, `CountingEdge`,
`BarrierCompletionEdge`, `QuietCompletionEdge`, or delivery edge can exist). -/
private theorem directHB_only_po {l : Launch (Except String Cursor)} {h : Dist.History}
    (hplain : ∀ o ∈ h, (∃ a R W, o = Occurrence.segment a R W) ∨
      (∃ a actor k p d, o = Occurrence.issued a ⟨actor, Event.access k p Mode.plain, d⟩))
    {p : Addr} {i j : Nat} (hd : DirectHB l h p i j) :
    ∃ a, (h[i]? >>= Occurrence.program?) = some a ∧ (h[j]? >>= Occurrence.program?) = some a := by
  obtain ⟨x, y, hx, hy, -, edge⟩ := hd
  have hxm : x ∈ h := List.mem_of_getElem? hx
  have hym : y ∈ h := List.mem_of_getElem? hy
  rcases edge with ⟨a, hxa, hya⟩ | hround | ⟨a, t, hinit, hdel⟩ |
      ⟨a, b, c, m, hex, hey, hrel, _, hsync⟩ | hcount | hbar | hquiet
  · exact ⟨a, by simp [hx, hxa], by simp [hy, hya]⟩
  · obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, hsrc, _⟩ := hround
    rw [hx] at hsrc
    rcases hplain x hxm with ⟨_, _, _, rfl⟩ | ⟨_, _, _, _, _, rfl⟩ <;> simp [Occurrence.event?] at hsrc
  · rcases hplain y hym with ⟨_, _, _, rfl⟩ | ⟨_, _, _, _, _, rfl⟩ <;> cases hdel
  · rcases hplain x hxm with ⟨_, _, _, rfl⟩ | ⟨_, _, k, q, _, rfl⟩
    · simp [Occurrence.event?] at hex
    · simp [Occurrence.event?] at hex
      subst hex
      cases k with
      | load => simp [Event.releaseOf?, AccessKind.writes] at hrel
      | store | update =>
        exact False.elim (not_syncEdge_of_plain (c := .word q)
          (.inl (by simp [Event.releaseOf?, AccessKind.writes])) hsync)
  · obtain ⟨_, _, _, _, _, _, _, _, _, _, hsrc, hbump, _⟩ := hcount
    rw [hx] at hsrc
    rcases hplain x hxm with ⟨_, _, _, rfl⟩ | ⟨_, _, _, _, _, rfl⟩
    · simp [Occurrence.event?] at hsrc
    · simp [Occurrence.event?] at hsrc
      obtain ⟨rfl, rfl⟩ := hsrc
      simp [Event.bump?] at hbump
  · obtain ⟨_, _, _, hdel⟩ := hbar.delivered
    rw [hx] at hdel
    rcases hplain x hxm with ⟨_, _, _, rfl⟩ | ⟨_, _, _, _, _, rfl⟩ <;> cases hdel
  · obtain ⟨_, _, _, hdel⟩ := hquiet.delivered
    rw [hx] at hdel
    rcases hplain x hxm with ⟨_, _, _, rfl⟩ | ⟨_, _, _, _, _, rfl⟩ <;> cases hdel

private theorem hb_only_po {l : Launch (Except String Cursor)} {h : Dist.History}
    (hplain : ∀ o ∈ h, (∃ a R W, o = Occurrence.segment a R W) ∨
      (∃ a actor k p d, o = Occurrence.issued a ⟨actor, Event.access k p Mode.plain, d⟩))
    {p : Addr} {i j : Nat} (hb : HB l h p i j) :
    ∃ a, (h[i]? >>= Occurrence.program?) = some a ∧ (h[j]? >>= Occurrence.program?) = some a := by
  induction hb with
  | single d => exact directHB_only_po hplain d
  | tail _ d ih =>
    obtain ⟨a1, hi, hm1⟩ := ih
    obtain ⟨a2, hm2, hj⟩ := directHB_only_po hplain d
    have ha : a1 = a2 := Option.some.inj (hm1.symm.trans hm2)
    subst ha
    exact ⟨a1, hi, hj⟩

private theorem conflictHistory_plain :
    ∀ o ∈ conflictHistory, (∃ a R W, o = Occurrence.segment a R W) ∨
      (∃ a actor k p d, o = Occurrence.issued a ⟨actor, Event.access k p Mode.plain, d⟩) := by
  intro o ho
  simp only [conflictHistory, List.mem_cons, List.not_mem_nil, or_false] at ho
  rcases ho with rfl | rfl | rfl | rfl | rfl | rfl
  · exact .inl ⟨t0, ∅, ∅, rfl⟩
  · exact .inr ⟨t0, t0, .load, srcAddr, .noValue, rfl⟩
  · exact .inl ⟨t0, ∅, ∅, rfl⟩
  · exact .inr ⟨t0, t0, .store, dstAddr, .store (.of .int 42), rfl⟩
  · exact .inl ⟨t1, ∅, ∅, rfl⟩
  · exact .inr ⟨t1, t1, .load, dstAddr, .noValue, rfl⟩

/-- **B1b W1 race witness.** In `conflictHistory`, `t0`'s W1 plain store to `dst0` (index 3) and
`t1`'s W1 plain load from `dst0` (index 5) form a `Dist.DataRace`. -/
theorem two_thread_put_get_conflict_race :
    DataRace conflictLaunch conflictHistory := by
  refine ⟨3, 5, .issued t0 e0Store, .issued t1 e1LoadConflict, dstAddr, .store, .load,
    .plain, .plain, by omega, rfl, rfl,
    by simp [Occurrence.access, e0Store, Event.accesses],
    by simp [Occurrence.access, e1LoadConflict, Event.accesses],
    Or.inl rfl, by simp [Mode.AtomicFor], ?_⟩
  intro hb
  obtain ⟨a, h3, h5⟩ := hb_only_po conflictHistory_plain hb
  have ha0 : a = t0 := Option.some.inj h3.symm
  have ha1 : a = t1 := Option.some.inj h5.symm
  exact t0_ne_t1 (ha0.symm.trans ha1)

/-- **B1b race-judgment refusal.** The unsynchronized two-thread `T.put_block` / `T.get_block`
conflict is refused by `Dist.DRF`. -/
theorem two_thread_put_get_conflict_not_drf :
    ¬ DRF conflictLaunch initMem := by
  intro hdrf
  obtain ⟨final, hrun, hhist, -⟩ := conflict_run_exists
  exact hdrf conflictSched final hrun (hhist ▸ two_thread_put_get_conflict_race)

/-! ### B1b Positive Contrast: Disjoint Cells Complete with Zero Data Race -/

private def memAfterBothDisjoint : DistState :=
  DistState.putCell memAfterPut outAddr (.of .int 99)

private def disjointHistory : Dist.History :=
  [.segment t0 ∅ ∅,
   .issued t0 e0Load,
   .segment t0 ∅ ∅,
   .issued t0 e0Store,
   .segment t0 ∅ ∅,
   .segment t1 ∅ ∅,
   .issued t1 e1LoadDisjoint,
   .segment t1 ∅ ∅,
   .issued t1 e1StoreDisjoint,
   .segment t1 ∅ ∅]

private def disjointSched : Schedule :=
  [.agent t0, .agent t0, .agent t0, .agent t0, .agent t0,
   .agent t1, .agent t1, .agent t1, .agent t1, .agent t1]

private theorem disjointHistory_no_race : ¬ DataRace disjointLaunch disjointHistory := by
  rintro ⟨i, j, x, y, p, k, k', m, m', hlt, hx, hy, hax, hay, -, -, hnhb⟩
  have hlen_j : j < 10 := by
    have := (List.getElem?_eq_some_iff.mp hy).1
    simpa [disjointHistory] using this
  have hlen_i : i < 10 := by omega
  have hpo : ∀ a, x.program? = some a → y.program? = some a → False := fun a hxa hya =>
    hnhb (.single ⟨x, y, hx, hy, hlt, Or.inl ⟨a, hxa, hya⟩⟩)
  interval_cases i <;> simp only [disjointHistory, List.getElem?_cons_zero,
    List.getElem?_cons_succ, Option.some.injEq] at hx <;> subst hx
  all_goals first
    | (cases k <;> cases m <;> simp [Occurrence.access] at hax; done)
    | (interval_cases j <;> simp only [disjointHistory, List.getElem?_cons_zero,
        List.getElem?_cons_succ, Option.some.injEq] at hy <;> subst hy
       all_goals first
         | omega
         | (cases k' <;> cases m' <;> simp [Occurrence.access] at hay; done)
         | (exact hpo t0 rfl rfl)
         | (exact hpo t1 rfl rfl)
         | (simp [Occurrence.access, e0Load, e0Store, e1LoadDisjoint, e1StoreDisjoint,
              Event.accesses] at hax hay
            obtain ⟨-, rfl, -⟩ := hax
            obtain ⟨-, hp, -⟩ := hay
            revert hp; decide))

/-- **B1b positive contrast.** When `t0` writes `dst0` and `t1` reads disjoint `other0` into
`out0`, one complete 10-step `Dist.Run` reaches `Dist.Complete` with zero `Dist.DataRace` and
writes `42` to `dst0` and `99` to `out0` (a single race-free run witness, not `Dist.DRF`). -/
theorem two_thread_put_get_disjoint_no_conflict :
    ∃ final : Config (Except String Cursor),
      Run disjointLaunch (disjointLaunch.initial initMem) disjointSched final ∧
      Complete final ∧
      ¬ DataRace disjointLaunch final.history ∧
      final.mem.cell dstAddr = .of .int 42 ∧
      final.mem.cell outAddr = .of .int 99 := by
  have hprog0 : disjointLaunch.program t0 = Cursor.programWithPutBlock worker0 sigLayout := by
    simp [disjointLaunch, conflictLaunch]
  have hprog1 : disjointLaunch.program t1 = Cursor.programWithGetBlock worker1 sigLayout := by
    simp [disjointLaunch, conflictLaunch, t1_ne_t0]
  have st1 := step_empty_seg (l := disjointLaunch) (s := disjointLaunch.initial initMem)
    (a := t0) (p := start0)
    (by simp [Launch.initial, disjointLaunch])
    (by rw [hprog0]; exact seg_put_empty start0 initMem rfl rfl (put0_step0_cut initMem))
  set c1 : Config (Except String Cursor) :=
    { disjointLaunch.initial initMem with
      history := (disjointLaunch.initial initMem).history ++ [.segment t0 ∅ ∅],
      pc := Function.update (disjointLaunch.initial initMem).pc t0
        (Next.emitGroup e0Load [] (PutCut.loadResult ((Cursor.start frame0 [] []).putNext putStmt 1))).cursor }
  have st2 := step_fire_one (l := disjointLaunch) (s := c1) (a := t0) (x := e0Load)
    (k := PutCut.loadResult ((Cursor.start frame0 [] []).putNext putStmt 1))
    (mem := initMem) (v := some (.of .int 42)) (pc' := .ok p0AfterLoad)
    (by simp [c1, Next.cursor]) rfl acc_src
    (fun o ho a' t' => by simp [c1, Launch.initial] at ho; subst ho; simp [Occurrence.event?])
    rfl
    (by simpa [c1, Launch.initial, initMem_src] using
      Fire.load (l := disjointLaunch) (s := c1.toMachine) t0 srcAddr .plain)
    rfl
  set c2 : Config (Except String Cursor) :=
    { mem := initMem, history := c1.history ++ [.issued t0 e0Load], pending := [],
      pc := Function.update c1.pc t0 (some (.ready (.ok p0AfterLoad))) }
  have st3 := step_empty_seg (l := disjointLaunch) (s := c2) (a := t0) (p := p0AfterLoad)
    (by simp [c2])
    (by rw [hprog0]; exact seg_put_empty p0AfterLoad initMem rfl rfl (put0_step1_cut initMem))
  set c3 : Config (Except String Cursor) :=
    { c2 with
      history := c2.history ++ [.segment t0 ∅ ∅],
      pc := Function.update c2.pc t0 (Next.emitGroup e0Store [] (fun _ => .ok p0Done)).cursor }
  have st4 := step_fire_one (l := disjointLaunch) (s := c3) (a := t0) (x := e0Store)
    (k := fun _ => .ok p0Done)
    (mem := memAfterPut) (v := none) (pc' := .ok p0Done)
    (by simp [c3, Next.cursor]) rfl acc_dst
    (fun o ho a' t' => by
      simp [c3, c2, c1, Launch.initial] at ho
      rcases ho with rfl | rfl | rfl <;> simp [Occurrence.event?, e0Load])
    rfl
    (Fire.store (l := disjointLaunch) (s := c3.toMachine) t0 dstAddr .plain (.of .int 42))
    rfl
  set c4 : Config (Except String Cursor) :=
    { mem := memAfterPut, history := c3.history ++ [.issued t0 e0Store], pending := [],
      pc := Function.update c3.pc t0 (some (.ready (.ok p0Done))) }
  have st5 := step_empty_seg (l := disjointLaunch) (s := c4) (a := t0) (p := p0Done)
    (by simp [c4])
    (by rw [hprog0]; exact seg_put_empty p0Done memAfterPut rfl rfl (put0_done_cut memAfterPut))
  set c5 : Config (Except String Cursor) :=
    { c4 with
      history := c4.history ++ [.segment t0 ∅ ∅],
      pc := Function.update c4.pc t0 Next.finish.cursor }
  have hpc1 : c5.pc t1 = some (.ready (.ok start1Disjoint)) := by
    simp [c5, c4, c3, c2, c1, Launch.initial, disjointLaunch, t1_ne_t0]
  have st6 := step_empty_seg (l := disjointLaunch) (s := c5) (a := t1) (p := start1Disjoint)
    hpc1
    (by rw [hprog1]; exact seg_get_empty start1Disjoint memAfterPut rfl rfl (get1_disjoint_step0_cut memAfterPut))
  set c6 : Config (Except String Cursor) :=
    { c5 with
      history := c5.history ++ [.segment t1 ∅ ∅],
      pc := Function.update c5.pc t1
        (Next.emitGroup e1LoadDisjoint []
          (PutCut.loadResult ((Cursor.start frame1 [] []).putNext getDisjointStmt 1))).cursor }
  have st7 := step_fire_one (l := disjointLaunch) (s := c6) (a := t1) (x := e1LoadDisjoint)
    (k := PutCut.loadResult ((Cursor.start frame1 [] []).putNext getDisjointStmt 1))
    (mem := memAfterPut) (v := some (.of .int 99)) (pc' := .ok p1DisjointAfterLoad)
    (by simp [c6, Next.cursor]) rfl acc_other_t1
    (fun o ho a' t' => by
      simp only [c6, c5, c4, c3, c2, c1, Launch.initial, List.nil_append, List.mem_append,
        List.mem_singleton] at ho
      rcases ho with (((((rfl | rfl) | rfl) | rfl) | rfl) | rfl) <;>
        simp [Occurrence.event?, e0Load, e0Store])
    rfl
    (by simpa [c6, c5, c4, memAfterPut_other] using
      Fire.load (l := disjointLaunch) (s := c6.toMachine) t1 otherAddr .plain)
    rfl
  set c7 : Config (Except String Cursor) :=
    { mem := memAfterPut, history := c6.history ++ [.issued t1 e1LoadDisjoint], pending := [],
      pc := Function.update c6.pc t1 (some (.ready (.ok p1DisjointAfterLoad))) }
  have st8 := step_empty_seg (l := disjointLaunch) (s := c7) (a := t1) (p := p1DisjointAfterLoad)
    (by simp [c7])
    (by rw [hprog1]; exact seg_get_empty p1DisjointAfterLoad memAfterPut rfl rfl (get1_disjoint_step1_cut memAfterPut))
  set c8 : Config (Except String Cursor) :=
    { c7 with
      history := c7.history ++ [.segment t1 ∅ ∅],
      pc := Function.update c7.pc t1 (Next.emitGroup e1StoreDisjoint [] (fun _ => .ok p1DisjointDone)).cursor }
  have st9 := step_fire_one (l := disjointLaunch) (s := c8) (a := t1) (x := e1StoreDisjoint)
    (k := fun _ => .ok p1DisjointDone)
    (mem := memAfterBothDisjoint) (v := none) (pc' := .ok p1DisjointDone)
    (by simp [c8, Next.cursor]) rfl acc_out_t1
    (fun o ho a' t' => by
      simp only [c8, c7, c6, c5, c4, c3, c2, c1, Launch.initial, List.nil_append, List.mem_append,
        List.mem_singleton] at ho
      rcases ho with (((((((rfl | rfl) | rfl) | rfl) | rfl) | rfl) | rfl) | rfl) <;>
        simp [Occurrence.event?, e0Load, e0Store, e1LoadDisjoint])
    rfl
    (Fire.store (l := disjointLaunch) (s := c8.toMachine) t1 outAddr .plain (.of .int 99))
    rfl
  set c9 : Config (Except String Cursor) :=
    { mem := memAfterBothDisjoint, history := c8.history ++ [.issued t1 e1StoreDisjoint], pending := [],
      pc := Function.update c8.pc t1 (some (.ready (.ok p1DisjointDone))) }
  have st10 := step_empty_seg (l := disjointLaunch) (s := c9) (a := t1) (p := p1DisjointDone)
    (by simp [c9])
    (by
      rw [hprog1]
      exact seg_get_empty p1DisjointDone memAfterBothDisjoint rfl rfl
        (get1_disjoint_done_cut memAfterBothDisjoint))
  refine ⟨_, .cons st1 (.cons st2 (.cons st3 (.cons st4 (.cons st5
    (.cons st6 (.cons st7 (.cons st8 (.cons st9 (.cons st10 (.nil _)))))))))),
    ⟨fun a => ?_, by simp [c9]⟩, ?_, ?_, ?_⟩
  · dsimp only
    by_cases h1 : a = t1
    · subst h1; simp [Next.cursor]
    · rw [Function.update_of_ne h1]
      by_cases h0 : a = t0
      · subst h0; simp [c9, c8, c7, c6, c5, t0_ne_t1, Next.cursor]
      · simp [c9, c8, c7, c6, c5, c4, c3, c2, c1, h1, h0, Launch.initial, disjointLaunch]
  · exact disjointHistory_no_race
  · show memAfterBothDisjoint.cell dstAddr = .of .int 42
    unfold memAfterBothDisjoint
    rw [DistState.cell_putCell_ne _ (by decide : dstAddr ≠ outAddr)]
    exact memAfterPut_dst
  · show memAfterBothDisjoint.cell outAddr = .of .int 99
    exact DistState.cell_putCell memAfterPut outAddr (.of .int 99)

end B1b

/-! ## Part 2 (B1c): Multi-Step `T.get_block` Inside `T.serial` Loops -/

section B1c

private def loopCta : Cta := ⟨1, [0]⟩

private def loopCtx (t : Nat) : Worker :=
  ⟨{ mode := .tileScale, rounding := .triv, support := Ops.supportConservative, allocs := [], cta := loopCta },
    some (0, t)⟩

private def loopLayout : Addr → Option Frontend.SignalRegion.Reading := fun _ => some .int32

private def loopGlobal (name : String) (shape : List Nat) (dtype : TileDType) : Expr.Scalar :=
  .region ⟨⟨.global 1, ⟨name⟩, 0⟩, Expr.denseAxes shape, dtype, Bool.false⟩

private def loopFrame : Expr.Frame :=
  { memory := .single default,
    fixed := [],
    floats := none,
    names := [(SyncCut.threadsName, .integer 2),
              (MemCut.ranksName, .integer 4),
              (`peer_rank, .integer 2),
              (`a, loopGlobal "a" [16] .int),
              (`b, loopGlobal "b" [16] .int)] }

private def addrIdx (b : Name) (idx : Value) : Value :=
  .call `T.address_of [.pos (.index b [.atIndex idx])]

/-- `T.get_block(T.address_of(a[i * 4]), T.address_of(b[i * 4]), 2, src_pe=peer_rank)` -/
private def loopGetStmt : Statement :=
  .invoke `T.get_block
    [.pos (addrIdx `a (.binary .mul (.ident `i) (.integer 4))),
     .pos (addrIdx `b (.binary .mul (.ident `i) (.integer 4))),
     .pos (.integer 2),
     .keyword `src_pe (.ident `peer_rank)]

/-- 2-iteration `T.serial(2)` loop with a 2-element-per-iteration `T.get_block` for thread 0
(`GetBlockCut.elems 2 4 2 0 = [0, 1]`, 4 events per iteration × 2 iterations = 8 events). -/
private def serialLoopStmt : Statement :=
  .loop [`i] `T.serial [.pos (.integer 2)] [loopGetStmt]

private def intCell (z : Int) : Option MemCell := some (.of .int z)

/-- Drive an `AgentProgram (Except String Cursor)` step-by-step on a list of load return payloads,
recording every emitted `(event, payload)` pair and whether the final step reached `.finish`. -/
noncomputable def driveProgram (prog : AgentProgram (Except String Cursor)) :
    List (List (Option MemCell)) → Except String Cursor →
      List (Event × AccessValue) × Except String Bool
  | [], pc =>
    match prog.next pc (.single default) with
    | .finish => ([], .ok Bool.true)
    | .emitGroup _ _ _ => ([], .ok Bool.false)
  | vs :: rest, pc =>
    match prog.next pc (.single default) with
    | .finish => ([], .error "finished early")
    | .emitGroup ⟨_, e, d⟩ [] k =>
      match k vs with
      | .ok p' =>
        let r := driveProgram prog rest (.ok p')
        ((e, d) :: r.1, r.2)
      | .error err => ([(e, d)], .error err)
    | .emitGroup _ (_ :: _) _ => ([], .error "unexpected multi-event group")

/-- **B1c fail-closed baseline witness (`Unroll.programWithGetBlock`, `#3109`).**
On the 2-iteration × 2-element `T.serial(2)` `T.get_block` loop, existing
`Unroll.programWithGetBlock` emits step 0 (first plain load of `a[0]` from rank 2) and then
refuses the step-1 continuation with `Unroll.scopeRefusal`, so the next call returns `.finish`. -/
theorem unroll_getBlock_stops_after_step0 :
    let prog := Unroll.programWithGetBlock (loopCtx 0) loopLayout
    let pc0 : Except String Cursor := .ok (Cursor.start loopFrame [serialLoopStmt])
    (driveProgram prog [[intCell 10]] pc0 =
      ([(.access .load ⟨.global 2, ⟨"a"⟩, 0⟩ .plain, .noValue)], .error Unroll.scopeRefusal)) ∧
    (prog.next (.error Unroll.scopeRefusal) (.single default) = .finish) := by
  refine ⟨by rfl', rfl⟩

/-- **B1c positive multi-step multi-iteration witness (`Unroll.programWithBlockTransfer`).**
On the 2-iteration `T.serial(2)` loop with 2 elements owned by thread 0 per iteration (`n = 2`,
`B = 2`, `c = 4`, `elems 2 4 2 0 = [0, 1]`), `Unroll.programWithBlockTransfer` emits all 8
load/store events across both iterations (`i = 0` at offsets `0, 1` with values `10, 11`;
`i = 1` at offsets `4, 5` with values `20, 21`) and terminates cleanly at `.finish`. -/
theorem unroll_getBlockMulti_full_trace :
    let prog := Unroll.programWithBlockTransfer (loopCtx 0) loopLayout
    let pc0 : Except String Cursor := .ok (Cursor.start loopFrame [serialLoopStmt])
    driveProgram prog
      [[intCell 10], [], [intCell 11], [], [intCell 20], [], [intCell 21], []] pc0 =
      ([(.access .load ⟨.global 2, ⟨"a"⟩, 0⟩ .plain, .noValue),
        (.access .store ⟨.global 1, ⟨"b"⟩, 0⟩ .plain, .store (.of .int 10)),
        (.access .load ⟨.global 2, ⟨"a"⟩, 1⟩ .plain, .noValue),
        (.access .store ⟨.global 1, ⟨"b"⟩, 1⟩ .plain, .store (.of .int 11)),
        (.access .load ⟨.global 2, ⟨"a"⟩, 4⟩ .plain, .noValue),
        (.access .store ⟨.global 1, ⟨"b"⟩, 4⟩ .plain, .store (.of .int 20)),
        (.access .load ⟨.global 2, ⟨"a"⟩, 5⟩ .plain, .noValue),
        (.access .store ⟨.global 1, ⟨"b"⟩, 5⟩ .plain, .store (.of .int 21))],
       .ok Bool.true) := by
  rfl'

/-- **B1c negative control (`Unroll.exitAtWithBlockTransfer`).** Widening DL-123 for `PutCut.reserved`
still refuses:
1. A non-reserved local variable mutation inside the iteration scope (`user_var = 99`);
2. A non-reserved local variable mutation even when paired with `PutCut.reserved` progress bindings;
3. A `fixed`-set mutation inside the iteration scope. -/
theorem neg_getBlockMulti_rebind_still_refused :
    let g := Unroll.enter loopFrame `i 0
    let cRebind : Cursor := Cursor.start { g with names := (`user_var, .integer 99) :: g.names } []
    let cRebindWithPut : Cursor :=
      Cursor.start { g with names := PutCut.bind 1 (some (.integer 10)) ((`user_var, .integer 99) :: g.names) } []
    let cFixed : Cursor := Cursor.start { g with fixed := `extra :: g.fixed } []
    Unroll.exitAtWithBlockTransfer loopFrame g `i 0 [] [] cRebind = .error Unroll.scopeRefusal ∧
    Unroll.exitAtWithBlockTransfer loopFrame g `i 0 [] [] cRebindWithPut = .error Unroll.scopeRefusal ∧
    Unroll.exitAtWithBlockTransfer loopFrame g `i 0 [] [] cFixed = .error Unroll.scopeRefusal := by
  refine ⟨by rfl', by rfl', by rfl'⟩

/-- **Symbolic `FootprintSound` instantiation** for `Unroll.threadLaunchWithBlockTransfer` and
`Unroll.threadLaunchLibWithBlockTransfer`. -/
theorem getBlockMulti_footprints_witness (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (body : List Statement) (signals : List Name)
    (actor : Agent) (pc : Except String Cursor)
    (hs : ∀ a p, threads actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((Unroll.threadLaunchWithBlockTransfer env σ threads body signals).program actor).segment
        pc).FootprintSound ∧
    (((Unroll.threadLaunchLibWithBlockTransfer env σ threads body signals none
        (fun a => Ops.libraryAt a.worker.mode a.worker.support a.worker.rounding)).program
        actor).segment pc).FootprintSound :=
  ⟨Unroll.threadLaunchWithBlockTransfer_footprints actor pc hs,
   Unroll.threadLaunchLibWithBlockTransfer_footprints actor pc
     (fun a _ => contractsSoundAt_libraryAt a.worker) hs⟩

/-- **Symbolic frozen agreement instantiation.** On any cursor `p` whose `todo` contains neither
`T.put_block` nor `T.get_block`, `Unroll.programWithBlockTransfer` agrees with frozen
`Unroll.program` on both `.segment` and `.next`. -/
theorem getBlockMulti_frozen_agreement_witness (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (lib : Ops.Library) (p : Cursor)
    (hnoPut : Macro.anyNestedList Cursor.isPutBlock p.todo = Bool.false)
    (hnoGet : Macro.anyNestedList Cursor.isGetBlock p.todo = Bool.false)
    (σ : DistState) :
    (Unroll.programWithBlockTransfer ctx layout lib).segment (.ok p) =
      (Unroll.program ctx layout lib).segment (.ok p) ∧
    (Unroll.programWithBlockTransfer ctx layout lib).next (.ok p) σ =
      (Unroll.program ctx layout lib).next (.ok p) σ :=
  ⟨(Unroll.programWithBlockTransfer_eq_program ctx layout lib hnoPut hnoGet).1,
   (Unroll.programWithBlockTransfer_eq_program ctx layout lib hnoPut hnoGet).2 σ⟩

end B1c

/-! ## Axiom & Trust-Assumption Audits -/

#axiomsClean VeriTile.Tests.TileScaleGetBlockRaceAndLoop.conflict_run_exists
#axiomsClean VeriTile.Tests.TileScaleGetBlockRaceAndLoop.two_thread_put_get_conflict_race
#axiomsClean VeriTile.Tests.TileScaleGetBlockRaceAndLoop.two_thread_put_get_conflict_not_drf
#axiomsClean VeriTile.Tests.TileScaleGetBlockRaceAndLoop.two_thread_put_get_disjoint_no_conflict
#axiomsClean VeriTile.Tests.TileScaleGetBlockRaceAndLoop.unroll_getBlock_stops_after_step0
#axiomsClean VeriTile.Tests.TileScaleGetBlockRaceAndLoop.unroll_getBlockMulti_full_trace
#axiomsClean VeriTile.Tests.TileScaleGetBlockRaceAndLoop.neg_getBlockMulti_rebind_still_refused
#axiomsClean VeriTile.Tests.TileScaleGetBlockRaceAndLoop.getBlockMulti_footprints_witness
#axiomsClean VeriTile.Tests.TileScaleGetBlockRaceAndLoop.getBlockMulti_frozen_agreement_witness

/--
info: Trust assumptions used by VeriTile.Tests.TileScaleGetBlockRaceAndLoop.two_thread_put_get_conflict_race:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Tests.TileScaleGetBlockRaceAndLoop.two_thread_put_get_conflict_race

/--
info: Trust assumptions used by VeriTile.Tests.TileScaleGetBlockRaceAndLoop.two_thread_put_get_conflict_not_drf:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Tests.TileScaleGetBlockRaceAndLoop.two_thread_put_get_conflict_not_drf

/--
info: Trust assumptions used by VeriTile.Tests.TileScaleGetBlockRaceAndLoop.two_thread_put_get_disjoint_no_conflict:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Tests.TileScaleGetBlockRaceAndLoop.two_thread_put_get_disjoint_no_conflict

/--
info: Trust assumptions used by VeriTile.Tests.TileScaleGetBlockRaceAndLoop.unroll_getBlock_stops_after_step0:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Tests.TileScaleGetBlockRaceAndLoop.unroll_getBlock_stops_after_step0

/--
info: Trust assumptions used by VeriTile.Tests.TileScaleGetBlockRaceAndLoop.unroll_getBlockMulti_full_trace:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Tests.TileScaleGetBlockRaceAndLoop.unroll_getBlockMulti_full_trace

/--
info: Trust assumptions used by VeriTile.Tests.TileScaleGetBlockRaceAndLoop.neg_getBlockMulti_rebind_still_refused:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Tests.TileScaleGetBlockRaceAndLoop.neg_getBlockMulti_rebind_still_refused

/--
info: Trust assumptions used by Unroll.programWithBlockTransfer_sound_lib:
  none
-/
#guard_msgs in
#print_trust_assumptions Unroll.programWithBlockTransfer_sound_lib

/--
info: Trust assumptions used by Unroll.programWithBlockTransfer_eq_program:
  none
-/
#guard_msgs in
#print_trust_assumptions Unroll.programWithBlockTransfer_eq_program

end VeriTile.Tests.TileScaleGetBlockRaceAndLoop
