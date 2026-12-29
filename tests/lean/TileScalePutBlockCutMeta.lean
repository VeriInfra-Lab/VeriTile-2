import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.TileLang.Scale.PutBlockCutMeta
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! #2774 Phase 1 PR 3. Concrete witnesses and negative controls for `PutBlockCutMeta`:
- **Single-chunk (`B = 2, n = 4, fp32 c = 4`)** with `[T.put_block, T.sync_threads()]`:
  - Thread 0 keeps `T.put_block`, steps through `resolveCutWithPutBlock` (`putBlock_pair`) across
    elements `[0, 1, 2, 3]`, and resumes at `T.sync_threads()`.
  - Thread 1 has `elems 2 4 4 1 = []`, drops `T.put_block` via `PutBlockCut.dropEmpty`, and
    reaches `T.sync_threads()` directly without hitting `"put_block thread has no element"`.
- **Multi-chunk (`B = 2, n = 8, fp32 c = 4`)** with `[T.put_block, T.sync_threads()]`:
  - Thread 1 has `elems 2 4 8 1 = [4, 5, 6, 7]` and keeps `T.put_block` under `dropEmpty`.
- **Structured control flow**: `dropEmpty` recurses into `.branch` and `.loop` (`T.serial`) even
  when the buffer subscript references a loop binder not bound in the pre-cursor frame.
- **Symbolic `putBlock_pair` witness**: for every fp32 value `v`, thread 0 loads `a[0]` and stores
  exactly `v` to `b[0]` on rank 2, then advances to event 2.
- **Negative controls**: empty thread `t = 1` without `dropEmpty` is refused with
  `"put_block thread has no element"`; unaligned start offset refused; overlapping ranges refused;
  `dropEmpty` never drops an active thread's call. -/

namespace VeriTile.Tests.TileScalePutBlockCutMeta
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Triton (MemCell TileDType)

private def cta : Cta := ⟨1, [0]⟩

def ctx (t : Nat) : Worker :=
  ⟨{ mode := .tileScale, rounding := .triv, support := Ops.supportConservative, allocs := [], cta },
    some (0, t)⟩

private def layout : Addr → Option Frontend.SignalRegion.Reading := fun _ => some .int32

private def global (name : String) (shape : List Nat) (dtype : TileDType) : Expr.Scalar :=
  .region ⟨⟨.global 1, ⟨name⟩, 0⟩, Expr.denseAxes shape, dtype, Bool.false⟩

/-- Rank 1 of 4, a 2-thread block, with launch-bound `M_PER_RANK = 2`, `N = 4`, `EXPERTS = 3`. -/
def frame (dtype : TileDType) (threads : Nat := 2) : Expr.Frame :=
  { memory := .single default, fixed := [`M_PER_RANK, `N, `EXPERTS], floats := none,
    names := [(SyncCut.threadsName, Expr.Scalar.integer threads),
      (`M_PER_RANK, .integer 2), (`N, .integer 4), (`EXPERTS, .integer 3),
      (`peer_rank, .integer 2), (MemCut.ranksName, .integer 4),
      (`a, global "a" [16] dtype), (`b, global "b" [16] dtype),
      (`mat_a, global "mat_a" [2, 16] dtype), (`mat_b, global "mat_b" [2, 16] dtype)] }

def addr1 (b : Name) (i : Value) : Value := .call `T.address_of [.pos (.index b [.atIndex i])]

def addr2 (b : Name) (r c : Value) : Value :=
  .call `T.address_of [.pos (.index b [.atIndex r, .atIndex c])]

def putArgs (s d : Nat) (sz : Value) (dst : Name := `b) : List Argument :=
  [.pos (addr1 `a (.integer s)), .pos (addr1 dst (.integer d)), .pos sz,
   .keyword `dst_pe (.ident `peer_rank)]

def putStmt (s d : Nat) (sz : Value) (dst : Name := `b) : Statement :=
  .invoke `T.put_block (putArgs s d sz dst)

def syncStmt : Statement := .invoke `T.sync_threads []

def body4 : List Statement := [putStmt 0 0 (.integer 4), syncStmt]

def body8 : List Statement := [putStmt 0 0 (.integer 8), syncStmt]

def bodyK6 : List Statement :=
  [putStmt 0 0 (.binary .add (.ident `EXPERTS) (.integer 1)), syncStmt]

def bodyK2 : List Statement :=
  [putStmt 0 0 (.binary .mul (.ident `M_PER_RANK) (.ident `N)), syncStmt]

/-- Drive the cursor of thread `t` through `Cursor.cutAfterWithPutBlock`. -/
noncomputable def trace (t : Nat) : List (List (Option MemCell)) → Cursor →
    List (Event × AccessValue) × Option (List Statement × Bool)
  | [], p => ([], some (p.todo, (p.names.lookup PutCut.stepName).isSome))
  | vs :: rest, p =>
    match p.cutAfterWithPutBlock (ctx t) layout (p.frame (.single default)) with
    | .ok (.emitGroup ⟨_, e, d⟩ [] k) => match k vs with
      | .ok p' => let r := trace t rest p'; ((e, d) :: r.1, r.2)
      | .error _ => ([(e, d)], none)
    | _ => ([], none)

def int (i : Int) : Option MemCell := some (.of .int i)

/-! ## Partition & empty-thread ownership -/

theorem elems_single_chunk :
    PutBlockCut.elems 2 4 4 0 = [0, 1, 2, 3] ∧ PutBlockCut.elems 2 4 4 1 = [] := by
  decide

theorem elems_multi_chunk :
    PutBlockCut.elems 2 4 8 0 = [0, 1, 2, 3] ∧ PutBlockCut.elems 2 4 8 1 = [4, 5, 6, 7] := by
  decide

theorem elems_four_threads_single_chunk :
    PutBlockCut.elems 4 8 8 1 = [] ∧ PutBlockCut.elems 4 8 8 2 = [] ∧
      PutBlockCut.elems 4 8 8 3 = [] := by
  exact ⟨PutBlockCut.elems_empty_of_ge_chunks (by omega) (by decide),
    PutBlockCut.elems_empty_of_ge_chunks (by omega) (by decide),
    PutBlockCut.elems_empty_of_ge_chunks (by omega) (by decide)⟩

/-! ## Single-chunk (`B = 2, n = 4, fp32 c = 4`): thread 0 keeps & runs, thread 1 drops & syncs -/

/-- Thread 0 keeps `T.put_block` under `dropEmpty` for `n = 4` (both literal and K6 `EXPERTS + 1`). -/
theorem dropEmpty_n4_thread0 :
    PutBlockCut.dropEmpty 2 0 (frame .fp32) body4 = body4 ∧
    PutBlockCut.dropEmpty 2 0 (frame .fp32) bodyK6 = bodyK6 := by
  refine ⟨by rfl', by rfl'⟩

/-- Thread 0 executes the 4 load/store pairs for `[0, 1, 2, 3]` and resumes at `T.sync_threads()`. -/
theorem thread0_n4_trace :
    trace 0 [[int 10], [], [int 11], [], [int 12], [], [int 13], []]
        (Cursor.start (frame .int) (PutBlockCut.dropEmpty 2 0 (frame .int) body4)) =
      ([(.access .load ⟨.global 1, ⟨"a"⟩, 0⟩ .plain, .noValue),
        (.access .store ⟨.global 2, ⟨"b"⟩, 0⟩ .plain, .store (.of .int 10)),
        (.access .load ⟨.global 1, ⟨"a"⟩, 1⟩ .plain, .noValue),
        (.access .store ⟨.global 2, ⟨"b"⟩, 1⟩ .plain, .store (.of .int 11)),
        (.access .load ⟨.global 1, ⟨"a"⟩, 2⟩ .plain, .noValue),
        (.access .store ⟨.global 2, ⟨"b"⟩, 2⟩ .plain, .store (.of .int 12)),
        (.access .load ⟨.global 1, ⟨"a"⟩, 3⟩ .plain, .noValue),
        (.access .store ⟨.global 2, ⟨"b"⟩, 3⟩ .plain, .store (.of .int 13))],
       some ([syncStmt], Bool.false)) := by
  rfl'

/-- Thread 1 in the `n = 4` case drops `T.put_block` (both literal `4` and K6 `EXPERTS + 1`) and
reaches `T.sync_threads()` directly. -/
theorem dropEmpty_n4_thread1 :
    PutBlockCut.dropEmpty 2 1 (frame .fp32) body4 = [syncStmt] ∧
    PutBlockCut.dropEmpty 2 1 (frame .fp32) bodyK6 = [syncStmt] := by
  refine ⟨by rfl', by rfl'⟩

/-- After `dropEmpty`, thread 1 reaches the `T.sync_threads()` arrival/return cut without error. -/
theorem thread1_n4_reaches_sync :
    (trace 1 [[], []]
      (Cursor.start (frame .fp32) (PutBlockCut.dropEmpty 2 1 (frame .fp32) body4))).2 =
      some ([], Bool.false) := by
  rfl'

/-! ## Multi-chunk (`B = 2, n = 8, fp32 c = 4`): thread 1 keeps `T.put_block` -/

/-- Thread 1 owns `[4, 5, 6, 7]` in the `n = 8` case (literal `8` and K2 `M_PER_RANK * N`) and
keeps `T.put_block` under `dropEmpty`. -/
theorem dropEmpty_n8_thread1 :
    PutBlockCut.dropEmpty 2 1 (frame .fp32) body8 = body8 ∧
    PutBlockCut.dropEmpty 2 1 (frame .fp32) bodyK2 = bodyK2 := by
  refine ⟨by rfl', by rfl'⟩

/-- Thread 1 executes the 4 load/store pairs for `[4, 5, 6, 7]` and resumes at `T.sync_threads()`. -/
theorem thread1_n8_trace :
    trace 1 [[int 40], [], [int 41], [], [int 42], [], [int 43], []]
        (Cursor.start (frame .int) (PutBlockCut.dropEmpty 2 1 (frame .int) body8)) =
      ([(.access .load ⟨.global 1, ⟨"a"⟩, 4⟩ .plain, .noValue),
        (.access .store ⟨.global 2, ⟨"b"⟩, 4⟩ .plain, .store (.of .int 40)),
        (.access .load ⟨.global 1, ⟨"a"⟩, 5⟩ .plain, .noValue),
        (.access .store ⟨.global 2, ⟨"b"⟩, 5⟩ .plain, .store (.of .int 41)),
        (.access .load ⟨.global 1, ⟨"a"⟩, 6⟩ .plain, .noValue),
        (.access .store ⟨.global 2, ⟨"b"⟩, 6⟩ .plain, .store (.of .int 42)),
        (.access .load ⟨.global 1, ⟨"a"⟩, 7⟩ .plain, .noValue),
        (.access .store ⟨.global 2, ⟨"b"⟩, 7⟩ .plain, .store (.of .int 43))],
       some ([syncStmt], Bool.false)) := by
  rfl'

/-! ## Control-flow recursion with loop-bound index -/

/-- `dropEmpty` recurses into `.branch` and `.loop` even when the source subscript uses an
unbound loop variable `i`. -/
theorem dropEmpty_nested_loop_and_branch :
    let loopPut : Statement :=
      .invoke `T.put_block [.pos (addr2 `mat_a (.ident `i) (.integer 0)),
        .pos (addr2 `mat_b (.ident `i) (.integer 0)), .pos (.integer 4),
        .keyword `dst_pe (.ident `peer_rank)]
    let prog : List Statement :=
      [.branch (.boolean Bool.true) [.loop [`i] `T.serial [.pos (.integer 2)] [loopPut, syncStmt]] []]
    PutBlockCut.dropEmpty 2 1 (frame .fp32) prog =
      [.branch (.boolean Bool.true) [.loop [`i] `T.serial [.pos (.integer 2)] [syncStmt]] []] ∧
    PutBlockCut.dropEmpty 2 0 (frame .fp32) prog = prog := by
  refine ⟨by rfl', by rfl'⟩

/-! ## Symbolic `putBlock_pair` witness (fp32) -/

private theorem plan4_fp32 :
    (Cursor.start (frame .fp32) [syncStmt] []).putDone.putBlockPlan (.thread cta 0 0)
      (putArgs 0 0 (.integer 4)) =
      .ok (⟨⟨.global 1, ⟨"a"⟩, 0⟩, ⟨.global 2, ⟨"b"⟩, 0⟩, 4⟩, 4) := by
  rfl'

/-- For every fp32 value `v`, thread 0 loads `a[0]` and stores exactly `v` to `b[0]` on rank 2,
then advances to event 2 on the same `T.put_block` call. -/
theorem putBlock_pair_fp32_symbolic (v : WithBot ℝ) :
    ∃ k1, (Cursor.start (frame .fp32) body4).cutAfterWithPutBlock (ctx 0) layout (frame .fp32) =
        .ok (.emitGroup ⟨.thread cta 0 0, .access .load ⟨.global 1, ⟨"a"⟩, 0⟩ .plain, .noValue⟩ [] k1) ∧
      ∃ p1, k1 [some ⟨.fp32, v⟩] = .ok p1 ∧ ∀ σ, ∃ k2,
        p1.cutAfterWithPutBlock (ctx 0) layout (p1.frame σ) =
          .ok (.emitGroup ⟨.thread cta 0 0, .access .store ⟨.global 2, ⟨"b"⟩, 0⟩ .plain,
            .store ⟨.fp32, v⟩⟩ [] k2) ∧
        ∀ ws, ∃ p2, k2 ws = .ok p2 ∧ p2.todo = body4 ∧ PutCut.stepOf p2.names = .ok 2 := by
  obtain ⟨k1, h1, h2⟩ := Cursor.putBlock_pair (ctx := ctx 0) (layout := layout)
    (f := frame .fp32) (p := Cursor.start (frame .fp32) body4) (ss := [syncStmt])
    (B := 2) (j := 0) (c := 4) (i := 0)
    rfl rfl rfl (by rfl') (by omega) plan4_fp32 (by rfl') (by decide)
  obtain ⟨p1, hp1, -, -, h3⟩ := h2 ⟨.fp32, v⟩ (.float .fp32 v) rfl
  refine ⟨k1, h1, p1, hp1, fun σ => ?_⟩
  obtain ⟨k2, hk2, h4⟩ := h3 σ
  refine ⟨k2, hk2, fun ws => ?_⟩
  obtain ⟨p2, hp2, -, -, -, -, -, -, hnext⟩ := h4 ws
  have hlen : 0 + 1 < (PutBlockCut.elems 2 4 4 0).length := by decide
  rw [if_pos hlen] at hnext
  exact ⟨p2, hp2, hnext.1, hnext.2⟩

/-! ## Negative controls -/

noncomputable def cutOf (f : Expr.Frame) (s : Statement) (t : Nat) : Except String Unit :=
  match (Cursor.start f [] []).resolveCutWithPutBlock s (.thread cta 0 t) layout with
  | .ok (.emitGroup _ [] _) => .ok ()
  | .ok _ => .error "not one event"
  | .error e => .error e

/-- Negative control 1: empty thread `t = 1` without `dropEmpty` is still refused by
`resolvePutBlock` with `"put_block thread has no element"`. -/
theorem neg_empty_thread_without_dropEmpty :
    cutOf (frame .fp32) (putStmt 0 0 (.integer 4)) 1 =
      .error "put_block thread has no element" := by
  rfl'

/-- Negative control 2: unaligned start offset is refused. -/
theorem neg_unaligned_start :
    cutOf (frame .fp32) (putStmt 1 0 (.integer 8)) 0 =
      .error "put_block range is not 16-byte aligned" := by
  rfl'

/-- Negative control 3: overlapping ranges are refused. -/
theorem neg_overlapping_ranges :
    cutOf (frame .fp32) (.invoke `T.put_block [.pos (addr1 `a (.integer 0)),
      .pos (addr1 `a (.integer 4)), .pos (.integer 8)]) 0 =
      .error "put_block ranges are not disjoint" := by
  rfl'

/-- Negative control 4: `dropEmpty` never drops a call whose thread owns elements (`t = 0` on
`n = 4`, `t = 1` on `n = 8`). -/
theorem neg_active_thread_never_dropped :
    PutBlockCut.isEmptyCall 2 0 (frame .fp32) (putArgs 0 0 (.integer 4)) = Bool.false ∧
    PutBlockCut.isEmptyCall 2 1 (frame .fp32) (putArgs 0 0 (.integer 8)) = Bool.false := by
  refine ⟨PutBlockCut.dropEmpty_preserves_nonempty_putBlock rfl rfl rfl plan4_fp32 (by decide), ?_⟩
  have hP8 : (Cursor.start (frame .fp32) [syncStmt] []).putDone.putBlockPlan (.thread cta 0 1)
      (putArgs 0 0 (.integer 8)) =
      .ok (⟨⟨.global 1, ⟨"a"⟩, 0⟩, ⟨.global 2, ⟨"b"⟩, 0⟩, 8⟩, 4) := by rfl'
  exact PutBlockCut.dropEmpty_preserves_nonempty_putBlock rfl rfl rfl hP8 (by decide)

/-! ## Axiom & trust-assumption audits -/

#axiomsClean VeriTile.Tests.TileScalePutBlockCutMeta.elems_single_chunk
#axiomsClean VeriTile.Tests.TileScalePutBlockCutMeta.elems_multi_chunk
#axiomsClean VeriTile.Tests.TileScalePutBlockCutMeta.elems_four_threads_single_chunk
#axiomsClean VeriTile.Tests.TileScalePutBlockCutMeta.dropEmpty_n4_thread0
#axiomsClean VeriTile.Tests.TileScalePutBlockCutMeta.thread0_n4_trace
#axiomsClean VeriTile.Tests.TileScalePutBlockCutMeta.dropEmpty_n4_thread1
#axiomsClean VeriTile.Tests.TileScalePutBlockCutMeta.thread1_n4_reaches_sync
#axiomsClean VeriTile.Tests.TileScalePutBlockCutMeta.dropEmpty_n8_thread1
#axiomsClean VeriTile.Tests.TileScalePutBlockCutMeta.thread1_n8_trace
#axiomsClean VeriTile.Tests.TileScalePutBlockCutMeta.dropEmpty_nested_loop_and_branch
#axiomsClean VeriTile.Tests.TileScalePutBlockCutMeta.putBlock_pair_fp32_symbolic
#axiomsClean VeriTile.Tests.TileScalePutBlockCutMeta.neg_empty_thread_without_dropEmpty
#axiomsClean VeriTile.Tests.TileScalePutBlockCutMeta.neg_unaligned_start
#axiomsClean VeriTile.Tests.TileScalePutBlockCutMeta.neg_overlapping_ranges
#axiomsClean VeriTile.Tests.TileScalePutBlockCutMeta.neg_active_thread_never_dropped

/--
info: Trust assumptions used by PutBlockCut.elems_empty_of_ge_chunks:
  none
-/
#guard_msgs in #print_trust_assumptions PutBlockCut.elems_empty_of_ge_chunks

/--
info: Trust assumptions used by PutBlockCut.dropEmpty_preserves_nonempty_putBlock:
  none
-/
#guard_msgs in #print_trust_assumptions PutBlockCut.dropEmpty_preserves_nonempty_putBlock

/--
info: Trust assumptions used by Cursor.putBlock_pair:
  none
-/
#guard_msgs in #print_trust_assumptions Cursor.putBlock_pair

/--
info: Trust assumptions used by Cursor.resolvePutBlock_scoped:
  none
-/
#guard_msgs in #print_trust_assumptions Cursor.resolvePutBlock_scoped

end VeriTile.Tests.TileScalePutBlockCutMeta
