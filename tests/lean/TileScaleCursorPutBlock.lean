import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.TileLang.Scale.Cursor
import VeriTile.Meta.StatementAudit

/-! #2774 work item 1. `Scale.Cursor.program` resolves the three communication sites of the
TileScale tutorial ports K1–K4 and K6 (pin `71e71457`) as the sources use them: `T.put_block`
(new arm `resolvePutBlock`, `tl::cp_block`), and `T.st` and `T.wait_eq` (arms of #2804 F1/F2).

- **Ownership** (`elems_*`): in a 2-thread block, a 10-element fp32 copy has two whole 16-byte
  chunks, elements 0–3 to thread 0 and 4–7 to thread 1, and the tail 8–9 to thread 0. The
  K1 reduced instance (`BLOCK_SIZE = 2`, fp32) has no whole chunk: thread 0 copies both elements.
- **Thread footprint** (`put_block_thread1`): thread 1 of rank 1 copies `a[4..7]` to `b[4..7]`
  on rank 2, each a plain load and then a plain store of the loaded cell, then resumes after
  the call without the reserved bindings.
- **K1 forms**: the `T.wait_eq(..., peer=peer_rank, scope="sys", semantics="acquire")` and
  `T.st(..., scope="sys", sem="release", dst_pe=peer_rank)` calls of `K1NotifyWait` resolve to one
  event each.
- **Refusals**: one per arm for an unsupported form, and for `put_block` a CTA agent, a missing
  block thread count, a thread with no element (the open gap of this step), a misaligned range,
  overlapping ranges and mixed dtypes. -/

namespace VeriTile.Tests.TileScaleCursorPutBlock
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Triton (MemCell TileDType)

private def cta : Cta := ⟨1, [0]⟩

def ctx (t : Nat) : Worker :=
  ⟨{ mode := .tileScale, rounding := .triv, support := Ops.supportConservative, allocs := [], cta },
    some (0, t)⟩

private def layout : Addr → Option Frontend.SignalRegion.Reading := fun _ => some .int32

private def global (name : String) (shape : List Nat) (dtype : TileDType) : Expr.Scalar :=
  .region ⟨⟨.global 1, ⟨name⟩, 0⟩, Expr.denseAxes shape, dtype, Bool.false⟩

/-- Rank 1 of 4, a block of two threads. -/
def frame (dtype : TileDType) (threads : Option Nat := some 2) : Expr.Frame :=
  { memory := .single default, fixed := [], floats := none,
    names := (match threads with
        | some n => [(SyncCut.threadsName, Expr.Scalar.integer n)]
        | none => []) ++
      [(`peer_rank, .integer 2), (`m1, .integer (-1)), (`q, .integer 1), (MemCut.ranksName, .integer 4),
       (`a, global "a" [16] dtype), (`b, global "b" [16] dtype), (`y, global "y" [16] .bf16),
       (`signal_buf, global "signal_buf" [2] .int)] }

def addr (b : Name) (i : Value) : Value := .call `T.address_of [.pos (.index b [.atIndex i])]

/-- `T.put_block(T.address_of(a[s]), T.address_of(b[d]), n, dst_pe=peer_rank)`. -/
def put (s d n : Nat) (pe : Value := .ident `peer_rank) : Statement :=
  .invoke `T.put_block [.pos (addr `a (.integer s)), .pos (addr `b (.integer d)), .pos (.integer n),
    .keyword `dst_pe pe]

def z1 : Statement := .assign (.variable `z) (.integer 1)

/-- Drive the cursor of thread `t`: each cut is resolved after its (empty) segment and given one
result list. Returns the events with their payloads, and the final rest and reserved step binding. -/
noncomputable def trace (t : Nat) : List (List (Option MemCell)) → Cursor →
    List (Event × AccessValue) × Option (List Statement × Bool)
  | [], p => ([], some (p.todo, (p.names.lookup PutCut.stepName).isSome))
  | vs :: rest, p =>
    match p.cutAfter (ctx t) layout (p.frame (.single default)) with
    | .ok (.emitGroup ⟨_, e, d⟩ [] k) => match k vs with
      | .ok p' => let r := trace t rest p'; ((e, d) :: r.1, r.2)
      | .error _ => ([(e, d)], none)
    | _ => ([], none)

def int (i : Int) : Option MemCell := some (.of .int i)

/-! ## Ownership -/

theorem elems_chunks : PutBlockCut.elems 2 4 10 0 = [0, 1, 2, 3, 8, 9] ∧
    PutBlockCut.elems 2 4 10 1 = [4, 5, 6, 7] := by decide

/-- K1 reduced instance: `BLOCK_SIZE = 2` fp32 elements are 8 bytes, the tail of thread 0. -/
theorem elems_k1 : PutBlockCut.elems 128 4 2 0 = [0, 1] ∧ PutBlockCut.elems 128 4 2 1 = [] := by decide

/-! ## Thread footprint -/

/-- Thread 1 copies the second chunk of `a` to `b` on rank 2, then resumes at `z = 1`. -/
theorem put_block_thread1 :
    trace 1 [[int 4], [], [int 5], [], [int 6], [], [int 7], []]
        (Cursor.start (frame .int) [put 0 0 8, z1]) =
      ([(.access .load ⟨.global 1, ⟨"a"⟩, 4⟩ .plain, .noValue),
        (.access .store ⟨.global 2, ⟨"b"⟩, 4⟩ .plain, .store (.of .int 4)),
        (.access .load ⟨.global 1, ⟨"a"⟩, 5⟩ .plain, .noValue),
        (.access .store ⟨.global 2, ⟨"b"⟩, 5⟩ .plain, .store (.of .int 5)),
        (.access .load ⟨.global 1, ⟨"a"⟩, 6⟩ .plain, .noValue),
        (.access .store ⟨.global 2, ⟨"b"⟩, 6⟩ .plain, .store (.of .int 6)),
        (.access .load ⟨.global 1, ⟨"a"⟩, 7⟩ .plain, .noValue),
        (.access .store ⟨.global 2, ⟨"b"⟩, 7⟩ .plain, .store (.of .int 7))],
       some ([z1], Bool.false)) := by
  rfl'

/-- The literal `-1` keeps the destination on rank 1 (the K1 consumer's local copy). -/
theorem put_block_local :
    (trace 0 [[int 9], []] (Cursor.start (frame .int) [put 0 8 1 (.neg (.integer 1))])).1 =
      [(.access .load ⟨.global 1, ⟨"a"⟩, 0⟩ .plain, .noValue),
       (.access .store ⟨.global 1, ⟨"b"⟩, 8⟩ .plain, .store (.of .int 9))] := by
  rfl'

/-! ## The K1 `T.wait_eq` and `T.st` forms -/

noncomputable def cutOf (f : Expr.Frame) (s : Statement) (a : Agent := .thread cta 0 1) :
    Except String Unit :=
  match (Cursor.start f [] [`signal_buf]).resolveCut s a layout with
  | .ok (.emitGroup _ [] _) => .ok ()
  | .ok _ => .error "not one event"
  | .error e => .error e

def k1Wait : Statement :=
  .invoke `T.wait_eq [.pos (.index `signal_buf [.atIndex (.ident `q)]), .pos (.integer 2),
    .keyword `peer (.ident `peer_rank), .keyword `scope (.string "sys"),
    .keyword `semantics (.string "acquire")]

def k1St : Statement :=
  .invoke `T.st [.pos (.index `signal_buf [.atIndex (.ident `q)]), .pos (.integer 3),
    .keyword `scope (.string "sys"), .keyword `sem (.string "release"),
    .keyword `dst_pe (.ident `peer_rank)]

theorem k1_wait_st : cutOf (frame .int) k1Wait = .ok () ∧ cutOf (frame .int) k1St = .ok () := by
  refine ⟨by rfl', by rfl'⟩

/-- Unsupported forms: a positional `scope` for `T.wait_eq`, a non-literal order for `T.st`. -/
example : cutOf (frame .int) (.invoke `T.wait_eq [.pos (.index `signal_buf [.atIndex (.ident `q)]),
      .pos (.integer 2), .pos (.ident `peer_rank), .pos (.string "sys")]) = .error "invalid wait arguments" ∧
    cutOf (frame .int) (.invoke `T.st [.pos (.index `signal_buf [.atIndex (.ident `q)]),
      .pos (.integer 3), .keyword `sem (.ident `q)]) = .error "expected a literal st order" := by
  refine ⟨by rfl', by rfl'⟩

/-! ## `T.put_block` refusals -/

example : cutOf (frame .int) (put 0 0 8) (.cta cta) = .error "put_block needs a thread agent" := by
  rfl'

example : cutOf (frame .int none) (put 0 0 8) = .error "sync_threads needs the block thread count" := by
  rfl'

/-- Thread 1 owns nothing of a 2-element copy; the cursor has no event for it (#2774). -/
example : cutOf (frame .fp32) (put 0 0 2) = .error "put_block thread has no element" := by
  rfl'

example : cutOf (frame .int) (put 1 0 8) = .error "put_block range is not 16-byte aligned" := by
  rfl'

example : cutOf (frame .int) (.invoke `T.put_block [.pos (addr `a (.integer 0)),
      .pos (addr `a (.integer 4)), .pos (.integer 8)]) = .error "put_block ranges are not disjoint" := by
  rfl'

example : cutOf (frame .bf16) (.invoke `T.put_block [.pos (addr `a (.integer 0)),
      .pos (addr `y (.integer 0)), .pos (.integer 8)]) (.thread cta 0 0) = .ok () ∧
    cutOf (frame .int) (.invoke `T.put_block [.pos (addr `a (.integer 0)),
      .pos (addr `y (.integer 0)), .pos (.integer 8)]) =
      .error "put_block source and destination dtypes differ" := by
  refine ⟨by rfl', by rfl'⟩

example : cutOf (frame .int) (put 0 0 8 (.ident `m1)) = .error "non-literal peer -1" := by
  rfl'

#axiomsClean VeriTile.TileLang.Scale.PutBlockCut.row_args
#axiomsClean VeriTile.TileLang.Scale.PutBlockCut.owner_lt
#axiomsClean VeriTile.TileLang.Scale.PutBlockCut.mem_elems
#axiomsClean VeriTile.Tests.TileScaleCursorPutBlock.elems_chunks
#axiomsClean VeriTile.Tests.TileScaleCursorPutBlock.elems_k1
#axiomsClean VeriTile.Tests.TileScaleCursorPutBlock.put_block_thread1
#axiomsClean VeriTile.Tests.TileScaleCursorPutBlock.put_block_local
#axiomsClean VeriTile.Tests.TileScaleCursorPutBlock.k1_wait_st

end VeriTile.Tests.TileScaleCursorPutBlock
