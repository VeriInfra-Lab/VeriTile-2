import VeriTile.TileLang.Scale.Scoped
import VeriTile.TileLang.Scale.Args
import VeriTile.Dist.Event.TileLangSync

/-! UNSIGNED (#2664). D1 send, specialized to one target per CTA (NUM_SM = W).
The witness assigns primitive lane i to thread i, one cell per thread per row.
This selects a schedule of the S2 lanes. It makes no compiler mapping claim. -/

namespace VeriTile.TileLang.Scale.Cursor
open Lean VeriTile.Dist VeriTile.TileLang.Exec
open VeriTile.Triton (MemCell RegionName)

structure BlockSend where
  args : ScaleArgs
  localPart : Cursor
  src : Value
  dst : Value
  width : Nat
  flag : Value

namespace BlockSend

/-- Use the specialized launch header for geometry and tensors. The actual body
goes through threadBody, which admits the nested scalar rejected by allocations. -/
private def lower (p : Program) (b : ThreadBody) (rank world bx tx : Nat) (symmetric : RegionName → Bool)
    (support : Ops.GemmSupport) (σ : DistState) : Except String BlockSend := do
  let .factory factory [] fn ret := p.definition | throw "expected a specialized send factory"
  let [.kernel grid bs _] := fn.body | throw "expected one send launch"
  let header := {p with definition := .factory factory [] {fn with body := [.kernel grid bs []]} ret}
  let a ← ScaleArgs.ofSpecializedKernel header rank world [bx] [tx, 0, 0] symmetric
    (support := support)
  let a := {a with allocs := b.allocs}
  let f ← a.toExecFrame σ
  let [.assign (.variable `rank) (.call `T.get_rank []),
       .assign (.variable `world_size) (.call `T.get_num_ranks []),
       .assign (.variable `tx) (.call `T.get_thread_binding []),
       .loop [`tgt_rank] `T.serial [.pos (.ident `bx), .pos (.ident `world_size),
          .pos (.integer step)] body] := b.code | throw "expected the D1 target loop"
  unless a.grid == [world] && a.binders == [`bx] && step == world do
    throw "expected one send target per CTA"
  let [decl, init, scan, rows, put, sync, publish] := body | throw "expected the D1 send body"
  let .loop [`row] `T.serial [.pos (.ident `n_rows)] [.invoke `T.put_block [
      .pos (.call `T.address_of [.pos (.index `send_buf [
        .atIndex (.binary .add start (.ident `row)), .atIndex (.integer 0)])]),
      .pos dst, .pos (.integer width), .keyword `dst_pe (.ident `tgt_rank)]] := put
    | throw "expected a row-loop put_block"
  let .index `input_row_start [.atIndex (.integer 0)] := start
    | throw "expected the scoped send offset"
  let .call `T.address_of [.pos (.index `recv_buf [.atIndex (.binary .add
      (.binary .mul (.ident `rank) (.integer _)) (.ident `row)), .atIndex (.integer 0)])] := dst
    | throw "expected the receive row address"
  unless a.threads == [width, 1, 1] do throw "expected one put lane per thread"
  let .invoke `T.sync_threads [] := sync | throw "expected a full CTA sync_threads"
  let .branch (.binary .eq (.ident `tx) (.integer 0))
      [.invoke `T.st [.pos flag, .pos (.integer 1), .keyword `scope (.string "sys"),
        .keyword `sem (.string "release"), .keyword `dst_pe (.ident `tgt_rank)]] [] := publish
    | throw "expected a thread-zero system release st"
  let .index `sync_flags [.atIndex (.ident `rank)] := flag | throw "expected a sender flag"
  -- Materialize the indexed scalar in the prefix so its read is footprinted.
  let f := {f with
    names := [(`tgt_rank, Expr.Scalar.integer bx), (`rank, .integer rank),
      (`world_size, .integer world), (`tx, .integer tx)] ++ f.names
    fixed := [`tgt_rank, `rank, `world_size, `tx] ++ f.fixed}
  let localPart := Cursor.start f
    [decl, init, scan, rows, .assign (.variable `rowBase) start]
  let src := Value.call `T.address_of [.pos (.index `send_buf [
    .atIndex (.binary .add (.ident `rowBase) (.ident `row)), .atIndex (.integer 0)])]
  return ⟨a, localPart, src, dst, width, flag⟩

def prepare (p : Program) (rank world bx tx : Nat) (symmetric : RegionName → Bool)
    (support : Ops.GemmSupport) (σ : DistState) : Except String BlockSend := do
  lower p (← p.threadBody) rank world bx tx symmetric support σ

abbrev Action := Cursor.Action

/-- Resolve the full row first, then select exactly this thread's S2 lane. -/
private def rowCopy (s : BlockSend) (f : Expr.Frame) (row : Nat) : Except String Action := do
  let a := s.args
  let f := {f with names := (`row, .integer row) :: f.names}
  let src ← evalAddressRange a f s.src s.width
  let dst ← evalAddressRange a f s.dst s.width
  let x ← a.putArgs src dst (some (← evalScaleInt a f (.ident `tgt_rank))) a.threadAgent
  let some (.lanes lanes) := Primitive.Rows.TileScale.«put_block».instantiate x
    | throw "put_block refused the row"
  let some [.access .load p .plain, .access .store q .plain] := lanes[a.linearThreadIdx]?
    | throw "missing put_block lane"
  return .copy p q

/-- Only lexical operands survive. No memory read is hidden in cut resolution. -/
def actions (s : BlockSend) (frame : Expr.Frame) : Except String (List Action) := do
  let a := s.args
  let f := {frame with memory := .single default}
  let count ← evalScaleInt a f (.ident `n_rows)
  if count < 0 then throw "negative send row count"
  let copies ← (List.range count.toNat).mapM (s.rowCopy f)
  let some (.barrier bump wait _) := Primitive.TileLangSync.blockBarrier {
      issuer := a.threadAgent, barrier := ⟨.global a.rank, ⟨""⟩, 0⟩,
      threads := s.width, warps := (s.width + 31) / 32 }
    | throw "sync_threads refused the block"
  let all := copies ++ [.issue bump, .issue wait]
  if a.linearThreadIdx != 0 then return all
  let flag ← evalRegionOperand a f s.flag
  unless flag.axes.isEmpty && flag.dtype == .int && !flag.int64 do throw "expected an int32 flag"
  let x ← a.memArgs flag.base (some (← evalScaleInt a f (.ident `tgt_rank))) a.threadAgent
  let some (.lanes [[e]]) := Mem.lower .tileScale71e7145 .st "sys" "release" x
    | throw "st refused the flag"
  return all ++ [.issue e (.store (.of .int 1))]

def worker (s : BlockSend) : Worker :=
  ⟨s.args.execContext, some (s.args.warpIdx, s.args.linearThreadIdx)⟩

/-- None enters the local prefix. Some [] is successful termination. -/
abbrev PC := Except String (Option (List Action))

def emit (a : Agent) : List Action → Next PC
  | [] => .finish
  | .issue e v :: tail => .emitGroup ⟨a, e, v⟩ [] fun _ => .ok (some tail)
  | .copy p q :: tail => .emitGroup ⟨a, .access .load p .plain, .noValue⟩ [] fun
    | [some v] => .ok (some (.issue (.access .store q .plain) (.store v) :: tail))
    | _ => .error "put_block needs exactly one load result"

noncomputable def effect (s : BlockSend) : PC → Fx
  | .error reason => Fx.fail reason
  | .ok (some _) => Fx.ok
  | .ok none => Fx.seq (s.localPart.effect s.worker) (Fx.cond s.actions (fun _ => ∅) (fun _ => Fx.ok))

noncomputable def program (s : BlockSend) : AgentProgram PC where
  segment pc := (s.effect pc).segment s.worker (s.localPart.frame (.single default))
  next pc σ :=
    let pending : Except String (List Action) := match pc with
      | .error reason => .error reason
      | .ok (some ops) => .ok ops
      | .ok none => s.localPart.after s.worker σ >>= s.actions
    (pending.toOption.map (emit s.worker.agent)).getD .finish

/-- A successful prefix with resolved actions enables the corresponding first
event. An unresolved action list blocks the segment instead of finishing. -/
theorem entry (s : BlockSend) {σ : DistState} {f : Expr.Frame}
    (h : s.localPart.after s.worker σ = .ok f) :
    (s.program.segment (.ok none)).run σ =
        (s.actions f).toOption.map (fun _ => f.memory) ∧
      s.program.next (.ok none) σ =
        ((s.actions f).toOption.map (emit s.worker.agent)).getD .finish := by
  constructor
  · change (s.localPart.after s.worker σ >>= fun g =>
      s.actions g >>= fun _ => Except.ok g).toOption.map (·.memory) = _
    rw [h]
    cases ha : s.actions f <;> simp [bind, Except.bind, Except.toOption, ha]
  · simp [program, h, bind, Except.bind]

theorem program_sound (s : BlockSend) (pc : PC)
    (hs : Expr.Scoped s.worker.agent s.localPart.names) :
    (s.program.segment pc).FootprintSound := by
  have h : (s.effect pc).Sound s.worker := by
    unfold effect
    split
    · exact Fx.fail_sound _ _
    · exact Fx.ok_sound _
    · exact Fx.seq_sound (s.localPart.effect_sound (thread_allocsScoped _ _ _))
        (Fx.cond_sound (fun _ _ _ => ⟨rfl, rfl⟩) (fun _ _ => Fx.ok_sound _))
  exact h.segment _ hs

/-- Embed the checked D1 prefix and its continuations into the ordinary
cursor. No source loop or memory read is repeated after a cut. -/
def toCursor (s : BlockSend) : PC → Except String Cursor
  | .error reason => .error reason
  | .ok none => .ok {s.localPart with terminal := some s.actions}
  | .ok (some ops) => .ok (resumeActions ops)

/-- Source entry for Cursor.program. The same lowering checks the shape,
launch geometry and all three sites before installing the terminal cuts. -/
def prepareCursor (p : Program) (rank world bx tx : Nat) (symmetric : RegionName → Bool)
    (support : Ops.GemmSupport) (σ : DistState) : Except String (ScaleArgs × Cursor) := do
  let s ← prepare p rank world bx tx symmetric support σ
  unless s.localPart.rest.isEmpty do throw "unexpected cut in D1 prefix"
  return (s.args, ← s.toCursor (.ok none))

def mapNext (s : BlockSend) : Next PC → Next (Except String Cursor)
  | .finish => .finish
  | .emitGroup e es k => .emitGroup e es fun vs => s.toCursor (k vs)

theorem emit_eq (s : BlockSend) (ops : List Action) :
    emitActions s.worker.agent ops = s.mapNext (emit s.worker.agent ops) := by
  cases ops with
  | nil => rfl
  | cons op ops =>
    cases op with
    | issue => rfl
    | copy =>
      simp only [emitActions, emit, mapNext]
      congr 1
      funext vs
      cases vs with
      | nil => rfl
      | cons v vs => cases v <;> cases vs <;> rfl

private theorem prefixCut (s : BlockSend) (h : s.localPart.rest = []) (f : Expr.Frame) :
    ({s.localPart with terminal := some s.actions} : Cursor).cutAfter s.worker
      s.args.signalRegion f = (s.actions f >>= fun ops => .ok (emitActions s.worker.agent ops)) := by
  have hr : ({s.localPart with terminal := some s.actions} : Cursor).rest = [] := h
  simp only [cutAfter, hr]
  rfl

private theorem terminalEffect (s : BlockSend) (h : s.localPart.rest = []) :
    ({s.localPart with terminal := some s.actions} : Cursor).checkedEffect s.worker
        s.args.signalRegion = s.effect (.ok none) := by
  unfold checkedEffect effect
  apply congrArg (Fx.seq (s.localPart.effect s.worker))
  unfold Fx.cond
  congr 1 <;> funext f <;> rw [prefixCut s h] <;>
    cases e : s.actions f <;> rfl

/-- Segment equality includes success, failure, the resulting state and
both dynamic footprints. The hypothesis checks that the scan is local. -/
theorem cursor_segment (s : BlockSend) (h : s.localPart.rest = []) (pc : PC) :
    (Cursor.program s.worker s.args.signalRegion).segment (s.toCursor pc) =
      s.program.segment pc := by
  cases pc with
  | error => rfl
  | ok a =>
    cases a with
    | none =>
      simp only [toCursor, Cursor.program, program]
      rw [terminalEffect s h]
      rfl
    | some ops =>
      have ok : (resumeActions ops).checkedEffect s.worker s.args.signalRegion = Fx.ok := by
        change Fx.seq (Fx.seq Fx.ok Fx.ok)
          (Fx.cond (fun _ => Except.ok (emitActions s.worker.agent ops)) (fun _ => ∅)
            (fun _ => Fx.ok)) = Fx.ok
        simp [Fx.seq, Fx.ok, Fx.cond, bind, Except.bind]
      simp only [toCursor, Cursor.program, program, ok]
      rfl

/-- One agreement for all program points, including failure and termination.
Equality of the continuation functions quantifies over every return payload. -/
theorem cursor_next (s : BlockSend) (h : s.localPart.rest = []) (pc : PC) (σ : DistState) :
    (Cursor.program s.worker s.args.signalRegion).next (s.toCursor pc) σ =
      s.mapNext (s.program.next pc σ) := by
  cases pc with
  | error => rfl
  | ok a =>
    cases a with
    | some ops => exact s.emit_eq ops
    | none =>
      change (s.localPart.after s.worker σ >>=
        ({s.localPart with terminal := some s.actions} : Cursor).cutAfter
          s.worker s.args.signalRegion).toOption.getD .finish = _
      simp only [program]
      cases hf : s.localPart.after s.worker σ with
      | error => rfl
      | ok f =>
        simp only [bind, Except.bind, prefixCut s h]
        cases ha : s.actions f with
        | error => rfl
        | ok ops => exact s.emit_eq ops


theorem cursor_sound (s : BlockSend) (h : s.localPart.rest = []) (pc : PC)
    (hs : Expr.Scoped s.worker.agent s.localPart.names) :
    ((Cursor.program s.worker s.args.signalRegion).segment (s.toCursor pc)).FootprintSound := by
  rw [s.cursor_segment h]
  exact s.program_sound pc hs

/-- The public source entry produces the generic PC and launch arguments
of the very send whose program is related by cursor_segment and cursor_next.
There is no unresolved local-prefix premise for an admitted source. -/
theorem prepareCursor_spec {p : Program} {rank world bx tx : Nat}
    {symmetric : RegionName → Bool} {support : Ops.GemmSupport} {σ : DistState}
    {a : ScaleArgs} {initial : Cursor}
    (h : prepareCursor p rank world bx tx symmetric support σ = .ok (a, initial)) :
    ∃ s, prepare p rank world bx tx symmetric support σ = .ok s ∧
      s.args = a ∧ s.localPart.rest = [] ∧ s.toCursor (.ok none) = .ok initial := by
  unfold prepareCursor at h
  cases hp : prepare p rank world bx tx symmetric support σ with
  | error => simp [hp, bind, Except.bind] at h
  | ok s =>
    cases hr : s.localPart.rest with
    | cons => simp [hp, hr, bind, Except.bind] at h
    | nil =>
      simp [hp, hr, bind, Except.bind, toCursor, pure, Except.pure] at h
      exact ⟨s, rfl, h.1, hr, congrArg Except.ok h.2⟩

end BlockSend
end VeriTile.TileLang.Scale.Cursor
