import VeriTile.Dist.Event.Instances
import VeriTile.TileLang.Scale.Comm
import VeriTile.Triton.Semantics.State

/-! Event-level readings for hand-transcribed TileScale memory and multimem calls.
The caller supplies resolved physical cells (including peer remapping and
multicast replica addresses). The classification follows PrimitiveSources §5.5
and its pin-specific A7/A11 exceptions. The API guards are in
[comm.py:69–126](https://github.com/tile-ai/tilescale/blob/71e71457d40ed6e6a2dad297936bfdbff21d104b/tilelang/language/distributed/comm.py#L69-L126),
[multimem.py:15–105](https://github.com/tile-ai/tilescale/blob/71e71457d40ed6e6a2dad297936bfdbff21d104b/tilelang/language/distributed/multimem.py#L15-L105),
and [builtin.py:1015–1119](https://github.com/tile-ai/tilescale/blob/9ba8a605d347f600a95d0275e2639cb00122c084/tilelang/language/builtin.py#L1015-L1119).
The source tag is a caller obligation: the DeepEP exceptions require a call in
the pinned version-1 intranode port. For a noncoherent read at the later pin,
the caller must independently ensure no peer writes that memory during the
kernel. This interface models ordering, not the cache or expression result.

For multimem operations (PrimitiveSources §5.5, E-TS9, `MultimemSources.md`):
- `multimem_st`, `multimem_ld_reduce`, and `multimem_red` lower to their W1
  event rows in `VeriTile.Dist.Event.Instances` (plain, unordered, non-atomic
  per-replica accesses); direct `multimem_ld_reduce` and `multimem_red` accept
  `MultimemReduceOp.add` only at the API pin.
- After #65 (PR #1418), the S6 multimem collective covers `multimem_st` only
  (broadcast plain stores paired with a validated TileScale releasing `T.st`
  and acquiring `T.wait_eq` on a flag). `multimem_ld_reduce` and `multimem_red`
  have no S6 collective. The bridge from `MultimemStoreCollective` to S6.6's
  `VeriTile.Dist.Protocol.MultimemStore` lives in
  `VeriTile.Staging.TileLang.ScaleMultimem` while `ProtocolSpec` stays in
  `VeriTileStaging`. -/
namespace VeriTile.TileLang.Scale.Mem
open VeriTile.Dist Primitive
open VeriTile.Triton (MemCell)

inductive Source where
  | tileScale71e7145
  | deepEPIntranode9ba8a605
  deriving DecidableEq

inductive Operation where
  | ld (nc : Bool)
  | st
  | atomAdd

private def parseScope (name : String) : Option Scope :=
  match name with
  | "cta" => some .cta
  | "gpu" => some .gpu
  | "sys" => some .sys
  | _ => none

private def access (source : Source) (op : Operation) (scope : Scope) (sem : String) :
    Option (Primitive.Row × CudaMode) := do
  let deepEP := source == .deepEPIntranode9ba8a605
  match op with
  | .ld nc =>
    guard (["weak", "volatile", "relaxed", "acquire"].contains sem)
    if nc then
      -- The later pin rejects ordered/scoped nc. The earlier wrapper forwards
      -- these arguments, but the documented W1 reading grants no order.
      guard (deepEP || (scope == .gpu && sem == "weak"))
      return (Rows.TileScale.ld, .plain)
    if scope == .cta then
      return (Rows.TileScale.ld, if deepEP && sem == "acquire" then .atomic .cta .acquire else .plain)
    let mode := match sem with
      | "acquire" => CudaMode.atomic scope .acquire
      | "relaxed" => .atomic scope .relaxed
      | "volatile" => if deepEP then .atomic scope .relaxed else .plain
      | _ => .plain
    return (Rows.TileScale.ld, mode)
  | .st =>
    guard (["weak", "volatile", "relaxed", "release"].contains sem)
    if scope == .cta then
      return (Rows.TileScale.st, if deepEP && sem == "release" then .atomic .cta .release else .plain)
    let mode := match sem with
      | "release" => CudaMode.atomic scope .release
      | "relaxed" => .atomic scope .relaxed
      | _ => .plain
    return (Rows.TileScale.st, mode)
  | .atomAdd =>
    guard (scope != .cta)
    let order ← match sem with
      | "acquire" => some MemOrder.acquire
      | "release" => some .release
      | "acq_rel" => some .acqRel
      | "relaxed" => some .relaxed
      | _ => none
    return (Rows.TileScale.atom_add, .atomic scope order)

/-- Select the S2 instance after validating the pinned call's scope and
semantic strings. A rejected form produces no event. `na` is a cache hint;
the physical operand and any uint32 payload/old-value obligation stay with the caller. -/
def lower (source : Source) (op : Operation) (scope sem : String) (args : Primitive.Args) :
    Option Primitive.Instance := do
  let (row, cuda) ← access source op (← parseScope scope) sem
  row.instantiate { args with cuda }

/-! ## Multimem operations (A4.1 / #93) -/

/-- `MultimemReduceOp` at the TileScale API pin (`multimem.py:15–20`). -/
inductive MultimemReduceOp where
  | add
  | min
  | max
  | none
  deriving DecidableEq, Repr

/-- Parse a `MultimemReduceOp` enum member spelling (`"ADD"`, `"MIN"`, `"MAX"`, `"NONE"`). -/
def parseMultimemReduceOp (name : String) : Option MultimemReduceOp :=
  match name with
  | "ADD" => some .add
  | "MIN" => some .min
  | "MAX" => some .max
  | "NONE" => some .none
  | _ => none

/-- Direct TileScale multimem memory operations (`multimem.py:54–105`, PrimitiveSources §5.5).
`st` broadcasts to every replica; `ldReduce` and `red` take a `reduce_op` whose direct
CUDA path at the pin admits `MultimemReduceOp.add` only. -/
inductive MultimemOp where
  | st
  | ldReduce (op : MultimemReduceOp := .add)
  | red (op : MultimemReduceOp := .add)
  deriving DecidableEq, Repr

/-- Select the W1 event row in `VeriTile.Dist.Event.Instances` for a direct TileScale
multimem call. Per `multimem.py:72–74,101–103` and `MultimemSources.md`, the direct CUDA
path for `multimem_ld_reduce` and `multimem_red` supports `ADD` only; other enum members
are rejected (`none`). -/
def multimemRow? : MultimemOp → Option Primitive.Row
  | .st => some Rows.TileScale.«multimem_st»
  | .ldReduce .add => some Rows.TileScale.«multimem_ld_reduce»
  | .ldReduce _ => none
  | .red .add => some Rows.TileScale.«multimem_red»
  | .red _ => none

/-- Lower a direct TileScale multimem call (`multimem_st`, `multimem_ld_reduce`,
`multimem_red`) to its W1 S2 event instance in `VeriTile.Dist.Event.Instances`.
The caller supplies the resolved per-replica physical cells in `args.cells`.
Under PrimitiveSources §5.5 (E-TS9, W1), every direct multimem row emits plain,
unordered, non-atomic per-replica accesses regardless of `args.cuda`. -/
def lowerMultimem (op : MultimemOp) (args : Primitive.Args) : Option Primitive.Instance := do
  let row ← multimemRow? op
  row.instantiate args

theorem lowerMultimem_st_eq (args : Primitive.Args) :
    lowerMultimem .st args =
      some (.lanes (args.cells.map fun p => [.access .store p .plain])) :=
  rfl

theorem lowerMultimem_ldReduce_add_eq (args : Primitive.Args) :
    lowerMultimem (.ldReduce .add) args =
      some (.lanes (args.cells.map fun p => [.access .load p .plain])) :=
  rfl

theorem lowerMultimem_red_add_eq (args : Primitive.Args) :
    lowerMultimem (.red .add) args =
      some (.lanes (args.cells.map fun p => [.access .update p .plain])) :=
  rfl

theorem lowerMultimem_ldReduce_nonAdd_none {op : MultimemReduceOp} (h : op ≠ .add)
    (args : Primitive.Args) : lowerMultimem (.ldReduce op) args = none := by
  cases op <;> simp [lowerMultimem, multimemRow?] at h ⊢

theorem lowerMultimem_red_nonAdd_none {op : MultimemReduceOp} (h : op ≠ .add)
    (args : Primitive.Args) : lowerMultimem (.red op) args = none := by
  cases op <;> simp [lowerMultimem, multimemRow?] at h ⊢

/-- Every event emitted by `lowerMultimem` is a plain access (W1), regardless of
`args.cuda`. -/
theorem lowerMultimem_event_plain {op : MultimemOp} {args : Primitive.Args}
    {ls : List (List Event)} {lane : List Event} {e : Event}
    (hl : lowerMultimem op args = some (.lanes ls)) (hlane : lane ∈ ls) (he : e ∈ lane) :
    ∃ k p, p ∈ args.cells ∧ e = .access k p .plain := by
  cases op with
  | st =>
    rw [lowerMultimem_st_eq] at hl
    cases hl
    obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hlane
    simp only [List.mem_singleton] at he
    exact ⟨.store, p, hp, he⟩
  | ldReduce r =>
    cases r with
    | add =>
      rw [lowerMultimem_ldReduce_add_eq] at hl
      cases hl
      obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hlane
      simp only [List.mem_singleton] at he
      exact ⟨.load, p, hp, he⟩
    | min | max | none =>
      simp [lowerMultimem, multimemRow?] at hl
  | red r =>
    cases r with
    | add =>
      rw [lowerMultimem_red_add_eq] at hl
      cases hl
      obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hlane
      simp only [List.mem_singleton] at he
      exact ⟨.update, p, hp, he⟩
    | min | max | none =>
      simp [lowerMultimem, multimemRow?] at hl

/-- W1: no event emitted by `multimem_st`, `multimem_ld_reduce` or `multimem_red`
starts a synchronization edge on its own. -/
theorem lowerMultimem_no_syncEdge_left {op : MultimemOp} {args : Primitive.Args}
    {ls : List (List Event)} {lane : List Event} {e : Event}
    (hl : lowerMultimem op args = some (.lanes ls)) (hlane : lane ∈ ls) (he : e ∈ lane)
    (reach : ShmemReach) (p : Addr) (a : Agent) (y : Agent × Event) :
    ¬ SyncEdge reach p (a, e) y := by
  obtain ⟨k, q, _, rfl⟩ := lowerMultimem_event_plain hl hlane he
  cases k with
  | load =>
    rintro ⟨_, _, _, hr, _, _⟩
    simp [Event.releaseOf?, AccessKind.writes] at hr
  | store | update =>
    exact not_syncEdge_of_plain (c := .word q) (.inl rfl)

/-- W1: no event emitted by `multimem_st`, `multimem_ld_reduce` or `multimem_red`
ends a synchronization edge on its own. -/
theorem lowerMultimem_no_syncEdge_right {op : MultimemOp} {args : Primitive.Args}
    {ls : List (List Event)} {lane : List Event} {e : Event}
    (hl : lowerMultimem op args = some (.lanes ls)) (hlane : lane ∈ ls) (he : e ∈ lane)
    (reach : ShmemReach) (p : Addr) (x : Agent × Event) (a : Agent) :
    ¬ SyncEdge reach p x (a, e) := by
  obtain ⟨k, q, _, rfl⟩ := lowerMultimem_event_plain hl hlane he
  cases k with
  | store =>
    rintro ⟨_, _, _, _, ha, _⟩
    simp [Event.acquireOf?, AccessKind.reads] at ha
  | load | update =>
    exact not_syncEdge_of_plain (c := .word q) (.inr rfl)

/-! ## Synchronized `multimem_st` collective specification -/

/-- Validate a TileScale `T.st` call as a releasing flag store for a multimem store
collective. Only an actual releasing atomic mode (`.atomic s o` with `o.releases`) is
accepted; plain (`weak`, `volatile`, default `cta`) and `relaxed` stores are rejected. -/
def releaseMode (source : Source) (scope sem : String) : Option Mode := do
  let (_, cuda) ← access source .st (← parseScope scope) sem
  match cuda with
  | .atomic s o =>
    guard o.releases
    return .atomic s o
  | .plain => none

/-- Validate a TileScale `T.wait_eq` call as an acquiring flag wait for a multimem store
collective, delegating to `Scale.Comm.waitMode`. Only an actual acquiring atomic mode
(`"sys"`/`"gpu"` with `"acquire"`, case-insensitive) is accepted; `"volatile"` (W1 plain
poll) and invalid strings are rejected. -/
def acquireWaitMode (scope semantics : String) : Option Mode := do
  match ← Comm.waitMode scope semantics with
  | .atomic s o =>
    guard o.acquires
    return .atomic s o
  | .plain => none

/-- Staging-free specification of the S6.6 multimem store collective (`MultimemStore`):
a writer's `T.multimem_st` (one W1 plain store per reader's replica) paired with a
validated TileScale releasing flag store (`releaseMode`) and each reader's acquiring
flag wait (`acquireWaitMode`) before copying its replica to its private `result` cell.

`VeriTile.Staging.TileLang.ScaleMultimem` lifts this record to
`VeriTile.Dist.Protocol.MultimemStore` and `MultimemStore.multimemStore_correct`.
Per the 2026-12-09 coordinator decision (after #65 / PR #1418), the S6 multimem
collective covers `multimem_st` only; `multimem_ld_reduce` and `multimem_red` have no
S6 collective. -/
structure MultimemStoreCollective where
  writer : Agent
  readers : List Agent
  replica : Agent → Addr
  result : Agent → Addr
  value : MemCell
  flag : Addr
  release : Mode
  acquire : Mode

/-- Lower a TileScale multimem operation to the S6 multimem store collective
specification. Succeeds only for `MultimemOp.st` when the flag release (`T.st`)
validates as releasing and the flag wait (`T.wait_eq`) validates as acquiring.
`multimem_ld_reduce` and `multimem_red` always return `none`. -/
def lowerMultimemCollective (op : MultimemOp) (source : Source)
    (releaseScope releaseSem waitScope waitSem : String)
    (writer : Agent) (readers : List Agent) (replica result : Agent → Addr)
    (value : MemCell) (flag : Addr) : Option MultimemStoreCollective := do
  guard (op == .st)
  let rel ← releaseMode source releaseScope releaseSem
  let acq ← acquireWaitMode waitScope waitSem
  return ⟨writer, readers, replica, result, value, flag, rel, acq⟩

theorem lowerMultimemCollective_only_st {op : MultimemOp} {source : Source}
    {rs rsem ws wsem : String} {writer : Agent} {readers : List Agent}
    {replica result : Agent → Addr} {value : MemCell} {flag : Addr}
    {c : MultimemStoreCollective}
    (h : lowerMultimemCollective op source rs rsem ws wsem writer readers replica result value flag = some c) :
    op = .st := by
  cases op with
  | st => rfl
  | ldReduce _ => simp [lowerMultimemCollective] at h
  | red _ => simp [lowerMultimemCollective] at h

theorem lowerMultimemCollective_ldReduce_none (r : MultimemReduceOp) (source : Source)
    (rs rsem ws wsem : String) (writer : Agent) (readers : List Agent)
    (replica result : Agent → Addr) (value : MemCell) (flag : Addr) :
    lowerMultimemCollective (.ldReduce r) source rs rsem ws wsem
      writer readers replica result value flag = none :=
  rfl

theorem lowerMultimemCollective_red_none (r : MultimemReduceOp) (source : Source)
    (rs rsem ws wsem : String) (writer : Agent) (readers : List Agent)
    (replica result : Agent → Addr) (value : MemCell) (flag : Addr) :
    lowerMultimemCollective (.red r) source rs rsem ws wsem
      writer readers replica result value flag = none :=
  rfl

/-- The replica broadcast of a lowered collective matches the W1 event row
`Rows.TileScale.«multimem_st»` instantiated on `c.readers.map c.replica`. -/
theorem lowerMultimemCollective_broadcast_eq_w1 (c : MultimemStoreCollective) (args : Primitive.Args) :
    lowerMultimem .st { args with cells := c.readers.map c.replica } =
      some (.lanes (c.readers.map fun a => [.access .store (c.replica a) .plain])) := by
  simp [lowerMultimem_st_eq, List.map_map, Function.comp_def]

/-- The flag-release mode of a lowered collective matches `Scale.Mem.lower` on `T.st`. -/
theorem lowerMultimemCollective_release_eq_lower {source : Source} {rs rsem ws wsem : String}
    {writer : Agent} {readers : List Agent} {replica result : Agent → Addr}
    {value : MemCell} {flag : Addr} {c : MultimemStoreCollective}
    (h : lowerMultimemCollective .st source rs rsem ws wsem
      writer readers replica result value flag = some c)
    (args : Primitive.Args) :
    lower source .st rs rsem { args with cells := [flag] } =
      some (.lanes [[.access .store flag c.release]]) := by
  unfold lowerMultimemCollective at h
  cases hrel : releaseMode source rs rsem with
  | none => simp [hrel] at h
  | some rel =>
    cases hacq : acquireWaitMode ws wsem with
    | none => simp [hrel, hacq] at h
    | some acq =>
      simp [hrel, hacq] at h
      subst h
      unfold releaseMode at hrel
      cases hsc : parseScope rs with
      | none => simp [hsc] at hrel
      | some sc =>
        cases hacc : access source .st sc rsem with
        | none => simp [hsc, hacc] at hrel
        | some rc =>
          rcases rc with ⟨row, cuda⟩
          have hrow : row = Rows.TileScale.«st» := by
            simp only [access, Option.bind_eq_bind, Option.bind_eq_some_iff] at hacc
            obtain ⟨_, _, h2⟩ := hacc
            split at h2 <;> cases h2 <;> rfl
          subst hrow
          cases cuda with
          | plain => simp [hsc, hacc] at hrel
          | atomic s o =>
            by_cases ho : o.releases = Bool.true
            · simp [hsc, hacc, ho] at hrel
              subst hrel
              simp [lower, hsc, hacc]
              rfl
            · simp [hsc, hacc, ho] at hrel

/-- The flag-acquire mode of a lowered collective matches `Scale.Comm.lowerWait .eq`. -/
theorem lowerMultimemCollective_wait_eq_lowerWait {source : Source} {rs rsem ws wsem : String}
    {writer : Agent} {readers : List Agent} {replica result : Agent → Addr}
    {value : MemCell} {flag : Addr} {c : MultimemStoreCollective}
    (h : lowerMultimemCollective .st source rs rsem ws wsem
      writer readers replica result value flag = some c)
    (args : Primitive.Args) :
    Comm.lowerWait .eq ws wsem { args with word := flag, value := 1 } =
      some (.events [.wait (.word flag) .eq 1 c.acquire]) := by
  unfold lowerMultimemCollective at h
  cases hrel : releaseMode source rs rsem with
  | none => simp [hrel] at h
  | some rel =>
    cases hacq : acquireWaitMode ws wsem with
    | none => simp [hrel, hacq] at h
    | some acq =>
      simp [hrel, hacq] at h
      subst h
      unfold acquireWaitMode at hacq
      cases hm : Comm.waitMode ws wsem with
      | none => simp [hm] at hacq
      | some m =>
        cases m with
        | plain => simp [hm] at hacq
        | atomic s o =>
          by_cases ho : o.acquires = Bool.true
          · simp [hm, ho] at hacq
            subst hacq
            simpa using Comm.lowerWait_eq hm .eq { args with word := flag, value := 1 }
          · simp [hm, ho] at hacq

theorem lowerMultimemCollective_sys_eq (source : Source)
    (writer : Agent) (readers : List Agent) (replica result : Agent → Addr)
    (value : MemCell) (flag : Addr) :
    lowerMultimemCollective .st source "sys" "release" "sys" "acquire"
        writer readers replica result value flag =
      some ⟨writer, readers, replica, result, value, flag,
        .atomic .sys .release, .atomic .sys .acquire⟩ := by
  cases source <;> rfl

theorem lowerMultimemCollective_gpu_eq (source : Source)
    (writer : Agent) (readers : List Agent) (replica result : Agent → Addr)
    (value : MemCell) (flag : Addr) :
    lowerMultimemCollective .st source "gpu" "release" "gpu" "acquire"
        writer readers replica result value flag =
      some ⟨writer, readers, replica, result, value, flag,
        .atomic .gpu .release, .atomic .gpu .acquire⟩ := by
  cases source <;> rfl

/-- System-scope flag release + acquire on a lowered `multimem_st` collective yields
both `Mode.Pairs` and `SyncEdge` across arbitrary agents (including distinct ranks). -/
theorem lowerMultimemCollective_sys_syncEdge (source : Source)
    (writer reader : Agent) (readers : List Agent) (replica result : Agent → Addr)
    (value : MemCell) (flag p : Addr) (reach : ShmemReach) :
    ∃ c, lowerMultimemCollective .st source "sys" "release" "sys" "acquire"
        writer readers replica result value flag = some c ∧
      Mode.Pairs reach p writer reader c.release c.acquire ∧
      SyncEdge reach p
        (writer, .bump ⟨.word flag, .set, 1, c.release⟩)
        (reader, .wait (.word flag) .eq 1 c.acquire) := by
  refine ⟨⟨writer, readers, replica, result, value, flag,
      .atomic .sys .release, .atomic .sys .acquire⟩,
    lowerMultimemCollective_sys_eq source writer readers replica result value flag, ?_, ?_⟩
  · simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers]
  · exact ⟨.word flag, .atomic .sys .release, .atomic .sys .acquire, rfl, rfl,
      by simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers]⟩

/-- Reverse control: GPU-scope flag release + acquire on a lowered `multimem_st`
collective yields neither `Mode.Pairs` nor `SyncEdge` when writer and reader are on
different ranks. -/
theorem lowerMultimemCollective_gpu_crossRank_no_syncEdge (source : Source)
    {writer reader : Agent} (hne : writer.rankOf ≠ reader.rankOf)
    (readers : List Agent) (replica result : Agent → Addr)
    (value : MemCell) (flag p : Addr) (reach : ShmemReach) :
    ∃ c, lowerMultimemCollective .st source "gpu" "release" "gpu" "acquire"
        writer readers replica result value flag = some c ∧
      ¬ Mode.Pairs reach p writer reader c.release c.acquire ∧
      ¬ SyncEdge reach p
        (writer, .bump ⟨.word flag, .set, 1, c.release⟩)
        (reader, .wait (.word flag) .eq 1 c.acquire) := by
  refine ⟨⟨writer, readers, replica, result, value, flag,
      .atomic .gpu .release, .atomic .gpu .acquire⟩,
    lowerMultimemCollective_gpu_eq source writer readers replica result value flag, ?_, ?_⟩
  · simp [Mode.Pairs, Scope.covers, hne]
  · exact not_syncEdge_of_acquire_gpu (c := .word flag) (o := .acquire) rfl hne

end VeriTile.TileLang.Scale.Mem
