import VeriTile.TileLang.Scale.MemCut
import VeriTile.Dist.Exec

/-! UNSIGNED (#2804 F3). Per-lane state, copy ranges and cell values for the `T.put_warp`
cut arm of the TileScale cursor (`Cursor.resolvePutWarp`).

At the DeepEP pin `9ba8a605`, `put_warp` lowers to `tl::cp_warp` (`remote_copy.cc:91–122`,
`copy.h:198–220`): lane `l` of the warp copies the elements `i < size` with `i % 32 = l`, each
as a plain load of `src + i` and a plain store of `dst + i`, the destination on the peer unless
`dst_pe` is the literal `-1`. Each thread is its own actor; its lane is `t % 32` for thread `t`
of a one-dimensional block.

As for the barrier cut (`SyncCut`), the progress lives in the cursor's bindings, under names
that no Python identifier can spell, while `T.put_warp` stays at the head of the statements:

- `stepName`: how many events of this call the thread has issued. Event `k` belongs to the
  element `lane + 32 * (k / 2)`; an even `k` is its load, an odd `k` its store. A missing
  binding is the count 0.
- `valueName`: the value of the last load, until its store.

After the lane's last store both bindings are dropped and the statements after the call
resume. DL-113: the thread issues the pairs element by element, not in `cp_warp`'s unrolled
order (all loads of a round before its stores). The cursor admits only ranges that are
disjoint (`disjoint_ne`), so no load of the call reads a cell that a store of the call
writes. -/

namespace VeriTile.TileLang.Scale.PutCut
open Lean VeriTile.Dist
open VeriTile.Triton (MemCell TileCarrier TileDType)

/-- Not a Python identifier, so no source name collides with it. -/
def stepName : Name := .str .anonymous "#put_warp_step"

/-- Not a Python identifier, so no source name collides with it. -/
def valueName : Name := .str .anonymous "#put_warp_value"

def reserved (n : Name) : Bool := n == stepName || n == valueName

/-- The bindings without the two reserved names. -/
def clear (names : List (Name × Expr.Scalar)) : List (Name × Expr.Scalar) :=
  names.filter fun x => !reserved x.1

/-- Event `k` of the call is next; `v` is the value of the last load, if it is pending. -/
def bind (k : Nat) (v : Option Expr.Scalar) (names : List (Name × Expr.Scalar)) :
    List (Name × Expr.Scalar) :=
  (stepName, .integer k) :: match v with
    | some v => (valueName, v) :: names
    | none => names

def stepOf (names : List (Name × Expr.Scalar)) : Except String Nat :=
  match names.lookup stepName with
  | none => .ok 0
  | some (.integer k) => if 0 ≤ k then .ok k.toNat else .error "negative put_warp step"
  | some _ => .error "put_warp step is not an integer"

/-! ## Cell values -/

/-- The cell dtypes a copy carries through a binding. -/
def supported : TileDType → Bool
  | .nat | .ptr | .blockPtr => Bool.false
  | _ => Bool.true

/-- A loaded cell as a binding. -/
def toScalar : MemCell → Option Expr.Scalar
  | ⟨.int, i⟩ => some (.integer i)
  | ⟨.bool, b⟩ => some (.boolean b)
  | ⟨.real, x⟩ => some (.float .real x)
  | ⟨.fp32, x⟩ => some (.float .fp32 x)
  | ⟨.fp16, x⟩ => some (.float .fp16 x)
  | ⟨.bf16, x⟩ => some (.float .bf16 x)
  | ⟨.f8e4, x⟩ => some (.float .f8e4 x)
  | ⟨.f8e5, x⟩ => some (.float .f8e5 x)
  | _ => none

/-- The cell a binding stores. -/
def ofScalar : Expr.Scalar → Option MemCell
  | .integer i => some ⟨.int, i⟩
  | .boolean b => some ⟨.bool, b⟩
  | .float d x => some ⟨d.toTileDType, d.ofWithBot x⟩
  | _ => none

/-- **Round trip.** The store writes exactly the cell the load returned. -/
theorem ofScalar_toScalar {c : MemCell} {v : Expr.Scalar} (h : toScalar c = some v) :
    ofScalar v = some c := by
  obtain ⟨d, x⟩ := c
  cases d <;> simp only [toScalar, Option.some.injEq, reduceCtorEq] at h <;> subst h <;> rfl

/-- Every cell of a supported dtype has a binding. -/
theorem toScalar_isSome {d : TileDType} (x : TileCarrier d) (h : supported d = Bool.true) :
    (toScalar ⟨d, x⟩).isSome := by
  cases d <;> first | rfl | cases h

/-! ## Copy ranges -/

/-- The first cells of the source and destination ranges, the destination on its peer. -/
structure Plan where
  src : Addr
  dst : Addr
  size : Nat

def shift (p : Addr) (i : Nat) : Addr := {p with offset := p.offset + i}

/-- The two ranges of `n` cells from `s` and from `d` share no cell. -/
def disjoint (s d : Addr) (n : Nat) : Bool :=
  decide (s.space ≠ d.space ∨ s.region ≠ d.region ∨ s.offset + n ≤ d.offset ∨ d.offset + n ≤ s.offset)

theorem disjoint_ne {s d : Addr} {n i j : Nat} (h : disjoint s d n = Bool.true) (hi : i < n)
    (hj : j < n) : shift s i ≠ shift d j := by
  intro he
  obtain ⟨sp, sr, so⟩ := s
  obtain ⟨dp, dr, d_o⟩ := d
  simp only [shift, Addr.mk.injEq] at he
  obtain ⟨rfl, rfl, he⟩ := he
  simp only [disjoint, ne_eq, not_true_eq_false, false_or, decide_eq_true_eq] at h
  omega

/-- The one-pair arguments of the signed row `Rows.TileScale.«put_warp»` for element `i`. -/
def Plan.args (P : Plan) (a : Agent) (i : Nat) : Primitive.Args :=
  {MemCut.args a (shift P.dst i) with src := [shift P.src i], dst := [shift P.dst i]}

/-- `T.address_of(buf[i_0, …, i_k])` with `n` elements from `i_k` on: the last index becomes
the slice `i_k : i_k + n`, which `Region.select` bounds by the last axis, of stride 1. -/
noncomputable def range (f : Expr.Frame) (v : Value) (n : Nat) : Except String Expr.Region := do
  let .call `T.address_of [.pos (.index b cs)] := v | throw "expected T.address_of of one buffer element"
  unless !cs.isEmpty && (Params.indicesNames cs).isEmpty do throw "expected scalar put_warp indices"
  let some (.region view) := f.names.lookup b | throw "unbound put_warp buffer"
  let subs ← Expr.subscripts f cs
  let some (.point i) := subs.getLast? | throw "expected a put_warp element index"
  let r ← view.select (subs.dropLast ++ [.range (some i) (some (i + n))])
  unless r.axes.map (·.stride) == [1] do throw "put_warp range is not contiguous"
  return r

/-! ## One event -/

/-- The continuation of a load: bind the returned cell. -/
def loadResult {α : Type} (again : Option Expr.Scalar → α) :
    List (Option MemCell) → Except String α
  | [some c] => match toScalar c with
    | some v => .ok (again (some v))
    | none => .error "unsupported put_warp cell"
  | _ => .error "expected a single put_warp load result"

/-- Event `k` of lane `lane`: the load (even `k`) or the store (odd `k`) of the element
`lane + 32 * (k / 2)`, both read off the signed row. After a store, `again` continues with
the lane's next element, or `done` resumes after its last. -/
def step {α : Type} (a : Agent) (P : Plan) (lane k : Nat) (value : Option Expr.Scalar)
    (again : Nat → Option Expr.Scalar → α) (done : α) : Except String (Next (Except String α)) := do
  let i := lane + 32 * (k / 2)
  unless i < P.size do throw "put_warp lane has no element"
  let some (.lanes [[ld, st]]) := Primitive.Rows.TileScale.«put_warp».instantiate (P.args a i)
    | throw "unexpected put_warp row instance"
  if k % 2 = 0 then
    return .emitGroup ⟨a, ld, .noValue⟩ [] (loadResult (again (k + 1)))
  else
    let some v := value | throw "missing put_warp value"
    let some c := ofScalar v | throw "unsupported put_warp value"
    return .emitGroup ⟨a, st, .store c⟩ [] fun _ =>
      .ok (if i + 32 < P.size then again (k + 1) none else done)

/-! ## Facts -/

/-- The row's one lane is the plain load of the source cell and the plain store of the
destination cell (`Comm.copy_lane_eq_ld_st`). -/
theorem row_args (P : Plan) (a : Agent) (i : Nat) :
    Primitive.Rows.TileScale.«put_warp».instantiate (P.args a i) =
      some (.lanes [[.access .load (shift P.src i) .plain, .access .store (shift P.dst i) .plain]]) :=
  rfl

/-- **Lane footprint.** The elements `lane + 32 * j` below `n` are those `i < n` with
`i % 32 = lane`, the elements lane `lane` copies in `cp_warp_impl`. -/
theorem lane_elem_iff {lane i n : Nat} (hl : lane < 32) :
    ((∃ j, i = lane + 32 * j) ∧ i < n) ↔ (i < n ∧ i % 32 = lane) := by
  constructor
  · rintro ⟨⟨j, rfl⟩, h⟩
    exact ⟨h, by omega⟩
  · rintro ⟨h, hm⟩
    exact ⟨⟨i / 32, by omega⟩, h⟩

theorem reserved_stepName : reserved stepName = Bool.true := by decide

theorem reserved_valueName : reserved valueName = Bool.true := by decide

theorem clear_clear (names : List (Name × Expr.Scalar)) : clear (clear names) = clear names := by
  simp [clear, List.filter_filter]

theorem clear_bind (k : Nat) (v : Option Expr.Scalar) (names : List (Name × Expr.Scalar)) :
    clear (bind k v names) = clear names := by
  cases v <;> simp [bind, clear, List.filter_cons, reserved_stepName, reserved_valueName]

theorem stepOf_bind (k : Nat) (v : Option Expr.Scalar) (names : List (Name × Expr.Scalar)) :
    stepOf (bind k v names) = .ok k := by
  simp [stepOf, bind, List.lookup]

theorem lookup_value_bind (k : Nat) (v : Expr.Scalar) (names : List (Name × Expr.Scalar)) :
    (bind k (some v) names).lookup valueName = some v := by
  have : (valueName == stepName) = Bool.false := by decide
  simp [bind, List.lookup, this]

theorem step_load {α : Type} {a : Agent} {P : Plan} {lane j : Nat} {value : Option Expr.Scalar}
    {again : Nat → Option Expr.Scalar → α} {done : α} (hi : lane + 32 * j < P.size) :
    step a P lane (2 * j) value again done =
      .ok (.emitGroup ⟨a, .access .load (shift P.src (lane + 32 * j)) .plain, .noValue⟩ []
        (loadResult (again (2 * j + 1)))) := by
  have h2 : 2 * j / 2 = j := by omega
  simp [step, h2, hi, row_args] <;> rfl

theorem step_store {α : Type} {a : Agent} {P : Plan} {lane j : Nat} {v : Expr.Scalar}
    {c : MemCell} {again : Nat → Option Expr.Scalar → α} {done : α}
    (hi : lane + 32 * j < P.size) (hc : ofScalar v = some c) :
    step a P lane (2 * j + 1) (some v) again done =
      .ok (.emitGroup ⟨a, .access .store (shift P.dst (lane + 32 * j)) .plain, .store c⟩ []
        fun _ => .ok (if lane + 32 * j + 32 < P.size then again (2 * j + 2) none else done)) := by
  have h2 : (2 * j + 1) / 2 = j := by omega
  have h3 : (2 * j + 1) % 2 = 1 := by omega
  simp [step, h2, hi, row_args, hc, h3] <;> rfl

end VeriTile.TileLang.Scale.PutCut
