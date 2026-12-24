import VeriTile.TileLang.Scale.PutCut

/-! UNSIGNED (#2804 F3b). The vectorized `T.put_warp` (`enable_aggressive_vectorize=True`) and
the hoisting of `T.alloc_var` cell indices, for the cut arm `Cursor.resolvePutWarpVec`.

**Vectorized copy.** At TileScale `9ba8a605`, `cp_warp<N, U, true>` (`copy.h:230–242`) casts both
pointers to `int4` and runs `cp_warp_impl<sizeof(dtype) * N / 16, U>` (`copy.h:201–220`) on
16-byte chunks: lane `l` copies the chunks `j < N_int4` with `j % 32 = l`, each as one
`ld.global.nc.v4` and one `st.global.na.v4`. A chunk holds `chunk d = 16 / sizeof(d)` elements.
The cut issues, per element of each of its chunks in order, the load and the store of the
signed row `Rows.TileScale.«put_warp»`, as F3 does per element; only the lane assignment
(`elem`) and the order change. DL-156: one 16-byte access is modelled as `chunk d` element
pairs, and the region bases are assumed 16-byte aligned.

`N_int4` truncates, so the cut requires `size % chunk d = 0` (`sizeof(d) * size % 16 = 0`), and
it requires both start offsets to be multiples of `chunk d` (16-byte aligned within the region).

**Cell indices.** After the thread-body rewrite of `Scale/Scoped.lean`, an index that reads a
`T.alloc_var` local `x` is the cell read `x[0]` of the thread's own scoped cell. The cursor's
cut sees no memory (`Cursor.cutAfter`), so `hoist` moves each such read into a local
assignment `cellName x = x[0]` right before the call, and the call indexes with the name. The
assignment runs in the thread's local segment, a private read of the value stored there
(`hoist_binds`). -/

namespace VeriTile.TileLang.Scale.PutVec
open Lean VeriTile.Dist
open VeriTile.Triton (TileDType)

/-! ## Chunks -/

/-- Elements per 16-byte chunk: `16 / sizeof(d)`. Cells with no byte size in TileScale
(`real`, `bool`, `nat`, pointers) have none. -/
def chunk : TileDType → Bool → Option Nat
  | .int, Bool.false | .fp32, _ => some 4
  | .int, Bool.true => some 2
  | .fp16, _ | .bf16, _ => some 8
  | .f8e4, _ | .f8e5, _ => some 16
  | _, _ => none

/-- Element `m` of lane `lane`: element `m % c` of the lane's chunk `m / c`, which is the
chunk `lane + 32 * (m / c)` of the copy. -/
def elem (c lane m : Nat) : Nat := (lane + 32 * (m / c)) * c + m % c

theorem chunk_pos {d : TileDType} {b : Bool} {c : Nat} (h : chunk d b = some c) : 0 < c := by
  cases d <;> cases b <;> simp [chunk] at h <;> omega

theorem elem_one (lane m : Nat) : elem 1 lane m = lane + 32 * m := by
  simp [elem, Nat.mod_one]

/-- Whether the call passes the literal `enable_aggressive_vectorize=True`. -/
def vectorized (v : Option Value) : Bool :=
  match v with
  | some (.boolean Bool.true) => Bool.true
  | _ => Bool.false

/-! ## One event -/

/-- Event `k` of lane `lane`: the load (even `k`) or the store (odd `k`) of element
`elem c lane (k / 2)`, both read off the signed row, as `PutCut.step` does. After a store,
`again` continues with the lane's next element, or `done` resumes after its last. -/
def step {α : Type} (a : Agent) (P : PutCut.Plan) (c lane k : Nat) (value : Option Expr.Scalar)
    (again : Nat → Option Expr.Scalar → α) (done : α) : Except String (Next (Except String α)) := do
  let i := elem c lane (k / 2)
  unless i < P.size do throw "put_warp lane has no element"
  let some (.lanes [[ld, st]]) := Primitive.Rows.TileScale.«put_warp».instantiate (P.args a i)
    | throw "unexpected put_warp row instance"
  if k % 2 = 0 then
    return .emitGroup ⟨a, ld, .noValue⟩ [] (PutCut.loadResult (again (k + 1)))
  else
    let some v := value | throw "missing put_warp value"
    let some x := PutCut.ofScalar v | throw "unsupported put_warp value"
    return .emitGroup ⟨a, st, .store x⟩ [] fun _ =>
      .ok (if elem c lane (k / 2 + 1) < P.size then again (k + 1) none else done)

/-! ## Facts -/

/-- **Lane footprint.** For chunks of `c` elements, the elements of lane `lane` below `n` are
those `i < n` whose chunk `i / c` is on lane `lane`, the chunks lane `lane` copies in
`cp_warp_impl<N_int4>`. -/
theorem lane_elem_iff {c lane i n : Nat} (hc : 0 < c) (hl : lane < 32) :
    ((∃ m, i = elem c lane m) ∧ i < n) ↔ (i < n ∧ i / c % 32 = lane) := by
  constructor
  · rintro ⟨⟨m, rfl⟩, h⟩
    refine ⟨h, ?_⟩
    have hm : m % c < c := Nat.mod_lt _ hc
    have : ((lane + 32 * (m / c)) * c + m % c) / c = lane + 32 * (m / c) := by
      rw [Nat.add_comm, Nat.add_mul_div_right _ _ hc, Nat.div_eq_of_lt hm, Nat.zero_add]
    simp only [elem, this]
    omega
  · rintro ⟨h, hm⟩
    refine ⟨⟨(i / c / 32) * c + i % c, ?_⟩, h⟩
    have h1 : ((i / c / 32) * c + i % c) / c = i / c / 32 := by
      rw [Nat.add_comm, Nat.add_mul_div_right _ _ hc, Nat.div_eq_of_lt (Nat.mod_lt _ hc), Nat.zero_add]
    have h2 : ((i / c / 32) * c + i % c) % c = i % c := by
      rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_mod]
    simp only [elem, h1, h2]
    have h3 : lane + 32 * (i / c / 32) = i / c := by omega
    rw [h3, Nat.div_add_mod']

theorem step_load {α : Type} {a : Agent} {P : PutCut.Plan} {c lane j : Nat}
    {value : Option Expr.Scalar} {again : Nat → Option Expr.Scalar → α} {done : α}
    (hi : elem c lane j < P.size) :
    step a P c lane (2 * j) value again done =
      .ok (.emitGroup ⟨a, .access .load (PutCut.shift P.src (elem c lane j)) .plain, .noValue⟩ []
        (PutCut.loadResult (again (2 * j + 1)))) := by
  have h2 : 2 * j / 2 = j := by omega
  simp [step, h2, hi, PutCut.row_args] <;> rfl

theorem step_store {α : Type} {a : Agent} {P : PutCut.Plan} {c lane j : Nat} {v : Expr.Scalar}
    {x : VeriTile.Triton.MemCell} {again : Nat → Option Expr.Scalar → α} {done : α}
    (hi : elem c lane j < P.size) (hx : PutCut.ofScalar v = some x) :
    step a P c lane (2 * j + 1) (some v) again done =
      .ok (.emitGroup ⟨a, .access .store (PutCut.shift P.dst (elem c lane j)) .plain, .store x⟩ []
        fun _ => .ok (if elem c lane (j + 1) < P.size then again (2 * j + 2) none else done)) := by
  have h2 : (2 * j + 1) / 2 = j := by omega
  have h3 : (2 * j + 1) % 2 = 1 := by omega
  simp [step, h2, hi, PutCut.row_args, hx, h3] <;> rfl

/-! ## Hoisting cell indices -/

/-- The index `[0]` of a scalar cell. -/
def zero : List Index := [.atIndex (.integer 0)]

/-- A numeric last component: no Python identifier spells it, and it is not an attribute base
(`Params.attributeBase`), so the index stays a scalar name. -/
def cellName (x : Name) : Name := .num (.str x "#put_warp_cell") 0

/-- The value with every cell read `x[0]` replaced by `cellName x`, and the cells it reads.
Only the integer index forms of the DeepEP sites are traversed. -/
def cells : Value → Value × List Name
  | .index x [.atIndex (.integer 0)] => (.ident (cellName x), [x])
  | .binary op u w => let a := cells u; let b := cells w; (.binary op a.1 b.1, a.2 ++ b.2)
  | .neg u => let a := cells u; (.neg a.1, a.2)
  | v => (v, [])

/-- The coordinates of `T.address_of(b[cs])` with their cell reads replaced. -/
def coords : List Index → List Index × List Name
  | [] => ([], [])
  | .atIndex v :: cs => let a := cells v; let b := coords cs; (.atIndex a.1 :: b.1, a.2 ++ b.2)
  | i :: cs => let b := coords cs; (i :: b.1, b.2)

def address : Value → Value × List Name
  | .call `T.address_of [.pos (.index b cs)] =>
    let a := coords cs; (.call `T.address_of [.pos (.index b a.1)], a.2)
  | v => (v, [])

def argument : Argument → Argument × List Name
  | .pos v => let a := address v; (.pos a.1, a.2)
  | .keyword k v => let a := address v; (.keyword k a.1, a.2)

/-- `T.put_warp` with its address cell reads moved into assignments right before it. -/
def hoistPut (args : List Argument) : List Statement :=
  let a := args.map argument
  (a.flatMap (·.2)).eraseDups.map (fun x => .assign (.variable (cellName x)) (.index x zero)) ++
    [.invoke `T.put_warp (a.map (·.1))]

mutual
/-- Hoist the cell indices of every `T.put_warp`, also under local control flow. -/
def hoistStmt : Statement → List Statement
  | .invoke `T.put_warp args => hoistPut args
  | .branch c y n => [.branch c (hoistList y) (hoistList n)]
  | .loop bs it args body => [.loop bs it args (hoistList body)]
  | .whileLoop c body => [.whileLoop c (hoistList body)]
  | s => [s]
def hoistList : List Statement → List Statement
  | [] => []
  | s :: ss => hoistStmt s ++ hoistList ss
end

/-- A put without cell reads is unchanged. -/
theorem hoistPut_of_nil {args : List Argument} (h : ((args.map argument).flatMap (·.2)) = [])
    (hm : args.map (fun a => (argument a).1) = args) :
    hoistPut args = [.invoke `T.put_warp args] := by
  simp only [hoistPut, h, List.eraseDups_nil, List.map_nil, List.nil_append, List.map_map]
  simp only [Function.comp_def, hm]

end VeriTile.TileLang.Scale.PutVec
