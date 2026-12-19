import VeriTile.Dist.Exec
import VeriTile.TileLang.Ops.Reduce

/-! A5.6 (#100). `T.atomic_add`, `T.atomic_max`, `T.atomic_min`, `T.atomic_load` and
`T.atomic_store` on one resolved cell, mapped to the S2 scoped atomic pattern.

Signed by the owner on 2026-12-19 (A5.6, #100, owner list 52 item 8): the theorems whose
docstrings begin "Signed", and the definitions in their definition closure (docstrings
beginning "Frozen"). Not signed: `atomicLoad`, `atomicStore` and the lemmas without a "Signed"
docstring.

An atomic is not a `Contract` (a sequential segment): it is one S3 event of the calling agent
(`Emission`), an atomic access of the cell at `gpu` scope. The scheduler of the distributed
execution (`VeriTile.Dist.Exec`) interleaves it with the events of other agents, and an update
applies its operation to the cell's value at the moment it fires.

Scope: every pinned CUDA template uses device scope (`atomicAdd`, `cuda::atomic_ref<…,
thread_scope_device>`, PTX `.gpu`; `src/tl_templates/cuda/atomic.h` at TileLang `35850c06`),
so the event's scope is `gpu` whatever space the cell is in.

Order: `memory_order` must be one of the names the pinned frontend accepts
(`tilelang/language/atomic.py` L10–21); another string fails. `T.atomic_add`, `T.atomic_max`
and `T.atomic_min` are `relaxed` whatever the order. The void scalar `AtomicAdd` drops
`memory_order` (except half and bfloat16 on sm90 and later; `atomic.h` L468–511), but
`AtomicMax`/`AtomicMin` (L366–367, L429–430), `AtomicAddRet` (L556–557) and the vector paths
(L107–301) honour it; the model maps every read-modify-write to `relaxed` as a deliberate
weakening: it states fewer synchronization edges than the hardware provides. `T.atomic_load`
maps `consume`, `acquire` and `seq_cst` (its default) to `acquire`; `T.atomic_store` maps
`release` and `seq_cst` (its default) to `release`. That what is proved for the weaker mapped
order also holds for the stronger one is argued from these fewer edges, not proved.

Values: on floating dtypes the operation is that of the real model (`lift₂`, no rounding, `⊥`
propagates); on `int` and `nat` it is unbounded, as in the Triton model's atomic add (#696):
int32 wrap-around is not modelled. The operand must already have the cell's dtype; the builder
converts literals. -/
namespace VeriTile.TileLang.Ops
open Lean VeriTile.Dist
open VeriTile.Triton (MemCell TileDType)

/-- Frozen (A5.6, #100). The read-modify-write atomics. -/
inductive AtomicKind where
  | add | max | min
  deriving DecidableEq, Repr

/-- Frozen (A5.6, #100). The operation of an atomic kind on reals. -/
noncomputable def AtomicKind.realOp : AtomicKind → ℝ → ℝ → ℝ
  | .add => (· + ·)
  | .max => Max.max
  | .min => Min.min

/-- Frozen (A5.6, #100). The operation of an atomic kind on integers. -/
def AtomicKind.intOp : AtomicKind → Int → Int → Int
  | .add => (· + ·)
  | .max => Max.max
  | .min => Min.min

/-- Frozen (A5.6, #100). The operation of an atomic kind on naturals. -/
def AtomicKind.natOp : AtomicKind → Nat → Nat → Nat
  | .add => (· + ·)
  | .max => Max.max
  | .min => Min.min

/-- Frozen (A5.6, #100). The new cell an atomic of kind `k` with operand `v` makes of the old cell, at the
operand's dtype. A floating cell of another dtype reads as `⊥`; an integer cell of another
dtype reads as 0. -/
noncomputable def AtomicKind.apply (k : AtomicKind) (v old : MemCell) : MemCell :=
  match floatDType? v.1, v with
  | some f, _ => floatCell f (lift₂ k.realOp (readFloat f old) (readFloat f v))
  | none, ⟨.int, b⟩ => .of .int (k.intOp ((old.readAs .int).getD 0) b)
  | none, ⟨.nat, b⟩ => .of .nat (k.natOp ((old.readAs .nat).getD 0) b)
  | none, _ => old

/-- Frozen (A5.6, #100). The dtypes an atomic read-modify-write admits. -/
def atomicDType : TileDType → Bool
  | .int | .nat => true
  | d => (floatDType? d).isSome

/-- Frozen (A5.6, #100). The memory-order names the pinned frontend accepts (`_MEMORY_ORDER_ID_MAP`). -/
def memoryOrderNames : List String :=
  ["relaxed", "consume", "acquire", "release", "acq_rel", "seq_cst"]

/-- Frozen (A5.6, #100). The event of `T.atomic_<k>(dst, value, memory_order)` on the resolved cell `p`
by `agent`: an atomic update at `gpu` scope, relaxed. -/
noncomputable def atomicRMW (k : AtomicKind) (agent : Agent) (p : Addr) (value : MemCell)
    (order : Option String) : Option Emission := do
  unless order.all memoryOrderNames.contains && atomicDType value.1 do none
  return ⟨agent, .access .update p (.atomic .gpu .relaxed), .update (k.apply value)⟩

/-- UNSIGNED. The event of `T.atomic_load(src, memory_order)` on the resolved cell `p`: an
atomic load at `gpu` scope, `acquire` unless the order is `relaxed`. -/
def atomicLoad (agent : Agent) (p : Addr) (order : Option String) : Option Emission := do
  let o ← match order.getD "seq_cst" with
    | "relaxed" => some MemOrder.relaxed
    | "consume" | "acquire" | "seq_cst" => some .acquire
    | _ => none
  return ⟨agent, .access .load p (.atomic .gpu o), .noValue⟩

/-- UNSIGNED. The event of `T.atomic_store(dst, value, memory_order)` on the resolved cell `p`:
an atomic store at `gpu` scope, `release` unless the order is `relaxed`. -/
def atomicStore (agent : Agent) (p : Addr) (value : MemCell) (order : Option String) :
    Option Emission := do
  let o ← match order.getD "seq_cst" with
    | "relaxed" => some MemOrder.relaxed
    | "release" | "seq_cst" => some .release
    | _ => none
  return ⟨agent, .access .store p (.atomic .gpu o), .store value⟩

/-! ## Statements -/

/-- Signed (A5.6, #100). An admitted atomic read-modify-write is an atomic update of its cell at `gpu` scope,
relaxed, that applies its operation to the old value. -/
theorem atomicRMW_eq (k : AtomicKind) (agent : Agent) (p : Addr) {value : MemCell}
    {order : Option String} (h : (order.all memoryOrderNames.contains && atomicDType value.1) = true) :
    atomicRMW k agent p value order =
      some ⟨agent, .access .update p (.atomic .gpu .relaxed), .update (k.apply value)⟩ := by
  simp only [atomicRMW, h]; rfl

/-- Signed (A5.6, #100). An unknown memory-order name, or a boolean or pointer operand, produces no event. -/
theorem atomicRMW_eq_none (k : AtomicKind) (agent : Agent) (p : Addr) {value : MemCell}
    {order : Option String} (h : (order.all memoryOrderNames.contains && atomicDType value.1) = false) :
    atomicRMW k agent p value order = none := by
  simp only [atomicRMW, h]; rfl

/-- Signed (A5.6, #100). Two atomic adds of naturals commute: their final cell does not depend on their order. -/
theorem AtomicKind.add_comm_nat (a b : Nat) (old : MemCell) :
    AtomicKind.add.apply (.of .nat b) (AtomicKind.add.apply (.of .nat a) old) =
      AtomicKind.add.apply (.of .nat a) (AtomicKind.add.apply (.of .nat b) old) := by
  show MemCell.of .nat (((MemCell.of .nat ((old.readAs .nat).getD 0 + a)).readAs .nat).getD 0 + b) =
    MemCell.of .nat (((MemCell.of .nat ((old.readAs .nat).getD 0 + b)).readAs .nat).getD 0 + a)
  simp only [MemCell.readAs_of_same, Option.getD_some]
  rw [Nat.add_right_comm]

end VeriTile.TileLang.Ops
