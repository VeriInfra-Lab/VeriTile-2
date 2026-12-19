import VeriTile.TileLang.Ops.Reduce

/-! A5.6 (#100). The epochs of a reducer (`T.alloc_reducer`): init, accumulate, finalize.

Signed by the owner on 2026-12-19 (A5.6, #100, owner list 52 item 8): the theorems whose
docstrings begin "Signed", and the definitions in their definition closure (docstrings
beginning "Frozen"). Not signed: `reducerKind?`, `Epoch.init`, `Epoch.update` and the lemmas
without a "Signed" docstring.

The pinned reducer (`tilelang/language/allocate.py` L295–331, `reduce_op.py` L367–480 at
TileLang `35850c06`) is a deferred reduction: `T.reducer_init` opens an epoch, optionally with
a starting value, `T.reducer_update(acc[i], c)` contributes `c` to logical output `i`, and
`T.finalize_reducer(acc, dst)` combines the starting value once with every contribution and
writes the logical result into `dst`. The compiler chooses the physical storage and
the communication between threads, and rejects ordinary reads and writes of the reducer.

The model keeps the logical state of one epoch (`Epoch`): no physical storage, so a
contribution is combined exactly once whatever the layout. Every operation in the wrong epoch
fails (`none`), and the logical value of an output is readable only after finalize
(`Epoch.read`); before that it fails in every epoch (`read_before_finalize_fails`). The value is
the fold of the starting value and the contributions in issue order (`Epoch.result`). Finalize is a write contract on `dst`
(`finalizeContract`).

Admitted ops: `sum`, `max`, `min` on floating dtypes. The bitwise ops need integer values and
fail. An output with no starting value and no contribution is 0 for `sum` and `⊥` for `max`
and `min`, which have no identity in the real model. -/
namespace VeriTile.TileLang.Ops
open Lean VeriTile.Dist
open VeriTile.Triton (MemCell)

/-- UNSIGNED. The reduction of an admitted `op=` string; the bitwise ops fail. -/
def reducerKind? : String → Option ReduceKind
  | "sum" => some .sum
  | "max" => some .max
  | "min" => some .min
  | _ => none

/-- Frozen (A5.6, #100). The logical state of a reducer: no open epoch, an open epoch with its starting
value per output and its contributions in issue order, or a closed epoch with its results. -/
inductive Epoch where
  | idle
  | opened (init : Option (List Nat → WithBot ℝ)) (contribs : List (List Nat × WithBot ℝ))
  | closed (result : List Nat → WithBot ℝ)

/-- Frozen (A5.6, #100). The result at output `i` of an epoch with starting value `init` and
contributions `cs`: the fold of the starting value and the contributions to `i`, in order. -/
noncomputable def Epoch.result (kind : ReduceKind) (init : Option (List Nat → WithBot ℝ))
    (cs : List (List Nat × WithBot ℝ)) (i : List Nat) : WithBot ℝ :=
  match (init.map (· i)).toList ++ (cs.filter (·.1 = i)).map (·.2) with
  | [] => if kind = .sum then some 0 else ⊥
  | x :: xs => xs.foldl (lift₂ kind.op) x

/-- UNSIGNED. `T.reducer_init(acc, init)`: opens an epoch unless one is open. -/
def Epoch.init (init : Option (List Nat → WithBot ℝ)) : Epoch → Option Epoch
  | .opened .. => none
  | _ => some (.opened init [])

/-- UNSIGNED. `T.reducer_update(acc[i], c)`: contributes `c` to output `i` of the open epoch. -/
def Epoch.update (i : List Nat) (c : WithBot ℝ) : Epoch → Option Epoch
  | .opened init cs => some (.opened init (cs ++ [(i, c)]))
  | _ => none

/-- Frozen (A5.6, #100). `T.finalize_reducer`: closes the open epoch with its results. -/
noncomputable def Epoch.finalize (kind : ReduceKind) : Epoch → Option Epoch
  | .opened init cs => some (.closed (Epoch.result kind init cs))
  | _ => none

/-- Frozen (A5.6, #100). The logical value of output `i`: available only once the epoch is closed. -/
def Epoch.read (i : List Nat) : Epoch → Option (WithBot ℝ)
  | .closed r => some (r i)
  | _ => none

/-- Frozen (A5.6, #100). The contract of `T.finalize_reducer(acc, dst)` for an epoch `e`: when `e` is
open, each cell of the floating shared or fragment region `dst` receives the result of its index. -/
noncomputable def finalizeContract (kind : ReduceKind) (agent : Agent) (e : Epoch)
    (dst : Expr.Region) : Contract :=
  writeContract agent
    ((e matches .opened ..) ∧ scanSpace dst.base.space ∧ (floatDType? dst.dtype).isSome ∧
      agent.cta?.isSome ∧ ViewName.Visible agent dst.base ∧
      ((Expr.indices dst.extents).map dst.pointAddr).Nodup)
    ∅ (regionCells dst)
    fun _ p => floatCell ((floatDType? dst.dtype).getD .real) <| match e, pointIndex? dst p with
      | .opened init cs, some o => Epoch.result kind init cs o
      | _, _ => ⊥

/-! ## Statements -/

/-- Signed (A5.6, #100). Reading a reducer before finalize fails: in every epoch that is not closed, the logical
value of every output is unavailable. -/
theorem Epoch.read_before_finalize_fails {e : Epoch} (h : ∀ r, e ≠ .closed r) (i : List Nat) :
    e.read i = none := by
  cases e with
  | closed r => exact absurd rfl (h r)
  | _ => rfl

/-- Signed (A5.6, #100). After finalize, the logical value of output `i` is the fold of its starting value and its
contributions. -/
theorem Epoch.read_finalize (kind : ReduceKind) {init : Option (List Nat → WithBot ℝ)}
    {cs : List (List Nat × WithBot ℝ)} {e : Epoch} (h : (Epoch.opened init cs).finalize kind = some e)
    (i : List Nat) : e.read i = some (Epoch.result kind init cs i) := by
  simp only [Epoch.finalize, Option.some.injEq] at h
  subst h; rfl

/-- Signed (A5.6, #100). Finalize outside an open epoch fails. -/
theorem Epoch.finalize_idle (kind : ReduceKind) : Epoch.idle.finalize kind = none := rfl

/-- Signed (A5.6, #100). The finalize contract is sound. -/
theorem finalizeContract_sound (kind : ReduceKind) (agent : Agent) (e : Epoch)
    (dst : Expr.Region) : (finalizeContract kind agent e dst).Sound :=
  writeContract_sound
    (fun h => ⟨Option.isSome_iff_exists.1 h.2.2.2.1, by rintro p ⟨o, -, rfl⟩; exact h.2.2.2.2.1⟩)
    (fun _ _ _ _ _ => rfl)

end VeriTile.TileLang.Ops
