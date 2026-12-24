import VeriTile.TileLang

open Lean VeriTile.TileLang
namespace TileLangManualAcceptance

private def one : Value := .integer 1
private def binding (v : Value) : Statement := .assign (.variable `x) v
private def launch (ss : List Statement) : Statement := .kernel [.pos one] [`b] ss
private def emptyCall : Value := .call `T.empty [.pos (.list [one]), .pos (.ident `T.int32)]
private def empty (n : Name) : Statement := .assign (.variable n) emptyCall
private def direct (body : List Statement) (name := `outer) : Program :=
  ⟨.tileLang, [], some [], .direct ⟨name, [], [empty `Z, launch body, .ret (.ident `Z)]⟩⟩
private def factory (outer := `outer) (macros : List Procedure := [])
    (body := [launch [binding one]]) : Program :=
  ⟨.tileLang, [], none, .factory ⟨outer, [], []⟩ macros ⟨`inner, [], body⟩ `inner⟩
private def helper : LayoutHelper := ⟨`layout, `A, .ident `A.shape, [`i], .ident `i⟩

-- Each bad object differs from an accepted object in a single field.
example : (direct [binding (.call `T.exp2 [.pos one])]).accepted = true := by with_unfolding_all rfl
-- #1296 (owner decision of 2026-12-10, item 14): `T.erf` with one operand, a scope increase of #1296.
example : (direct [binding (.call `T.erf [.pos one])]).accepted = true := by with_unfolding_all rfl
example : (direct [binding (.call `T.erf [.pos one, .pos one])]).accepted = false := by with_unfolding_all rfl
-- #2782: `T.rsqrt` with one operand (pinned `tilelang/language/tir/ir.py:251`).
example : (direct [binding (.call `T.rsqrt [.pos one])]).accepted = true := by with_unfolding_all rfl
example : (direct [binding (.call `T.rsqrt [.pos one, .pos one])]).accepted = false := by with_unfolding_all rfl
-- #2782 (owner decision (a)): `T.sqrt` with one operand (pinned `tilelang/language/tir/ir.py:257`).
example : (direct [binding (.call `T.sqrt [.pos one])]).accepted = true := by with_unfolding_all rfl
example : (direct [binding (.call `T.sqrt [.pos one, .pos one])]).accepted = false := by with_unfolding_all rfl
example : (direct [binding (.call `T.sqrt [.pos one, .pos one, .pos one])]).accepted = false := by with_unfolding_all rfl
example : ({ factory `outer with layouts := [helper] } : Program).accepted = true := by with_unfolding_all rfl
example : ({ factory `outer with layouts := [{helper with shape := .ident `B.shape}] } : Program).accepted = false := by with_unfolding_all rfl
example : (factory `outer).accepted = true := by with_unfolding_all rfl
example : (factory `inner).accepted = false := by with_unfolding_all rfl
example : ({factory `layout with layouts := [helper]} : Program).accepted = false := by with_unfolding_all rfl
example : (factory `if).accepted = false := by with_unfolding_all rfl
example : (direct [binding one]).accepted = true := by with_unfolding_all rfl
example : (direct [binding one] `if).accepted = false := by with_unfolding_all rfl
example : (factory `outer [] []).accepted = false := by with_unfolding_all rfl
example : ({factory `outer with layouts := [{helper with name := `inner}]} : Program).accepted = false := by with_unfolding_all rfl
example : (direct []).accepted = false := by with_unfolding_all rfl
example : ({direct [binding one] with jit := none} : Program).accepted = false := by with_unfolding_all rfl
-- #1022: `out_idx` only in the factory (lazy) form; see the block on direct-form outputs below.
example : ({factory `outer with jit := some [.outputs [0]]} : Program).accepted = true := by with_unfolding_all rfl
example : ({direct [binding one] with jit := some [.outputs [0]]} : Program).accepted = false := by with_unfolding_all rfl
example : ({direct [binding one] with jit := some [.flag (.literal "tl.disable_warp_specialized") true]} : Program).accepted = true := by
  with_unfolding_all rfl
example : ({direct [binding one] with jit := some [.outputs []]} : Program).accepted = false := by with_unfolding_all rfl
example : (direct [.update (.variable `x) .add one]).accepted = true := by with_unfolding_all rfl
example : (direct [.update (.variable `x) .mod one]).accepted = false := by with_unfolding_all rfl
example : (factory `outer [⟨`work, [], [binding one]⟩]).accepted = true := by with_unfolding_all rfl
example : (factory `outer [⟨`work, [], []⟩]).accepted = false := by with_unfolding_all rfl

/-! ## Returned outputs (#959)

At tile-ai/tilelang@35850c06 `tilelang/language/eager/builder.py` L882–889, a direct
JIT function returns only tensors created by `T.empty`, as many as were created, as a name
or a tuple. Each line below matches a probe of the pinned frontend, noted at its end, except
the duplicate of two outputs: `get_tir` accepts it and `tilelang/jit/abi.py` L28–29 rejects it
on the TVM-FFI path, so admission rejects it deliberately. -/
private def returning (pre : List Statement) (out : Value) (params : List Parameter := [])
    (device : List Statement := [binding one]) : Program :=
  ⟨.tileLang, [], some [], .direct ⟨`outer, params, pre ++ [launch device, .ret out]⟩⟩
private def z : Value := .ident `Z
private def w : Value := .ident `W
private def x : Parameter := .tensor `X (.list [one]) (.ident `T.int32)

example : (returning [empty `Z] z).accepted = true := by decide +kernel  -- accepted
example : (returning [empty `Z, empty `W] (.tuple [w, z])).accepted = true := by decide +kernel  -- accepted
example : (returning [] (.ident `X) [x]).accepted = false := by decide +kernel  -- rejected: not from T.empty
example : (returning [empty `Z] (.tuple [z, .ident `X]) [x]).accepted = false := by decide +kernel  -- rejected
example : (returning [empty `Z] (.ident `X) [x]).accepted = false := by decide +kernel  -- rejected
example : (returning [empty `Z, empty `W] z).accepted = false := by decide +kernel  -- rejected: not all returned
example : (returning [empty `Z] (.tuple [z, z])).accepted = false := by decide +kernel  -- rejected
example : (returning [empty `Z, empty `W] (.tuple [z, z])).accepted = false := by decide +kernel  -- abi.py rejects
example : (returning [empty `Z] (.list [z])).accepted = false := by decide +kernel  -- rejected: a list
example : (returning [empty `Z, .assign (.variable `Z) one] z).accepted = false := by decide +kernel  -- rejected: rebound
example : (returning [] one).accepted = false := by decide +kernel  -- rejected: an integer

/-! ## Direct-form outputs (#1022)

Each line matches a probe of the pinned frontend (tile-ai/tilelang@35850c06, `get_tir`), noted
at its end. `out_idx` on a direct (eager) kernel fails in `tilelang/jit/__init__.py` L418. A
`T.empty` value becomes an output when it is bound (`builder.py` L745–756, `bind_immutable`),
and `T.Arg` fails once a kernel, loop or `if` frame is open. Admission accepts `T.empty` only as
the whole value of a top-level prelude statement `n = T.empty(…)`, and binds an output name
nowhere else. Lines marked "narrowing" are forms the frontend accepts and admission rejects. -/
private def cond : Value := .binary .eq one one
private def kernelAs (binder : Name) (grid := one) : Program :=
  ⟨.tileLang, [], some [], .direct ⟨`outer, [], [empty `Z, .kernel [.pos grid] [binder] [binding one], .ret z]⟩⟩
private def maxEmpty : Value := .call `T.max [.pos emptyCall, .pos one]

-- Positive controls: an element write to the output, another name in a branch or the kernel.
example : (returning [empty `Z] z (device := [.assign (.index `Z [.atIndex one]) one])).accepted = true := by
  decide +kernel  -- accepted
example : (returning [empty `Z, .branch cond [binding one] []] z).accepted = true := by decide +kernel  -- accepted
example : (kernelAs `b).accepted = true := by decide +kernel  -- accepted
-- `T.empty` that is not the whole value of a top-level prelude statement.
example : (returning [empty `Z, .assign (.variable `M) (.call `T.max [.pos emptyCall, .pos one])] z).accepted = false := by
  decide +kernel  -- rejected: OutTensor is not a PrimExpr
example : (returning [.assign (.variable `Z) (.call `T.empty [.pos emptyCall, .pos (.ident `T.int32)])] z).accepted = false := by
  decide +kernel  -- rejected: invalid shape
example : (returning [empty `Z, .assign (.unpack [`P, `Q]) (.tuple [emptyCall, emptyCall])] z).accepted = false := by
  decide +kernel  -- rejected: not all returned
example : (returning [empty `Z, .assign (.variable `P) (.conditional emptyCall cond one)] z).accepted = false := by
  decide +kernel  -- rejected: not all returned
example : (returning [empty `Z] z [.optional `n emptyCall]).accepted = false := by
  decide +kernel  -- rejected: an unhashable default
example : (kernelAs `b maxEmpty).accepted = false := by
  decide +kernel  -- rejected: OutTensor is not a PrimExpr
example : (returning [empty `Z] z (device := [.loop [`i] `range [.pos maxEmpty] [binding one]])).accepted = false := by
  decide +kernel  -- rejected: OutTensor is not a PrimExpr
example : (returning [empty `Z] z [.tensor `X emptyCall (.ident `T.int32)]).accepted = false := by
  decide +kernel  -- rejected: OutTensor is not reversible
example : (returning [empty `Z, .branch cond [empty `W] []] z).accepted = false := by
  decide +kernel  -- rejected: not all returned
example : (returning [empty `Z] z (device := [empty `W, binding one])).accepted = false := by
  decide +kernel  -- rejected: T.Arg inside the kernel frame
example : (returning [empty `Z] z (device := [.loop [`i] `range [.pos one] [empty `W]])).accepted = false := by
  decide +kernel  -- rejected: T.Arg inside the kernel frame
example : (returning [empty `Z, .assign (.variable `P) (.tuple [emptyCall, one])] z).accepted = false := by
  decide +kernel  -- narrowing: the frontend discards the unbound tensor
example : (returning [empty `Z, .branch (.binary .eq one (.integer 2)) [empty `W] []] z).accepted = false := by
  decide +kernel  -- narrowing: the frontend skips a branch that is not taken
-- An output name rebound in a static branch or the kernel.
example : (returning [empty `Z, .branch cond [.assign (.variable `Z) one] []] z).accepted = false := by
  decide +kernel  -- rejected: only T.empty can be returned
example : (returning [empty `Z] z (device := [.assign (.variable `Z) one])).accepted = false := by
  decide +kernel  -- rejected: only T.empty can be returned
example : (returning [empty `Z] z (device := [.annotate `Z (.list [one]) (.ident `T.int32)])).accepted = false := by
  decide +kernel  -- rejected: only T.empty can be returned
example : (returning [empty `Z] z (device := [.update (.variable `Z) .add one])).accepted = false := by
  decide +kernel  -- rejected: use slice assignment
example : (returning [empty `Z] z (device := [.loop [`Z] `range [.pos one] [binding one]])).accepted = false := by
  decide +kernel  -- rejected
example : (kernelAs `Z).accepted = false := by decide +kernel  -- rejected: only T.empty can be returned
example : (returning [empty `Z, .branch (.binary .eq one (.integer 2)) [.assign (.variable `Z) one] []] z).accepted = false := by
  decide +kernel  -- narrowing: the frontend skips a branch that is not taken
example : (returning [empty `Z, .assign (.variable `W) z] w).accepted = false := by
  decide +kernel  -- narrowing: the frontend accepts the alias `W = Z; return W`

/-! #2782 scope: `**` on integer literals in TileScale mode, as in the K28 reference
(`min_head = 2 ** 31 - 1`) and the K27 reference (`T.alloc_var("int32", init=2 ** 25)`), is not
touched by `T.sqrt` or by the `**` gap of DL-99. This program still elaborates in TileScale mode. -/
private def scaleIntPow : Program := tilescale {
  @tilelang.jit def int_pow(X: T.Tensor((1,), "int32")): {
    with T.Kernel(1, threads=1) as bx: {
      last_head = T.alloc_var("int32", init=2 ** 25);
      min_head = T.alloc_var("int32");
      min_head = 2 ** 31 - 1;
      X[0] = min_head - last_head
    }
  }
}

private def scaleIntPowBody : List Statement :=
  match scaleIntPow.definition with
  | .direct p => p.body
  | _ => []

example : scaleIntPow.mode = .tileScale := rfl
-- The integer `**` reaches the AST unchanged.
example : (match scaleIntPowBody with
    | [.kernel _ _ (_ :: _ :: s :: _)] => some s
    | _ => none) = some (.assign (.variable `min_head)
        (.binary .sub (.binary .pow (.integer 2) (.integer 31)) (.integer 1))) := rfl

-- Admission guard (DL-99 scope): in TileScale mode a direct program with both integer `**` forms,
-- `T.alloc_var(T.int32, init=2 ** 25)` and `2 ** 31 - 1`, is admitted. A `**` refusal wired for
-- TileLang must keep this `true`; that PR adds the TileLang-mode twin with `false`.
example : ({ direct [
    .assign (.variable `last_head) (.call `T.alloc_var [.pos (.ident `T.int32),
      .keyword `init (.binary .pow (.integer 2) (.integer 25))]),
    .assign (.variable `min_head) (.binary .sub (.binary .pow (.integer 2) (.integer 31)) (.integer 1))]
    with mode := .tileScale } : Program).accepted = true := by
  decide +kernel

end TileLangManualAcceptance
