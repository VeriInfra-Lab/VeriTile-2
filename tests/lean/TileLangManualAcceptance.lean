import VeriTile.TileLang

open Lean VeriTile.TileLang
namespace TileLangManualAcceptance

private def one : Value := .integer 1
private def binding (v : Value) : Statement := .assign (.variable `x) v
private def launch (ss : List Statement) : Statement := .kernel [.pos one] [`b] ss
private def empty (n : Name) : Statement := .assign (.variable n) (.call `T.empty [.pos (.list [one]), .pos (.ident `T.int32)])
private def direct (body : List Statement) (name := `outer) : Program :=
  ⟨.tileLang, [], some [], .direct ⟨name, [], [empty `Z, launch body, .ret (.ident `Z)]⟩⟩
private def factory (outer := `outer) (macros : List Procedure := [])
    (body := [launch [binding one]]) : Program :=
  ⟨.tileLang, [], none, .factory ⟨outer, [], []⟩ macros ⟨`inner, [], body⟩ `inner⟩
private def helper : LayoutHelper := ⟨`layout, `A, .ident `A.shape, [`i], .ident `i⟩

-- Each bad object differs from an accepted object in a single field.
example : (direct [binding (.call `T.exp2 [.pos one])]).accepted = true := by with_unfolding_all rfl
example : (direct [binding (.call `T.sqrt [.pos one])]).accepted = false := by with_unfolding_all rfl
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
example : ({direct [binding one] with jit := some [.outputs [0]]} : Program).accepted = true := by with_unfolding_all rfl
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
private def returning (pre : List Statement) (out : Value) (params : List Parameter := []) : Program :=
  ⟨.tileLang, [], some [], .direct ⟨`outer, params, pre ++ [launch [binding one], .ret out]⟩⟩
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

end TileLangManualAcceptance
