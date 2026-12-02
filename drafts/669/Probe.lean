import Lean
open Lean Elab Command Meta

-- (1) does the 4.29 kernel accept a `theorem` whose type is not a proposition?
run_cmd do
  let d := Declaration.thmDecl { name := `Forged.notProp._proof_7, levelParams := [], type := mkConst ``Nat, value := mkNatLit 5 }
  try
    liftCoreM <| addDecl d
    logInfo "ACCEPTED non-Prop theorem"
  catch e => logInfo m!"REJECTED non-Prop theorem: {e.toMessageData}"

-- same through the kernel directly, bypassing elaborator-side checks
run_cmd do
  let env ← getEnv
  let d := Declaration.thmDecl { name := `Forged.notProp2._proof_7, levelParams := [], type := mkConst ``Nat, value := mkNatLit 5 }
  match env.addDeclCore 0 d none with
  | .ok _ => logInfo "KERNEL ACCEPTED non-Prop theorem"
  | .error e => logInfo m!"KERNEL REJECTED non-Prop theorem: {e.toMessageData {}}"

-- (2) a forged `_proof_N` that is a theorem, and a forged one that is a def of data type
run_cmd liftCoreM do
  addDecl <| .thmDecl { name := `Forged.f._proof_7, levelParams := [], type := mkNatLE (mkNatLit 2) (mkNatLit 3), value := mkApp3 (mkConst ``of_decide_eq_true) (mkNatLE (mkNatLit 2) (mkNatLit 3)) (mkApp2 (mkConst ``Nat.decLe) (mkNatLit 2) (mkNatLit 3)) (mkApp2 (mkConst ``Eq.refl [1]) (mkConst ``Bool) (mkConst ``true)) }
  addDecl <| .defnDecl { name := `Forged.f._proof_8, levelParams := [], type := mkConst ``Nat, value := mkNatLit 6, hints := .abbrev, safety := .safe }
run_cmd do
  for n in [`Forged.f._proof_7, `Forged.f._proof_8] do
    let some i := (← getEnv).find? n | throwError "missing"
    let k := match i with | .thmInfo _ => "theorem" | .defnInfo _ => "def" | _ => "other"
    logInfo m!"{n}: kernel kind {k}, range {(← findDeclarationRangesCore? n).isSome}, type is Prop: {← liftTermElabM (isProp i.type)}"

-- (3) two proof constants of the same type are interchangeable in a parent
theorem pA : 2 ≤ 3 := by decide
theorem pB : 2 ≤ 3 := Nat.le_succ 2
def parentA : { n : Nat // n ≤ 3 } := ⟨2, pA⟩
def parentB : { n : Nat // n ≤ 3 } := ⟨2, pB⟩
theorem parents_eq : parentA = parentB := rfl
#print axioms parents_eq
-- different general statements, same instance: the parent still means the same
theorem qA : ∀ n : Nat, 0 < n + 1 := Nat.succ_pos
theorem qB : ∀ _n : Nat, 0 < 1 := fun _ => Nat.one_pos
def parentC : { n : Nat // 0 < 1 } := ⟨7, qA 0⟩
def parentD : { n : Nat // 0 < 1 } := ⟨7, qB 0⟩
theorem parents_eq2 : parentC = parentD := rfl
#print axioms parents_eq2

-- (4) level-parameter order is not in the fingerprint text
universe u v
def lp1.{a, b} (α : Type a) (β : Type b) : Type (max a b) := α × β
def lp2.{b, a} (α : Type a) (β : Type b) : Type (max a b) := α × β
run_cmd do
  for n in [``lp1, ``lp2] do
    let some i := (← getEnv).find? n | throwError "missing"
    logInfo m!"{n}: levelParams {i.levelParams}; type {i.type}; value {i.value!}"
#check (lp1.{0,1} : Type → Type 1 → Type 1)
#check (lp2.{0,1} : Type 1 → Type → Type 1)

-- (5) real generated names: where do `_proof_N` and `match_N` numbers come from?
def g1 (n : Nat) (h : n < 5) : Fin 5 := ⟨n, h⟩
def g2 (xs : List Nat) : Fin 5 := match xs with | [] => ⟨2, by decide⟩ | _ :: _ => ⟨3, by decide⟩
def g3 (xs : List Nat) : Fin 5 := match xs with | [] => ⟨2, by decide⟩ | _ :: _ => ⟨4, by decide⟩
run_cmd do
  for n in [``g2, ``g3] do
    let some i := (← getEnv).find? n | throwError "missing"
    logInfo m!"{n} uses {i.value!.getUsedConstants.toList.filter (fun c => !(`Nat).isPrefixOf c && !(`List).isPrefixOf c)}"
