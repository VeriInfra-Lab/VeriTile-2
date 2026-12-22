import VeriTile.TileLang
import VeriTile.TileLang.Scale.Mem
import VeriTile.Meta.StatementAudit

namespace VeriTile.Tests.TileScaleMem
open Lean VeriTile.TileLang VeriTile.Dist VeriTile.Dist.Primitive VeriTile.TileLang.Scale.Mem

-- Ask the actual public grammar before using the hand-transcribed S2 mapping.
-- #94 (owner 2026-12-10, item 9.17 (a)) adds `ld` and `st` to `syntacticCall`;
-- #2595 (sub-step 2.1, Q2) adds `atom_add` to `syntacticCall .tileScale`.
run_cmd
  for (body, expected) in [
      ("T.copy(X, Y)", Bool.true),
      ("T.ld(X[0], Y[0], scope=\"sys\", sem=\"acquire\")", Bool.true),
      ("T.st(X[0], Y[0], scope=\"sys\", sem=\"release\")", Bool.true),
      ("T.atom_add(X[0], 1, scope=\"sys\", sem=\"acq_rel\")", Bool.true),
      ("T.unregistered_mem_name(X[0])", Bool.false)] do
    let source := "tilescale { @tilelang.jit def f(X, Y): {with T.Kernel(1, threads=32) as b: {" ++
      body ++ "}; return X} }"
    unless (Parser.runParserCategory (← getEnv) `term source).isOk == expected do
      throwError "TileScale parser coverage changed: {body}"

private def p : Addr := ⟨.global 0, "flag", 3⟩
private def writer := Agent.rank 0
private def reader := Agent.rank 1
private def args (issuer : Agent) : Args := { issuer, cells := [p], src := [], dst := [], word := p }

-- The parsed call reaches `lower` with its own callee, scope and sem strings.
private def firstCall : Program → Option (Name × List Argument)
  | ⟨_, _, _, .direct ⟨_, _, .kernel _ _ (.invoke f as :: _) :: _⟩⟩ => some (f, as)
  | _ => none

private def string? (key : Name) (as : List Argument) : Option String :=
  as.findSome? fun | .keyword k (.string s) => if k == key then some s else none | _ => none

private def lowerParsed (prog : Program) (agent : Agent) : Option Instance := do
  let (f, as) ← firstCall prog
  let op ← match f with
    | `T.ld => some (Operation.ld (as.any fun | .keyword `nc (.boolean b) => b | _ => Bool.false))
    | `T.st => some .st
    | _ => none
  lower .tileScale71e7145 op (← string? `scope as) (← string? `sem as) (args agent)

private def ldCall : Program := tilescale { @tilelang.jit def f(X, Y): {with T.Kernel(1, threads=32) as b: {T.ld(X[0], Y[0], scope="sys", sem="acquire")}; return X} }
private def stCall : Program := tilescale { @tilelang.jit def f(X, Y): {with T.Kernel(1, threads=32) as b: {T.st(X[0], Y[0], scope="sys", sem="release")}; return X} }

example : lowerParsed ldCall reader = some (.lanes [[.access .load p (.atomic .sys .acquire)]]) := rfl
example : lowerParsed stCall writer = some (.lanes [[.access .store p (.atomic .sys .release)]]) := rfl

private def emits (pin : Source) (op : Operation) (scope sem : String) (agent : Agent) (e : Event) : Prop :=
  lower pin op scope sem (args agent) = some (.lanes [[e]])

-- Different CUDA-scope stores/loads over the same actual physical word.
theorem sysEdge :
    ∃ st ld, emits .tileScale71e7145 .st "sys" "release" writer st ∧
      emits .tileScale71e7145 (.ld Bool.false) "sys" "acquire" reader ld ∧
      SyncEdge .ownRank p (writer, st) (reader, ld) := by
  refine ⟨.access .store p (.atomic .sys .release), .access .load p (.atomic .sys .acquire),
    rfl, rfl, .word p, _, _, rfl, rfl, rfl, rfl, ?_, ?_⟩ <;> trivial

theorem gpuNoEdge :
    ∃ st ld, emits .tileScale71e7145 .st "gpu" "release" writer st ∧
      emits .tileScale71e7145 (.ld Bool.false) "gpu" "acquire" reader ld ∧
      ¬ SyncEdge .ownRank p (writer, st) (reader, ld) := by
  refine ⟨.access .store p (.atomic .gpu .release), .access .load p (.atomic .gpu .acquire),
    rfl, rfl, not_syncEdge_of_acquire_gpu (c := .word p) (o := .acquire) rfl (by decide)⟩

example : emits .tileScale71e7145 .atomAdd "sys" "acq_rel" writer (.access .update p (.atomic .sys .acqRel)) := rfl
example : lower .tileScale71e7145 .atomAdd "cta" "relaxed" (args writer) = none := rfl
example : lower .tileScale71e7145 .atomAdd "gpu" "weak" (args writer) = none := rfl
example : lower .tileScale71e7145 .st "gpu" "acquire" (args writer) = none := rfl
example : lower .tileScale71e7145 (.ld Bool.false) "sys" "release" (args reader) = none := rfl
example : lower .tileScale71e7145 (.ld Bool.false) "warp" "acquire" (args reader) = none := rfl

-- The later API checks the noncoherent flag. The older wrapper forwards it;
-- W1 grants only a plain load.
example : emits .tileScale71e7145 (.ld Bool.true) "gpu" "weak" reader (.access .load p .plain) := rfl
example : lower .tileScale71e7145 (.ld Bool.true) "sys" "weak" (args reader) = none := rfl
example : lower .tileScale71e7145 (.ld Bool.true) "gpu" "acquire" (args reader) = none := rfl
example : emits .deepEPIntranode9ba8a605 (.ld Bool.true) "gpu" "acquire" reader (.access .load p .plain) := rfl
-- Ordinary CTA/volatile flags stay plain. Only the site-specific A7/A11
-- readings in the DeepEP intranode port choose an atomic access.
example : emits .tileScale71e7145 (.ld Bool.false) "gpu" "volatile" reader (.access .load p .plain) := rfl
example : emits .deepEPIntranode9ba8a605 (.ld Bool.false) "gpu" "volatile" reader (.access .load p (.atomic .gpu .relaxed)) := rfl
example : emits .tileScale71e7145 .st "cta" "release" writer (.access .store p .plain) := rfl
example : emits .deepEPIntranode9ba8a605 .st "cta" "release" writer (.access .store p (.atomic .cta .release)) := rfl
example : emits .deepEPIntranode9ba8a605 (.ld Bool.false) "cta" "acquire" reader (.access .load p (.atomic .cta .acquire)) := rfl
example : emits .deepEPIntranode9ba8a605 .st "cta" "relaxed" writer (.access .store p .plain) := rfl

#axiomsClean sysEdge
#axiomsClean gpuNoEdge
#axiomsClean lowerMultimem_st_eq
#axiomsClean lowerMultimem_ldReduce_add_eq
#axiomsClean lowerMultimem_red_add_eq
#axiomsClean lowerMultimem_ldReduce_nonAdd_none
#axiomsClean lowerMultimem_red_nonAdd_none
#axiomsClean lowerMultimem_event_plain
#axiomsClean lowerMultimem_no_syncEdge_left
#axiomsClean lowerMultimem_no_syncEdge_right
#axiomsClean lowerMultimemCollective_only_st
#axiomsClean lowerMultimemCollective_broadcast_eq_w1
#axiomsClean lowerMultimemCollective_release_eq_lower
#axiomsClean lowerMultimemCollective_wait_eq_lowerWait
#axiomsClean lowerMultimemCollective_sys_syncEdge
#axiomsClean lowerMultimemCollective_gpu_crossRank_no_syncEdge
end VeriTile.Tests.TileScaleMem
