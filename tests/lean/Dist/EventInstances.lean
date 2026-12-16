import VeriTile.Dist.Event.Instances
import VeriTile.Dist.Judgment
import VeriTile.Meta.StatementAudit

/-! Section-qualified coverage and operational clients for the primitive table. -/
namespace VeriTile.Tests.PrimitiveInstances
open VeriTile.Dist VeriTile.Dist.Primitive

private def patternName : Pattern → String
  | .a => "a" | .b => "b" | .c => "c" | .none => "none"

/-- Read the §5 tables except §5.10 (the base TileLang rows of #1362, whose instance
table is `VeriTile/Dist/Event/TileLangSync.lean`), using headings plus the two leading data columns.
Sections distinguish names shared by several frontends. -/
private def documentRows (text : String) : List (Nat × String × String × Bool) := Id.run do
  let mut sectionId := 0
  let mut result := #[]
  for line in text.splitOn "\n" do
    if line.startsWith "## " then sectionId := 0
    if line.startsWith "### 5." then
      sectionId := ((line.drop 6).takeWhile Char.isDigit).toString.toNat?.getD 0
    if sectionId > 0 && sectionId != 10 && line.startsWith "| `" then
      let cols := (line.splitOn "|").map String.trimAscii
      let name := ((cols[1]!).drop 1).dropEnd 1
      result := result.push (sectionId, name.toString, cols[2]!.toString,
        cols.any (fun col => col == "out of scope".toSlice))
  return result.toList

private def unavailableAtPin (r : Row) : Bool :=
  match r.recipe with
  | .unavailable => Bool.true
  | _ => Bool.false

private def verifyDocument : IO Unit := do
  let expected := documentRows (← IO.FS.readFile "documents/dist/PrimitiveSources.md")
  let actual := rows.map fun r => (r.sectionId, r.sourceName, patternName r.pattern, unavailableAtPin r)
  unless actual == expected do
    let differences := (actual.zip expected).filter (fun (a,b) => a != b)
    throw (IO.userError s!"primitive table differs: Lean {actual.length}, document {expected.length}; first difference {repr differences.head?}")
  let keys := rows.map fun r => (r.sectionId, r.sourceName)
  unless keys.eraseDups.length == keys.length && keys.length == 210 do
    throw (IO.userError "duplicate section/name or unexpected coverage")

#eval verifyDocument

private def p : Addr := ⟨.global 1, "X", 3⟩
private def q : Addr := ⟨.global 0, "Y", 8⟩
private def x : Args := {
  issuer := .cta ⟨0,[0]⟩, uniformCollective := Bool.true, src := [p], dst := [q], cells := [p,q], word := q,
  cuda := .atomic .sys .acqRel, value := 7, deliveredTarget := 5, key := 3, epoch := 2, count := 4 }

/-- Exercise lookup and instantiation for every section-qualified entry.
Operands satisfy the two concrete guards (DL symmetric address and A9
cooperative grid), plus a valid nonempty physical copy. The resulting
unavailable/W4/underspecified values are explicit outcomes. -/
private def checkEveryRow : IO Unit := do
  let args := { x with symmetric := fun _ => Bool.true, cooperative := Bool.true }
  for r in rows do
    let some found := lookup r.sectionId r.sourceName
      | throw <| IO.userError s!"missing lookup for {r.sectionId}.{r.sourceName}"
    let args := match found.participants with
      | .warp => {args with issuer := .group ⟨0,[0]⟩ 0}
      | _ => args
    unless found.pattern == r.pattern && found.sectionId == r.sectionId &&
        found.sourceName == r.sourceName && (found.instantiate args).isSome do
      throw <| IO.userError s!"unresolved instance: {r.sectionId}.{r.sourceName}"
  unless (lookup 5 "not-a-primitive").isNone do throw <| IO.userError "unknown name resolved"

private def plainEvent : Event → Bool
  | .access _ _ .plain | .bump ⟨_, _, _, .plain⟩ | .fence .plain | .wait _ _ _ .plain => Bool.true
  | _ => Bool.false

/-- Read the treatment column, independently of which recipe was assigned to a row. -/
private def checkWeakRows : IO Unit := do
  let text ← IO.FS.readFile "documents/dist/PrimitiveSources.md"
  let mut sectionId := 0
  for line in text.splitOn "\n" do
    if line.startsWith "## " then sectionId := 0
    if line.startsWith "### 5." then
      sectionId := ((line.drop 6).takeWhile Char.isDigit).toString.toNat?.getD 0
    unless sectionId > 0 && sectionId != 10 && line.startsWith "| `" do continue
    let cols := (line.splitOn "|").map (fun t => t.trimAscii.toString)
    let name := ((cols[1]!).drop 1 |>.dropEnd 1).toString
    let some row := lookup sectionId name | throw <| IO.userError s!"missing {name}"
    let args := { x with issuer := if row.participants == .warp then .group ⟨0,[0]⟩ 0 else x.issuer }
    let instance? := row.instantiate args
    if cols.contains "weakest (W1)" || cols.contains "weakest (W2)" then
      let plain := match instance? with
        | some (.events es) => es.all plainEvent
        | some (.lanes lanes) => lanes.all (List.all · plainEvent)
        | some (.unspecified ..) => Bool.true
        | _ => Bool.false
      unless plain do throw <| IO.userError s!"W1/W2 supplied nonplain modes: {name}"
    if cols.contains "weakest (W5)" then
      let some (.transfer plan) := instance? | throw <| IO.userError s!"missing W5 transfer: {name}"
      unless plan.transfer.completion.isNone do throw <| IO.userError s!"W5 has completion: {name}"
    if sectionId == 3 && name.startsWith "sync" then
      let some (.barrier _ _ Bool.false) := instance? | throw <| IO.userError s!"sync covers transfers: {name}"

#eval checkWeakRows
#eval checkEveryRow

-- The two fences have different semantics even when the source names coincide.
example : (Rows.Shmem.fence.instantiate x) = some (.events [.fence (.shmem .release)]) := rfl
example : (Rows.LanguageExtra.fence.instantiate x) = some (.events [.fence .plain]) := rfl

-- A W1 load cannot acquire, even with the strongest caller-supplied mode.
example : Rows.LanguageExtra.ld_acquire.instantiate x =
    some (.lanes [[.access .load p .plain],[.access .load q .plain]]) := rfl
example : Rows.TileScale.wait_ge.instantiate {x with cuda := .atomic .sys .acquire} =
    some (.events [.wait (.word q) .ge 7 (.atomic .sys .acquire)]) := rfl
example : Rows.Host.wait_eq.instantiate x = some (.events [.wait (.word q) .eq 7 .plain]) := rfl

private def callEvents (row : Row) (args : Args) : Option (List Event) := do
  let .transfer plan ← row.instantiate args | none
  return plan.callStep

private def delivery : Bump := ⟨.delivered x.issuer, .add, 1, .shmem .release⟩
private def get : Transfer := ⟨[p], [q], Bool.false, some delivery⟩
private def nbi : Transfer := ⟨[p], [q], Bool.true, some delivery⟩
private def putSignal : Transfer :=
  ⟨[p], [q], Bool.true, some ⟨.word q, .set, 7, .shmem .release⟩⟩

example : callEvents Rows.Shmem.getmem_block x = some [.initiate get, .complete get] := rfl
example : callEvents Rows.Shmem.getmem_nbi_block x = some [.initiate nbi] := rfl
example : callEvents Rows.Shmem.putmem_signal_nbi_block x = some [.initiate putSignal] := rfl
example : callEvents Rows.Shmem.putmem_rma_nbi x =
    some [.initiate ⟨[p], [q], Bool.true, none⟩] := rfl
example : callEvents Rows.Shmem.getmem_block {x with dst := []} = none := rfl

-- W4 requires lowering the real body; lack of a CUDA binding rejects the call.
example : Rows.LanguageExtra.wait_eq.instantiate x =
    some (.sourceBody 4 "wait_eq" ["__syncthreads", "ld_acquire"]) := rfl
example : Rows.Shmem.getmem_wg.instantiate x = some (.unavailable 3 "getmem_wg") := rfl
example : Rows.DL.rank.instantiate x = some (.events []) := rfl
example : Rows.Shmem.quiet.instantiate x = some (.quiet x.issuer (.wait (.delivered x.issuer) .ge 5 (.shmem .acquire))) := rfl

-- Ordinary CAS is one RMW per active lane; its source polling-loop form has
-- one indivisible wait/SET group on one word.
private def cas (order : MemOrder) :=
  Rows.LanguageExtra.atomic_cas.instantiate {x with cuda := .atomic .sys order, casReplacement := some 2}

private def casResult (readOrder writeOrder : MemOrder) : Option Instance :=
  some (.group (.wait (.word q) .eq 7 (.atomic .sys readOrder))
    [.bump ⟨.word q, .set, 2, .atomic .sys writeOrder⟩])

example : cas .relaxed = casResult .relaxed .relaxed := rfl
example : cas .acquire = casResult .acquire .relaxed := rfl
example : cas .release = casResult .relaxed .release := rfl
example : cas .acqRel = casResult .acquire .release := rfl

theorem pollingCASGroup (args : Args) (scope : Scope) (order : MemOrder) (next : Nat) :
    ∃ head tail, Rows.LanguageExtra.atomic_cas.instantiate
      {args with cuda := .atomic scope order, casReplacement := some next} = some (.group head tail) ∧
      CASGroup ⟨args.issuer, head, .noValue⟩ (tail.map fun e => ⟨args.issuer, e, .noValue⟩) := by
  cases order <;> exact ⟨_, _, rfl, Or.inr ⟨_, _, _, _, _, _, _, rfl, rfl, rfl, rfl⟩⟩

#axiomsClean pollingCASGroup

example : Rows.LanguageExtra.atomic_cas.instantiate {x with cuda := .plain} = none := rfl
example : Rows.Tutorial.«tl.atomic_add».instantiate {x with cuda := .plain} = none := rfl

-- A9's grid primitive cannot create a rendezvous on arbitrary noncooperative launches.
example : Rows.Common.«common_ops.barrier_on_this_grid».instantiate x = none := rfl
example : Rows.Common.«common_ops.barrier_on_this_grid».instantiate {x with cooperative := Bool.true} =
    some (.barrier (.bump ⟨.rendezvous (4 * Nat.pair 0 3), .add, 1, .atomic .gpu .release⟩)
      (.wait (.rendezvous (4 * Nat.pair 0 3)) .ge 8 (.atomic .gpu .acquire)) Bool.false) := rfl

-- At the two TileScale block calls, neither return is an acquire.
example : Rows.TileScale.barrier_blocks.instantiate x =
    some (.barrier (.bump ⟨.rendezvous 14, .add, 1, .atomic .sys .release⟩)
      (.wait (.rendezvous 14) .ge 8 .plain) Bool.false) := rfl
example : Rows.TileScale.sync_blocks.instantiate x =
    some (.barrier (.bump ⟨.rendezvous 14, .add, 1, .plain⟩)
      (.wait (.rendezvous 14) .ge 8 .plain) Bool.false) := rfl

-- W6 retains the declared remote atomic operation and withholds its scope.
example : Rows.TileScale.atomic_addx2.instantiate x = some (.unscopedAtomic [p,q]) := rfl

-- An unmodelled external call is distinct both from a pure value and an absent CUDA binding.
example : Rows.DL.extern_call.instantiate x = some (.unspecified 1 "extern_call") := rfl

-- The NVSHMEM collective cannot be issued by a lone thread, nor by
-- divergent members of the correct group.
example : Rows.Shmem.getmem_block.instantiate {x with issuer := .thread ⟨0,[0]⟩ 0 0} = none := rfl
example : Rows.Shmem.getmem_block.instantiate {x with uniformCollective := Bool.false} = none := rfl
example : Rows.Shmem.getmem_warp.instantiate x = none := rfl

-- Every earlier occurrence, including a signal-bound transfer, must complete.
example : ¬ QuietReturns x.issuer [(x.issuer, 1), (x.issuer, 2)] (fun n : Nat => n = 1) :=
  fun h => (by decide : 2 ≠ 1) (h 2 (by simp))

private def cta : Cta := ⟨0, [0]⟩
private def t : Agent := .thread cta 1 0

example : tileNamedBarrier cta 7 1 2 [t] t = some
    (.barrier (.bump ⟨.phase cta 7, .add, 1, .atomic .cta .release⟩)
      (.wait (.phase cta 7) .ge 2 (.atomic .cta .acquire)) Bool.false) := rfl
example : tileNamedBarrier cta 7 2 2 [t,t] t = none := rfl
example : tileWarpBarrier [7,3] t none 2 32 = some
    (.barrier (.bump ⟨.phase cta 9, .add, 1, .atomic .cta .release⟩)
      (.wait (.phase cta 9) .ge 64 (.atomic .cta .acquire)) Bool.false) := rfl
example : tileWarpBarrier [7] t (some 1) 2 32 = none := rfl

#axiomsClean warpPhaseId_ne_named
#axiomsClean warpPhaseId_ne_cta
#axiomsClean warpPhaseId_injective

end VeriTile.Tests.PrimitiveInstances
