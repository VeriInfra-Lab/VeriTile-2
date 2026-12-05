import bench.dist.moe.ControlKernels
import VeriTile.Staging.Dist.TritonDistProgram
import VeriTile.Dist.Event.Access
import VeriTile.Meta.StatementAudit

namespace VeriTile.Bench.MoeReduceRS.Producer
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
noncomputable section
private def root (persistent : Bool) : Body :=
  let build := if persistent then MoE.D4.moe_gather_rs_grouped_gemm_persistent_kernel.kernel
                else MoE.D4.moe_gather_rs_grouped_gemm_kernel.kernel
  build "a" "b" "c" "scale" "gather" "expert" "rows" "counter" "ready"
    256 64 2 64 1 16384 256 1 256 1 (fun _ => 0)

/-- Thread zero's counter branch inside each complete D4 producer quotation.
The enclosing local barrier, tile selection and GEMM prefix are before entry. -/
def counterCut (persistent : Bool) : Option Body := do
  let b := root persistent
  let enclosing ← if persistent then do
      let .loop _ _ tile ← b.nodes[1]? | none
      pure tile
    else do
      let .branch _ tile [] ← b.nodes[3]? | none
      pure tile
  let .branch _ yes [] ← enclosing[if persistent then 4 else 5]? | none
  return {b with nodes := yes}

private def addr (name : RegionName) (off : Nat) : Addr := ⟨.global 0,name,off⟩
def counterEvent (off : Nat) := Event.access .update (addr "counter" off) (.atomic .gpu .release)
def flagEvent (persistent : Bool) (off : Nat) := Event.access .store (addr "ready" off)
  (.atomic (if persistent then .sys else .gpu) .release)

private def args (pid : Nat) (typedReady : Bool) : LaunchArgs where
  agent := .thread ⟨0,[pid]⟩ 0 0
  numRanks := 2
  symmetric := fun _ => Bool.false
  signalRegion := fun p => if p.region = "counter" ∨ (typedReady ∧ p.region = "ready") then some .int32 else none
  waitReading := .eq
  order := fun _ _ => Equiv.refl _
  wholeCta := Bool.false

private def entry (group : Nat) : BlockState :=
  let s := (default : BlockState).setReg "group_id" .int [] (Tile.scalar (group : Int))
  (s.setReg "num_block_m" .int [] (Tile.scalar 1)).setReg "tiles_n_this_group" .int [] (Tile.scalar 2)

inductive Next where
  | refused
  | done
  | emitted (event : Event) (payload : Option MemCell)

private def observation (cut : Option CutResult) : Next :=
  match cut with
  | none => .refused
  | some accepted => match accepted.next with
    | none => .done
    | some (group, _) => .emitted group.head.event group.head.store

private def afterCounter (persistent typedReady : Bool) (pid : Nat) (old : MemCell)
    (initial : BlockState := entry 0) : Option (Event × MemCell × Option CutResult) := do
  let b ← counterCut persistent
  let launch := args pid typedReady
  let cut ← b.start.prepare launch initial
  let (g,k) ← cut.next
  let .update f := (g.head.emission launch.agent).data | none
  return (g.head.event, f old, (k.resume g [some old]).prepare launch cut.evaluated.state)

/-- Execute the thread-zero branch of either full producer with one M tile and
two N tiles in group zero. Resume the ADD with the supplied projected int32 old
word. The control flag selects the real int32 ready layout or its plain-memory
diagnostic. The counter is int32 in both cases. -/
def inspect (persistent typedReady : Bool) (pid : Nat) (old : MemCell) :
    Option (Event × MemCell × Next) := do
  let (event, updated, next) ← afterCounter persistent typedReady pid old
  return (event, updated, observation next)

private def resumeReady (persistent : Bool) (pid : Nat) (initial : BlockState) :
    Option (Emission × Option CutResult) := do
  let (_, _, some cut) ← afterCounter persistent Bool.true pid (.of .nat 1) initial | none
  let (group, k) ← cut.next
  let launch := args pid Bool.true
  return (group.head.emission launch.agent, (k.resume group [none]).prepare launch cut.evaluated.state)

/-- Read the real last-CTA store and resume it with the signed store's empty reply. -/
def afterReady (persistent : Bool) (pid : Nat) : Option (Emission × Next) := do
  let (event, cut) ← resumeReady persistent pid (entry 0)
  return (event, observation cut)

/-- Execute the original post-SET reset over initialized physical counter cells
and read both backing words back at their declared signed dtype. -/
def resetWords (persistent : Bool) (pid : Nat) (old neighbor : Int) : Option (Int × Int) := do
  let initial := ((entry 0).writeMemTyped .int "counter" 0 old).writeMemTyped .int "counter" 1 neighbor
  let (_, some cut) ← resumeReady persistent pid initial | none
  let none := cut.next | none
  let mem := cut.evaluated.state.mem "counter"
  return (← (mem 0).readAs .int, ← (mem 1).readAs .int)

set_option maxRecDepth 20000 in
/-- Two distinct CTAs can take either role in the same source group.
The non-last branch ends after the ADD. The last branch emits a release store
of the counted one to the int32 ready word.
These are local continuation checks with supplied old words. -/
theorem typed_counter (persistent swapped : Bool) :
    inspect persistent Bool.true (if swapped then 1 else 0) (.of .nat 0) =
      some (counterEvent 0,.of .nat 1,.done) ∧
    inspect persistent Bool.true (if swapped then 0 else 1) (.of .nat 1) =
      some (counterEvent 0,.of .nat 2,.emitted (flagEvent persistent 0) (some (.of .nat 1))) := by
  cases persistent <;> cases swapped <;> exact ⟨by rfl', by rfl'⟩

set_option maxRecDepth 20000 in
theorem after_ready (persistent swapped : Bool) :
    let pid := if swapped then 0 else 1
    afterReady persistent pid = some
      (⟨(args pid Bool.true).agent, flagEvent persistent 0, .store (.of .nat 1)⟩, .done) := by
  cases persistent <;> cases swapped <;> rfl'

set_option maxRecDepth 20000 in
set_option maxHeartbeats 400000 in
theorem reset_words (persistent swapped : Bool) :
    resetWords persistent (if swapped then 0 else 1) 97 19 = some (0, 19) := by
  cases persistent <;> cases swapped <;> rfl'

set_option maxRecDepth 20000 in
/-- With the counting projection disabled, the backing store carries the signed
integer one. A real-valued payload is refused by the int32 storage check. -/
theorem plain_flag_control (persistent : Bool) :
    inspect persistent Bool.false 1 (.of .nat 1) =
      some (counterEvent 0,.of .nat 2,.emitted (flagEvent persistent 0) (some (.of .int 1))) ∧
    Frontend.SignalRegion.Reading.fromStorage .int32 "typed flag store" (.real 1) =
      .error "typed flag store: expected a signed flag cell" := by
  cases persistent <;> exact ⟨by rfl', by rfl'⟩

/-- A release-only GPU ADD cannot be the acquire endpoint of a direct
signed synchronization edge for any earlier event or any payload address. -/
theorem no_counter_acquire (reach : ShmemReach) (payload : Addr) (prior : Agent × Event)
    (last : Agent) (group : Nat) :
    ¬ SyncEdge reach payload prior (last, counterEvent group) := by
  rintro ⟨c, m, n, _, read, pair⟩
  change some (.word (addr "counter" group), Mode.atomic .gpu .release) = some (c,n) at read
  cases Option.some.inj read
  cases m <;> simp [Mode.Pairs, MemOrder.acquires] at pair

/-- The missing acquire pertains to the actual ADD at the last source CTA
in each producer. This rules out that direct counter edge. Other paths in a
whole launch need their own source and history evidence. -/
theorem last_source_has_no_counter_edge (persistent : Bool) (reach : ShmemReach)
    (payload : Addr) (prior : Agent × Event) :
    ∃ e final suffix, inspect persistent Bool.true 1 (.of .nat 1) = some (e,final,suffix) ∧
      ¬ SyncEdge reach payload prior ((args 1 Bool.true).agent,e) := by
  exact ⟨_,_,_,(typed_counter persistent Bool.false).2, no_counter_acquire reach payload prior (args 1 Bool.true).agent 0⟩

#axiomsClean typed_counter
#axiomsClean after_ready
#axiomsClean reset_words
#axiomsClean plain_flag_control
#axiomsClean no_counter_acquire
#axiomsClean last_source_has_no_counter_edge
end
end VeriTile.Bench.MoeReduceRS.Producer
