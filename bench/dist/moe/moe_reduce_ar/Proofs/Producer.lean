import bench.dist.moe.moe_reduce_ar.Kernels
import VeriTile.Staging.Dist.TritonDistProgram
import VeriTile.Dist.Event.Access
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Counter-publication check on the terminal producer slice
`nonPersistentPublish` (`moe_reduce_ar.py:395-401`, `#188`), paralleling
`moe_reduce_rs/Proofs/Producer.lean`.

The non-persistent overlapped grouped-GEMM producer (`D5:323-401`) ends with
`thread_idx = tid(axis=0); __syncthreads(); if thread_idx == 0: ...`:
- `typed_counter`: on a 2-tile group (`num_block_m = 1`, `tiles_n_this_group = 2`),
  the non-last CTA increments `counter_ptr[0]` (`0 → 1`) with a release-only GPU
  atomic add and finishes; the last CTA increments `counter_ptr[0]` (`1 → 2`) and
  emits the system-scope release `atomic_add(barrier_ptr + 0, 1)`.
- `after_barrier_reset`: after the last CTA's `atomic_add` on `barrier_ptr[0]`,
  the continuation executes the plain `tl.store(counter_ptr + 0, 0)` reset,
  zeroing `counter_ptr[0]` while preserving the neighboring `counter_ptr[1]`.
- `no_counter_acquire` and `last_source_has_no_counter_edge`: the release-only
  GPU `atomic_add` on `counter_ptr + group_id` cannot be the acquire endpoint of
  a direct signed `SyncEdge` from any earlier event (Finding 2).

The persistent producer slice (`D5:476-482`) is excluded here per A14's
ordinary-IR guard (`check_implicit_region_exceptions.py`). -/

namespace VeriTile.Bench.MoeReduceAR.Producer
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.MoeReduceAR
noncomputable section

/-- Extract the `if thread_idx == 0:` branch of `nonPersistentPublish`
(`D5:397-401`). -/
private def counterCut : Option Body := do
  let b := nonPersistentPublish "counter" "barrier"
  let .branch _ yes [] ← b.nodes[4]? | none
  return { b with nodes := yes }

private def addr (name : RegionName) (off : Nat) : Addr := ⟨.global 0, name, off⟩

/-- Release-only GPU atomic add emitted on `counter_ptr + group_id` (`D5:398`). -/
def counterEvent (off : Nat) : Event :=
  Event.access .update (addr "counter" off) (.atomic .gpu .release)

/-- System-scope release atomic add emitted on `barrier_ptr + group_id` (`D5:400`). -/
def barrierEvent (off : Nat) : Event :=
  Event.access .update (addr "barrier" off) (.atomic .sys .release)

private def args (pid : Nat) : LaunchArgs where
  agent := .thread ⟨0, [pid]⟩ 0 0
  numRanks := 2
  symmetric := fun _ => Bool.false
  signalRegion := fun p =>
    if p.region == "counter" || p.region == "barrier" then some .int32 else none
  waitReading := .eq
  order := fun _ _ => Equiv.refl _
  wholeCta := Bool.false

private def entry (group : Nat) : BlockState :=
  let s := (default : BlockState).setReg "group_id" .int [] (Tile.scalar (group : Int))
  (s.setReg "num_block_m" .int [] (Tile.scalar 1)).setReg "tiles_n_this_group" .int [] (Tile.scalar 2)

inductive Next where
  | refused
  | done
  | emitted (event : Event) (updated : Option MemCell)

private def observation (cut : Option CutResult) (old : MemCell := .of .nat 0) : Next :=
  match cut with
  | none => .refused
  | some accepted => match accepted.next with
    | none => .done
    | some (group, _) =>
      match (group.head.emission (args 0).agent).data with
      | .update f => .emitted group.head.event (some (f old))
      | _ => .emitted group.head.event group.head.store

private def afterCounter (pid : Nat) (old : MemCell)
    (initial : BlockState := entry 0) : Option (Event × MemCell × Option CutResult) := do
  let b ← counterCut
  let launch := args pid
  let cut ← b.start.prepare launch initial
  let (g, k) ← cut.next
  let .update f := (g.head.emission launch.agent).data | none
  return (g.head.event, f old, (k.resume g [some old]).prepare launch cut.evaluated.state)

/-- Execute the `thread_idx == 0` counter branch of `nonPersistentPublish` on a
2-tile group (`num_block_m = 1`, `tiles_n_this_group = 2`) with supplied old
counter word `old`. -/
def inspect (pid : Nat) (old : MemCell) : Option (Event × MemCell × Next) := do
  let (event, updated, next) ← afterCounter pid old
  return (event, updated, observation next)

private def resumeBarrier (pid : Nat) (initial : BlockState) :
    Option (Event × MemCell × Option CutResult) := do
  let (_, _, some cut) ← afterCounter pid (.of .nat 1) initial | none
  let (group, k) ← cut.next
  let launch := args pid
  let .update f := (group.head.emission launch.agent).data | none
  return (group.head.event, f (.of .nat 0),
    (k.resume group [some (.of .nat 0)]).prepare launch cut.evaluated.state)

/-- Execute the post-barrier plain `tl.store(counter_ptr + group_id, 0)` reset
over initialized int32 counter cells and read back both `counter[0]` and
neighbor `counter[1]`. -/
def resetWords (pid : Nat) (old neighbor : Int) : Option (Int × Int) := do
  let initial := ((entry 0).writeMemTyped .int "counter" 0 old).writeMemTyped .int "counter" 1 neighbor
  let (_, _, some cut) ← resumeBarrier pid initial | none
  let none := cut.next | none
  let mem := cut.evaluated.state.mem "counter"
  return (← (mem 0).readAs .int, ← (mem 1).readAs .int)

set_option maxRecDepth 20000 in
/-- Either CTA can play the non-last or last role in the 2-tile group:
- non-last (`old = 0`) emits release-only GPU ADD (`0 → 1`) and finishes;
- last (`old = 1`) emits release-only GPU ADD (`1 → 2`) and then emits the
  system-scope release ADD on `barrier_ptr[0]` (`0 → 1`). -/
theorem typed_counter (swapped : Bool) :
    inspect (if swapped then 1 else 0) (.of .nat 0) =
      some (counterEvent 0, .of .nat 1, .done) ∧
    inspect (if swapped then 0 else 1) (.of .nat 1) =
      some (counterEvent 0, .of .nat 2, .emitted (barrierEvent 0) (some (.of .nat 1))) := by
  cases swapped <;> exact ⟨by rfl', by rfl'⟩

set_option maxRecDepth 20000 in
set_option maxHeartbeats 400000 in
/-- After the last CTA's `atomic_add` on `barrier_ptr[0]`, the continuation
executes the plain `tl.store(counter_ptr + 0, 0)` reset, zeroing `counter[0]`
while preserving the neighboring `counter[1]`. -/
theorem reset_words (swapped : Bool) :
    resetWords (if swapped then 0 else 1) 97 19 = some (0, 19) := by
  cases swapped <;> rfl'

/-- A release-only GPU atomic add cannot be the acquire endpoint of any direct
signed synchronization edge from any earlier event. -/
theorem no_counter_acquire (reach : ShmemReach) (payload : Addr) (prior : Agent × Event)
    (last : Agent) (group : Nat) :
    ¬ SyncEdge reach payload prior (last, counterEvent group) := by
  rintro ⟨c, m, n, _, read, pair⟩
  change some (.word (addr "counter" group), Mode.atomic .gpu .release) = some (c, n) at read
  cases Option.some.inj read
  cases m <;> simp [Mode.Pairs, MemOrder.acquires] at pair

/-- The missing acquire pertains to the actual `atomic_add` emitted by the last
CTA of `nonPersistentPublish` (`D5:398`). Other happens-before paths in a whole
launch remain separate obligations. -/
theorem last_source_has_no_counter_edge (reach : ShmemReach)
    (payload : Addr) (prior : Agent × Event) :
    ∃ e final suffix, inspect 1 (.of .nat 1) = some (e, final, suffix) ∧
      ¬ SyncEdge reach payload prior ((args 1).agent, e) :=
  ⟨_, _, _, (typed_counter Bool.false).2, no_counter_acquire reach payload prior (args 1).agent 0⟩

#axiomsClean typed_counter
#axiomsClean reset_words
#axiomsClean no_counter_acquire
#axiomsClean last_source_has_no_counter_edge

#print_trust_assumptions typed_counter
#print_trust_assumptions reset_words
#print_trust_assumptions no_counter_acquire
#print_trust_assumptions last_source_has_no_counter_edge

end
end VeriTile.Bench.MoeReduceAR.Producer
