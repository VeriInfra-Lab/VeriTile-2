-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/moe_reduce_ar.py:398-401,479-482
-- Licence: MIT
-- Changes: reproduce the elected branch bodies of the fixed D5 producers after the acq_rel repairs and verify counter synchronization and reset
import bench.dist.moe.moe_reduce_ar.Kernels
import VeriTile.Staging.Dist.TritonDistProgram
import VeriTile.Dist.HB
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Counter-publication repair proof on the elected-thread bodies of both
overlapped grouped-GEMM producers in `moe_reduce_ar_fixed.py` (`D5:398-401`
non-persistent and `D5:479-482` persistent, `#188`), paralleling D4's
`moe_reduce_rs/Proofs/RepairedProducers.lean` and `Proofs/CounterRepair.lean`.

Replacing `semantic="release"` with `semantic="acq_rel"` on
`atomic_add(counter_ptr + group_id, 1, semantic="acq_rel", scope="gpu")`
in both producer kernels:
- `repaired_typed_counter`: on a 2-tile group (`num_block_m = 1`,
  `tiles_n_this_group = 2`) in either CTA arrival order and for either
  producer (`persistent = false` or `true`), the non-last CTA emits
  `.atomic .gpu .acqRel` on `counter_ptr[0]` (`0 → 1`) and finishes, while
  the last CTA emits `.atomic .gpu .acqRel` on `counter_ptr[0]` (`1 → 2`)
  followed by `.atomic .sys .release` on `barrier_ptr[0]` (`0 → 1`).
- `repaired_reset_words` and `repaired_reset_across_calls`: after the last
  CTA's `atomic_add` on `barrier_ptr[0]`, the continuation executes the plain
  `tl.store(counter_ptr + 0, 0)` reset, zeroing `counter_ptr[0]` while
  preserving neighbor `counter_ptr[1]`, and a second call starting from the
  reset backing word succeeds with swapped CTA roles while stale count `1`
  is refused.
- `repaired_counter_syncEdge`, `paired_updates`, `pair_history_counter`, and
  `pair_history_to_barrier`: unlike the original release-only counter
  (`Producer.no_counter_acquire`), the repaired `.atomic .gpu .acqRel`
  updates form a signed GPU-scope `SyncEdge` (and `HB`) from the first CTA's
  counter update to the last CTA's counter update and (via program order) to
  the last CTA's `barrier_ptr[0]` publication.

Scope note: these bodies compile the elected `if thread_idx == 0:` branch
without `tid(axis=0)` or `__syncthreads()`; whole-CTA scheduling and the
persistent outer loop remain separate obligations. -/

namespace VeriTile.Bench.MoeReduceAR.CounterRepair
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.MoeReduceAR
open scoped VeriTile.Dist.Frontend.TritonDist

set_option linter.unusedVariables false

/-- Repaired elected-thread body of the non-persistent overlapped grouped-GEMM
producer (`moe_reduce_ar_fixed.py:401-404`, pinned `D5:398-401` with
`semantic="acq_rel"`). -/
def nonPersistentElected (counter_ptr barrier_ptr : RegionName) : Body :=
  with_triton_signature producerPublishSig in triton {
    count = atomic_add(counter_ptr + group_id, 1, semantic="acq_rel", scope="gpu")
    if count == num_block_m * tiles_n_this_group - 1:
        atomic_add(barrier_ptr + group_id, 1, semantic="release", scope="sys")
        tl.store(counter_ptr + group_id, 0)  # reset counter
}

/-- Repaired elected-thread body of the persistent overlapped grouped-GEMM
producer (`moe_reduce_ar_fixed.py:482-485`, pinned `D5:479-482` with
`semantic="acq_rel"`). -/
def persistentElected (counter_ptr barrier_ptr : RegionName) : Body :=
  with_triton_signature producerPublishSig in triton {
    count = atomic_add(counter_ptr + group_id, 1, semantic="acq_rel", scope="gpu")
    if count == num_block_m * tiles_n_this_group - 1:
        atomic_add(barrier_ptr + group_id, 1, semantic="release", scope="sys")
        tl.store(counter_ptr + group_id, 0)
}

noncomputable section
set_option maxRecDepth 20000

/-- Select the repaired non-persistent (`persistent = false`) or persistent
(`persistent = true`) elected-thread body on `"counter"` and `"barrier"`. -/
def producer (persistent : Bool) : Body :=
  (if persistent then persistentElected else nonPersistentElected) "counter" "barrier"

/-- Global address on rank 0 for the producer counter or barrier word. -/
def addr (name : RegionName) (off : Nat) : Addr := ⟨.global 0, name, off⟩

/-- Thread 0 of producer CTA `pid` on rank 0. -/
def issuer (pid : Nat) : Agent := .thread ⟨0, [pid]⟩ 0 0

/-- Repaired GPU-scope `acq_rel` atomic add emitted on `counter_ptr + group_id`. -/
def repairedCounterEvent (off : Nat) : Event :=
  Event.access .update (addr "counter" off) (.atomic .gpu .acqRel)

/-- System-scope release atomic add emitted on `barrier_ptr + group_id`. -/
def barrierEvent (off : Nat) : Event :=
  Event.access .update (addr "barrier" off) (.atomic .sys .release)

private def args (pid : Nat) : LaunchArgs where
  agent := issuer pid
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

/-- Result of continuing past the counter RMW in the elected branch. -/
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

private def afterCounter (persistent : Bool) (pid : Nat) (old : MemCell)
    (initial : BlockState := entry 0) : Option (Event × MemCell × Option CutResult) := do
  let b := producer persistent
  let launch := args pid
  let cut ← b.start.prepare launch initial
  let (g, k) ← cut.next
  let .update f := (g.head.emission launch.agent).data | none
  return (g.head.event, f old, (k.resume g [some old]).prepare launch cut.evaluated.state)

/-- Execute the repaired elected-thread branch on a 2-tile group
(`num_block_m = 1`, `tiles_n_this_group = 2`) with supplied old counter word `old`. -/
def inspect (persistent : Bool) (pid : Nat) (old : MemCell) :
    Option (Event × MemCell × Next) := do
  let (event, updated, next) ← afterCounter persistent pid old
  return (event, updated, observation next)

private def resumeBarrier (persistent : Bool) (pid : Nat) (initial : BlockState) :
    Option (Event × MemCell × Option CutResult) := do
  let (_, _, some cut) ← afterCounter persistent pid (.of .nat 1) initial | none
  let (group, k) ← cut.next
  let launch := args pid
  let .update f := (group.head.emission launch.agent).data | none
  return (group.head.event, f (.of .nat 0),
    (k.resume group [some (.of .nat 0)]).prepare launch cut.evaluated.state)

/-- Execute the post-barrier plain `tl.store(counter_ptr + group_id, 0)` reset
over initialized int32 counter cells and read back both `counter[0]` and
neighbor `counter[1]`. -/
def resetWords (persistent : Bool) (pid : Nat) (old neighbor : Int) : Option (Int × Int) := do
  let initial := ((entry 0).writeMemTyped .int "counter" 0 old).writeMemTyped .int "counter" 1 neighbor
  let (_, _, some cut) ← resumeBarrier persistent pid initial | none
  let none := cut.next | none
  let mem := cut.evaluated.state.mem "counter"
  return (← (mem 0).readAs .int, ← (mem 1).readAs .int)

/-- Run both contributors of a 2-tile group at the elected boundary: the first
reads `backing` as int32 and increments `0 → 1`, the second receives `1` and
increments `1 → 2`, emits the sys/release `atomic_add` on `barrier_ptr[0]`
(`0 → 1`), and executes the plain `tl.store(counter_ptr + 0, 0)` reset. -/
def round (persistent swapped : Bool) (backing : MemCell) :
    Option (Nat × Nat × MemCell × MemCell × MemCell) := do
  let b := producer persistent
  let oldFirst ← (Frontend.SignalRegion.Reading.int32.fromStorage "D5 first counter" backing).toOption
  let (_, nextWord, .done) ← inspect persistent (if swapped then 1 else 0) (.of .nat oldFirst) | none
  let oldLast ← nextWord.readAs .nat
  let launch := args (if swapped then 0 else 1)
  let cut ← b.start.prepare launch ((entry 0).writeMemTyped .int "counter" 0 97)
  let (g, k) ← cut.next
  let .update f := (g.head.emission launch.agent).data | none
  let counted := f nextWord
  let lastValue ← counted.readAs .nat
  let physical := cut.evaluated.state.writeMemTyped .int "counter" 0 (lastValue : Int)
  let pubCut ← (k.resume g [some nextWord]).prepare launch physical
  let (pub, rest) ← pubCut.next
  let .update fPub := (pub.head.emission launch.agent).data | none
  let pubUpdated := fPub (.of .nat 0)
  let done ← (rest.resume pub [some (.of .nat 0)]).prepare launch pubCut.evaluated.state
  guard done.next.isNone
  return (oldFirst, oldLast, counted, pubUpdated, done.evaluated.state.mem "counter" 0)

/-- Expected 2-tile round result: first sees `0`, last sees `1`, counter
reaches `2`, barrier reaches `1`, and reset stores `.of .int 0`. -/
def expectedRound : Nat × Nat × MemCell × MemCell × MemCell :=
  (0, 1, .of .nat 2, .of .nat 1, .of .int 0)

/-- Either CTA may play the non-last or last role in either repaired producer:
- non-last (`old = 0`) emits GPU `acq_rel` ADD (`0 → 1`) and finishes;
- last (`old = 1`) emits GPU `acq_rel` ADD (`1 → 2`) followed by sys/release
  ADD on `barrier_ptr[0]` (`0 → 1`). -/
theorem repaired_typed_counter (persistent swapped : Bool) :
    inspect persistent (if swapped then 1 else 0) (.of .nat 0) =
      some (repairedCounterEvent 0, .of .nat 1, .done) ∧
    inspect persistent (if swapped then 0 else 1) (.of .nat 1) =
      some (repairedCounterEvent 0, .of .nat 2, .emitted (barrierEvent 0) (some (.of .nat 1))) := by
  cases persistent <;> cases swapped <;> exact ⟨by rfl', by rfl'⟩

set_option maxHeartbeats 400000 in
/-- After the last CTA's `atomic_add` on `barrier_ptr[0]`, both repaired
producers execute the plain `tl.store(counter_ptr + 0, 0)` reset, zeroing
`counter[0]` while preserving neighbor `counter[1]`. -/
theorem repaired_reset_words (persistent swapped : Bool) :
    resetWords persistent (if swapped then 0 else 1) 97 19 = some (0, 19) := by
  cases persistent <;> cases swapped <;> rfl'

set_option maxHeartbeats 400000 in
/-- In the 2-tile fixture, call 1 starts at the host's signed int32 zero,
resets `counter[0]` to `.of .int 0`, and call 2 succeeds starting from call 1's
reset word with swapped CTA roles; a stale count `1` cannot follow the non-last
path. -/
theorem repaired_reset_across_calls (persistent swapped : Bool) :
    round persistent swapped (.of .int 0) = some expectedRound ∧
    ((round persistent swapped (.of .int 0)).bind fun r =>
      round persistent (!swapped) r.2.2.2.2) = some expectedRound ∧
    round persistent swapped (.of .int 1) = none := by
  cases persistent <;> cases swapped <;> exact ⟨by rfl', by rfl', by rfl'⟩

/-- Unlike the original release-only counter (`Producer.no_counter_acquire`),
the repaired `.atomic .gpu .acqRel` counter updates on rank 0 form a signed
GPU-scope `SyncEdge` for any `reach` and any payload address. -/
theorem repaired_counter_syncEdge (reach : ShmemReach) (payload : Addr)
    (first last group : Nat) :
    SyncEdge reach payload
      (issuer first, repairedCounterEvent group)
      (issuer last, repairedCounterEvent group) := by
  refine ⟨.word (addr "counter" group), .atomic .gpu .acqRel, .atomic .gpu .acqRel,
    rfl, rfl, ?_⟩
  simp [Mode.Pairs, MemOrder.releases, MemOrder.acquires, Scope.covers, issuer, Agent.rankOf]

/-- General happens-before edge for any launch `l`, history `h`, and
`ReadsFrom` chain between two repaired `.atomic .gpu .acqRel` counter updates
on `counter_ptr + group`. -/
theorem paired_updates {P : Type} (l : Launch P) (h : History) (payload : Addr)
    (first last group i j : Nat)
    (atFirst : (h[i]? >>= Occurrence.event?) = some (issuer first, repairedCounterEvent group))
    (atLast : (h[j]? >>= Occurrence.event?) = some (issuer last, repairedCounterEvent group))
    (sequence : ReadsFrom h i j (.word (addr "counter" group))) :
    HB l h payload i j :=
  SyncEdge.hb_of_readsFrom (m := .atomic .gpu .acqRel)
    (repaired_counter_syncEdge l.reach payload first last group)
    atFirst atLast rfl sequence

private def issuedCounter (persistent : Bool) (pid : Nat) : Option Occurrence := do
  let launch := args pid
  let cut ← (producer persistent).start.prepare launch (entry 0)
  let (g, _) ← cut.next
  return .issued launch.agent (g.head.emission launch.agent)

private def issuedBarrier (persistent : Bool) (pid : Nat) : Option Occurrence := do
  let launch := args pid
  let (_, _, some cut) ← afterCounter persistent pid (.of .nat 1) (entry 0) | none
  let (g, _) ← cut.next
  return .issued launch.agent (g.head.emission launch.agent)

/-- Projected 3-occurrence source history for a 2-tile group:
- index `0`: first CTA's `.atomic .gpu .acqRel` counter update;
- index `1`: last CTA's `.atomic .gpu .acqRel` counter update;
- index `2`: last CTA's `.atomic .sys .release` `barrier_ptr[0]` publication. -/
def history (persistent swapped : Bool) : History :=
  let firstPid := if swapped then 1 else 0
  let lastPid := if swapped then 0 else 1
  [issuedCounter persistent firstPid,
   issuedCounter persistent lastPid,
   issuedBarrier persistent lastPid].reduceOption

/-- In either arrival order and for either producer (`nonPersistent` or
`persistent`), the two adjacent repaired source counter emissions have a
signed `HB` edge (via GPU-scope `acq_rel` `SyncEdge`) on any payload address. -/
theorem pair_history_counter {P : Type} (l : Launch P) (payload : Addr)
    (persistent swapped : Bool) :
    HB l (history persistent swapped) payload 0 1 := by
  apply paired_updates l _ _ (if swapped then 1 else 0) (if swapped then 0 else 1) 0
  · cases persistent <;> cases swapped <;> rfl'
  · cases persistent <;> cases swapped <;> rfl'
  · exact ⟨by decide, by intro k _ a b; omega, by simp [Counter.IsBarrier]⟩

/-- Composing the GPU-scope `acq_rel` counter `SyncEdge` (`0 → 1`) with the
last CTA's program order (`1 → 2`) yields a signed `HB` chain from the first
CTA's counter update directly to the last CTA's `barrier_ptr[0]` publication. -/
theorem pair_history_to_barrier {P : Type} (l : Launch P) (payload : Addr)
    (persistent swapped : Bool) :
    HB l (history persistent swapped) payload 0 2 := by
  have h01 : HB l (history persistent swapped) payload 0 1 :=
    pair_history_counter l payload persistent swapped
  have h12 : DirectHB l (history persistent swapped) payload 1 2 := by
    have h1 : (history persistent swapped)[1]? =
        some (.issued (issuer (if swapped then 0 else 1))
          ⟨issuer (if swapped then 0 else 1), repairedCounterEvent 0,
            .update (AtomicOp.add .nat 1).apply⟩) := by
      cases persistent <;> cases swapped <;> rfl'
    have h2 : (history persistent swapped)[2]? =
        some (.issued (issuer (if swapped then 0 else 1))
          ⟨issuer (if swapped then 0 else 1), barrierEvent 0,
            .update (AtomicOp.add .nat 1).apply⟩) := by
      cases persistent <;> cases swapped <;> rfl'
    exact ⟨_, _, h1, h2, by decide, Or.inl ⟨issuer (if swapped then 0 else 1), rfl, rfl⟩⟩
  exact Relation.TransGen.tail h01 h12

#axiomsClean repaired_typed_counter
#axiomsClean repaired_reset_words
#axiomsClean repaired_reset_across_calls
#axiomsClean repaired_counter_syncEdge
#axiomsClean paired_updates
#axiomsClean pair_history_counter
#axiomsClean pair_history_to_barrier

#print_trust_assumptions repaired_typed_counter
#print_trust_assumptions repaired_reset_words
#print_trust_assumptions repaired_reset_across_calls
#print_trust_assumptions repaired_counter_syncEdge
#print_trust_assumptions paired_updates
#print_trust_assumptions pair_history_counter
#print_trust_assumptions pair_history_to_barrier

end
end VeriTile.Bench.MoeReduceAR.CounterRepair
