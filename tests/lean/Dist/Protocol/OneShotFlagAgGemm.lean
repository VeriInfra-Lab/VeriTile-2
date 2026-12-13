import tests.lean.Dist.Protocol.OneShotFlag
import bench.dist.tutorials.T07.Proofs.PublicationSources

/-! S6.3/#62: chunk readiness in AG+GEMM (Tutorial 07) is an instance of the one-shot flag.

`t07Flag` places the pattern at T07 addresses and publishes by a blocking `putmem_signal`.
For every shard handoff (`src ≠ dst`, `n > 0`, any pids and values) it meets every premise of
`OneShotFlag.oneShotFlag_correct`, per cell and without C3 (`t07Flag_outcome`). Its put is
exactly the transfer the K18 front end emits (`k18_emits_publication`, from T07's
`source_packet`), and its reader's wait is exactly the first wait of the repaired K17 front end
(`k17_waits_on_flag`, from `saw`). `t07_chunk_ready` instantiates it in T07's publication-model
launch (`DirectGrid.stage`) and initial state (PE2 to PE0, 128 cells). In that launch an agent
is `lane r pid = .cta ⟨r, [pid]⟩` with `gridRank = 1`; the signed `t07Launch` behind
`t07_implementsAll` carries the role in a second pid component (K18 `[i,0]`, K17 `[pid,2]`,
`gridRank = 2`), so `t07Flag_outcome` is not instantiated at the signed launch's agents.

Scope: the launch holds the writer and the reader alone; the writer stores its staging copy
before the put, where T07 takes the shard from its initial state. Whole-kernel AG+GEMM
correctness is the signed T07 theorem and its equivalence (#1573,
`bench/equiv/ag_gemm_overlap`), which this file does not restate. -/
namespace VeriTile.Tests.OneShotFlag
open VeriTile VeriTile.Dist VeriTile.Dist.Protocol VeriTile.Dist.Protocol.Examples
open VeriTile.Triton (MemCell)

section AgGemm
open VeriTile.Bench.T07.Publication (buffer ready lane cells packet)

/-- T07 chunk readiness as a one-shot flag: a K18 producer CTA (`lane src pw`) fills the
staging copy of its shard and publishes the `n` cells of `A` on rank `dst` with one blocking
`putmem_signal` that sets `ready[dst][src]`; a K17 consumer CTA (`lane dst pr`) waits on that
word and reads the cells (copied into private `receipt` cells). -/
def t07Flag (src dst n pw pr : Nat) (val : Nat → MemCell) : OneShotFlag where
  writer := lane src pw
  readers := [lane dst pr]
  flag := ready dst src
  chunk := (cells dst (src * n) n).map fun p => (p, val p.offset)
  receipt _ p := ⟨.global dst, "receipt", p.offset⟩
  publish := .put (fun p => buffer src p.offset) Bool.false
  release := .shmem .release
  acquire := .shmem .acquire

variable {src dst n pw pr : Nat} {val : Nat → MemCell}

/-- The flag's put is exactly the K18 transfer `packet src dst n`. -/
theorem t07Flag_transfer : (t07Flag src dst n pw pr val).transfer = packet src dst n := by
  simp [OneShotFlag.transfer, t07Flag, OneShotFlag.staged, packet, cells, buffer, Function.comp_def]

theorem t07Flag_publishes : (t07Flag src dst n pw pr val).body (lane src pw) =
    some ((t07Flag src dst n pw pr val).staged.map (fun (p, v) => store p v) ++
      [.emit (.initiate (packet src dst n)) .noValue]) := by
  rw [show lane src pw = (t07Flag src dst n pw pr val).writer from rfl, OneShotFlag.body_writer]
  unfold OneShotFlag.writerCode OneShotFlag.wStores OneShotFlag.lastEvent
  rw [t07Flag_transfer]; rfl

/-- Every premise of `oneShotFlag_correct` holds for every shard handoff with `src ≠ dst`. -/
theorem t07Flag_valid {P : Type} (l : Launch P) (s : DistState) (apart : src ≠ dst) (pos : 0 < n)
    (clear : s.cell (ready dst src) = .of .nat 0) (symmA : l.symm "A" = Bool.true)
    (symmReady : l.symm "ready" = Bool.true) : (t07Flag src dst n pw pr val).Valid l s := by
  constructor
  · simp [t07Flag]
  · simp [t07Flag, lane, apart]
  · simp [t07Flag]
  · simp [t07Flag, cells]; omega
  · simp [OneShotFlag.sequentialWrites, OneShotFlag.staged, OneShotFlag.receipts, t07Flag, cells, buffer,
      ready, List.nodup_append, Function.comp_def]
    refine ⟨?_, ⟨?_, ?_⟩, ?_⟩
    all_goals try exact List.Nodup.map (fun a b h => by simp at h; omega) List.nodup_range
    rintro a - b (⟨c, -, rfl⟩ | rfl | ⟨c, -, rfl⟩) h <;> simp [apart] at h
  · exact clear
  · simp [OneShotFlag.staged, t07Flag, cells, buffer, ready, AccessibleAt, Accessible, symmReady]
    rintro _ (⟨_, _, rfl⟩ | ⟨_, _, rfl⟩) <;> simp [symmA]
  · simp [OneShotFlag.receipts, t07Flag, cells, buffer, ready, AccessibleAt, Accessible, symmReady,
      lane, Agent.rankOf]
    rintro _ (⟨_, _, rfl⟩ | ⟨_, _, rfl⟩) <;> simp [symmA]
  · simp [t07Flag, cells, buffer, Mode.Pairs, MemOrder.releases, MemOrder.acquires, lane, Agent.rankOf]
  · intro _ h; cases h

theorem t07Flag_sound {P : Type} (env : Launch P) (grid : ∀ r, env.gridRank r = 1) :
    SoundLaunch (launch env (t07Flag src dst n pw pr val).body) :=
  launch_sound _ _ (by
    intro a c active hc
    simp only [OneShotFlag.body] at active
    split at active
    · rename_i he; subst a; cases hc; simp [grid]
    · split at active
      · rename_i hm; simp [t07Flag] at hm; subst a; cases hc; simp [grid]
      · cases active) (launch_rosters _ _ fun _ _ h => body_barrierFree h)

/-- Per cell, for every T07 shard handoff `src → dst` (`src ≠ dst`, `n > 0`, any pids and
values) in any environment where `A` and `ready` are symmetric: the launch of the writer
and the reader alone is race and fault free, completes, and ends in the sequential writes. -/
theorem t07Flag_outcome {P : Type} (env : Launch P) (s : DistState) (apart : src ≠ dst) (pos : 0 < n)
    (clear : s.cell (ready dst src) = .of .nat 0) (symmA : env.symm "A" = Bool.true)
    (symmReady : env.symm "ready" = Bool.true) (grid : ∀ r, env.gridRank r = 1) :
    Outcome (launch env (t07Flag src dst n pw pr val).body) s (fun final => final =
      (t07Flag src dst n pw pr val).sequentialWrites.foldl (fun mem pv => env.cells.put mem pv.1 pv.2) s) :=
  OneShotFlag.oneShotFlag_correct _ _ _ (t07Flag_sound env grid)
    (t07Flag_valid _ s apart pos clear symmA symmReady) (launch_realizes _ _)

open VeriTile.Bench.T07.Publication (DirectGrid source_packet)
open VeriTile.Bench.T07.Publication.DirectGrid.ReaderCut (innerStop saw)

/-- The K18 front end (PE2, pid 0, four ranks, 128 elements per rank) emits exactly the
publication of `t07Flag 2 0 128 0 2`. -/
theorem k18_emits_publication (val : Nat → MemCell) :
    VeriTile.Bench.T07.Publication.emitted 4 2 128 2 0 Bool.true =
      some [⟨(t07Flag 2 0 128 0 2 val).writer, .initiate (t07Flag 2 0 128 0 2 val).transfer, .noValue⟩] := by
  rw [t07Flag_transfer]; exact source_packet

/-- The repaired K17 front end (PE0, pid 2) first waits on exactly the reader's flag wait. -/
theorem k17_waits_on_flag (val : Nat → MemCell) : ∃ copies,
    (t07Flag 2 0 128 0 2 val).body (lane 0 2) =
      some (.emit (innerStop .twoNodes).g.head.event .noValue :: copies) := by
  rw [saw]
  exact ⟨_, OneShotFlag.body_reader _ (by simp [t07Flag, lane]) (by simp [t07Flag])⟩

/-- Non-vacuous instance in T07's own publication environment and initial state. -/
theorem t07_chunk_ready (w : CellWrites) (val : Nat → MemCell) :
    Outcome (launch (DirectGrid.stage .twoNodes w) (t07Flag 2 0 128 0 2 val).body) (DirectGrid.base .twoNodes)
      (fun final => final = (t07Flag 2 0 128 0 2 val).sequentialWrites.foldl
        (fun mem pv => w.put mem pv.1 pv.2) (DirectGrid.base .twoNodes)) :=
  t07Flag_outcome _ _ (by decide) (by decide)
    (by simp [DirectGrid.base, VeriTile.Bench.T07.Publication.initialCell, ready]) rfl rfl fun _ => rfl

end AgGemm

#axiomsClean t07Flag_outcome
#axiomsClean k18_emits_publication
#axiomsClean k17_waits_on_flag
#axiomsClean t07_chunk_ready
#print_trust_assumptions t07Flag_outcome
#print_trust_assumptions t07_chunk_ready

end VeriTile.Tests.OneShotFlag
