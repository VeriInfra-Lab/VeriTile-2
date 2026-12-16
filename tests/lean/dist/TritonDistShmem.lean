import bench.dist.tutorials.T07.Kernels
import VeriTile.Triton.DSL.CallSignature
import VeriTile.Dist.Frontend.TritonDist.Segments
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Exec
import VeriTile.Dist.Event.Instances
import VeriTile.Dist.Frontend.SignalExecution
import VeriTile.Staging.Dist.TritonDistProgram
import tests.lean.dist.Tutorial01

namespace VeriTile.Tests.TritonDistShmem

open Lean
open VeriTile.Dist
open VeriTile.Dist.Frontend.TritonDist
open scoped VeriTile.Dist.Frontend.TritonDist

private def cta : Cta := ⟨0, [3]⟩
private def block : Agent := .cta cta
private def warp : Agent := .group cta 4
private def range (rank : Rank) (region : String) : List Addr :=
  [⟨.global rank, ⟨region⟩, 10⟩, ⟨.global rank, ⟨region⟩, 11⟩]

private def flag (rank : Rank) : Addr := ⟨.global rank, ⟨"flag"⟩, 3⟩

private def ctx : Shmem.Context where
  signalRegion := fun p => if p.region = "flag" then some (.nvshmem Bool.true) else none
  issuer := block
  peCount := 3
  symmetric := fun _ => Bool.true
  evalNat := fun expr =>
    match expr[0][0].getAtomVal with
    | "2" => some 2
    | "7" => some 7
    | "8" => some 8
    | _ => none
  evalByteRange := fun expr bytes => do
    guard (bytes = 8)
    match expr[0].getId with
    | `dst => some (range 0 "dst")
    | `src => some (range 0 "src")
    | _ => none
  evalSignalWord := fun expr => if expr[0].getId == `signal then some (flag 0) else none
  collectiveReady := fun _ => Bool.true
  teamRound := some ⟨11, 2⟩

private def lower (context : Shmem.Context) (source : Shmem.Source) : Option Shmem.Result := do
  let site ← source.sites.head?
  site.call.lower context

private def plan (context : Shmem.Context) (source : Shmem.Source) : Option Shmem.TransferPlan := do
  let .transfer transfer ← lower context source | none
  pure transfer

private def delivered (issuer : Agent) : Option Bump :=
  some ⟨.delivered issuer, .add, 1, .shmem .release⟩

private def getCopy (nbi : Bool) : Transfer :=
  ⟨range 2 "src", range 0 "dst", nbi, delivered block⟩

private def putCopy (nbi : Bool) (completion : Option Bump := delivered block) : Transfer :=
  ⟨range 0 "src", range 2 "dst", nbi, completion⟩

private def signal (op : SignalOp) : Option Bump :=
  some ⟨.word (flag 2), op, 7, .shmem .release⟩

-- Reduced call shapes from the signed table. Blocking get is exercised by
-- all_to_all_vdev_2d_offset_inter_node.py:299 at TD 7908e4ea; nonblocking get
-- by all_to_all_vdev_2d_offset.py:291.
example :
    (plan ctx (triton { libshmem_device.getmem_block(dst, src, 8, 2) })).map
      Shmem.TransferPlan.callStep =
      some [.initiate (getCopy Bool.false), .complete (getCopy Bool.false)] := rfl

example :
    plan ctx (triton { libshmem_device.getmem_nbi_block(dst, src, 8, 2) }) =
      some ⟨block, getCopy Bool.true, Bool.false⟩ := rfl

private def blockingPut : Shmem.Source :=
  triton { libshmem_device.putmem_block(dst, src, 8, 2) }

example :
    (plan ctx blockingPut).map Shmem.TransferPlan.callStep =
      some [.initiate (putCopy Bool.false)] := rfl

/-- A blocking put reads the local payload and later stores the remote
payload with plain access modes. Its release is the private delivery count. -/
theorem putmemBlockPayloadPlain :
    (plan ctx blockingPut).map (fun p =>
      ((Event.initiate p.transfer).accesses, (Event.complete p.transfer).accesses,
        (Event.complete p.transfer).releaseOf?)) =
      some ((range 0 "src").map (fun p => (.load, p, .plain)),
        (range 2 "dst").map (fun p => (.store, p, .plain)),
        some (.delivered block, .shmem .release)) := rfl

#print axioms putmemBlockPayloadPlain

example :
    plan ctx (triton { libshmem_device.putmem_nbi_block(dst, src, 8, 2) }) =
      some ⟨block, putCopy Bool.true, Bool.false⟩ := rfl

example :
    plan ctx (triton {
      libshmem_device.putmem_signal_block(dst, src, 8, signal, 7,
        libshmem_device.NVSHMEM_SIGNAL_SET, 2)
    }) = some ⟨block, putCopy Bool.false (signal .set), Bool.false⟩ := rfl

example :
    plan ctx (triton {
      libshmem_device.putmem_signal_nbi_block(dst, src, 8, signal, 7,
        libshmem_device.NVSHMEM_SIGNAL_SET, 2)
    }) = some ⟨block, putCopy Bool.true (signal .set), Bool.false⟩ := rfl

-- Reduced byte-pointer view from tutorials/03-inter-node-allgather.py:85
-- at Triton-distributed 7908e4ea. The caller resolves the view and byte count.
example : (triton {
    libshmem_device.putmem_signal_block(
      tl.cast(dst, tl.pointer_type(tl.int8)) + offset,
      tl.cast(src, tl.pointer_type(tl.int8)) + offset,
      size, signal, amount, libshmem_device.NVSHMEM_SIGNAL_SET, pe)
  } : Shmem.Source).sites.length = 1 := rfl

private def warpPut : Shmem.Source :=
  triton {
    libshmem_device.putmem_signal_nbi_warp(dst, src, 8, signal, 7,
      libshmem_device.NVSHMEM_SIGNAL_ADD, 2)
  }

example :
    plan { ctx with issuer := warp } warpPut =
      some ⟨warp, putCopy Bool.true (signal .add), Bool.false⟩ := rfl

example : plan ctx warpPut = none := rfl

example : plan { ctx with collectiveReady := fun _ => Bool.false } blockingPut = none := rfl

example : plan { ctx with symmetric := fun _ => Bool.false } blockingPut = none := rfl

example :
    lower ctx (triton {
      libshmem_device.signal_op(signal, 7, libshmem_device.NVSHMEM_SIGNAL_ADD, 2)
    }) = some (.event (.bump ⟨.word (flag 2), .add, 7, .shmem .release⟩)) := rfl

example :
    lower ctx (triton {
      libshmem_device.signal_wait_until(signal, libshmem_device.NVSHMEM_CMP_EQ, 7)
    }) = some (.event (.wait (.word (flag 0)) .eq 7 (.shmem .acquire))) := rfl

/-- The physical signal word resolves on both PEs. Removing only its layout
entry rejects both the remote write and the local observed wait. -/
private def noSignals : Shmem.Context := {ctx with signalRegion := fun _ => none}

theorem undeclaredNvshmemWord :
    lower noSignals (triton {
      libshmem_device.signal_op(signal, 7, libshmem_device.NVSHMEM_SIGNAL_ADD, 2)
    }) = none ∧ lower noSignals (triton {
      libshmem_device.signal_wait_until(signal, libshmem_device.NVSHMEM_CMP_EQ, 7)
    }) = none := ⟨rfl,rfl⟩

#axiomsClean undeclaredNvshmemWord

example :
    lower ctx (triton { libshmem_device.fence() }) =
      some (.event (.fence (.shmem .release))) ∧
    (Event.fence (.shmem .release)).releaseOf? = none := ⟨rfl, rfl⟩

example :
    lower { ctx with deliveredTarget := 2 } (triton { libshmem_device.quiet() }) =
      some (.event (.wait (.delivered block) .ge 2 (.shmem .acquire))) := rfl

theorem quietMatchesSignedRow (args : Primitive.Args) :
    lower { ctx with issuer := args.issuer, deliveredTarget := args.deliveredTarget }
        (triton { libshmem_device.quiet() }) =
      (Primitive.Rows.Shmem.quiet.instantiate args).map fun
        | .quiet _ guard => .event guard
        | _ => .event (.fence .plain) := by
  cases args; rfl

#axiomsClean quietMatchesSignedRow

private def peBarrier : Shmem.Barrier := ⟨block, ⟨11, 2⟩, 3⟩

example :
    lower ctx (triton { libshmem_device.barrier_all_block() }) =
      some (.barrier peBarrier) := rfl

example : peBarrier.events =
    [.bump ⟨.rendezvous 23, .add, 1, .shmem .release⟩,
      .wait (.rendezvous 23) .ge 6 (.shmem .acquire)] := rfl

-- Tickets 1 and 2 represent distinct earlier transfers, including a
-- signalling put, issued by this block and another warp respectively.
example : peBarrier.ReturnsAfterTransfers [(block, 1), (warp, 2)] (· = 1) := by
  intro occurrence member
  simpa [peBarrier, block, warp] using member

example : ¬ peBarrier.ReturnsAfterTransfers [(block, 1), (warp, 2)] (· = 2) := by
  intro after
  have finished : (1 : Nat) = 2 := after 1 (by simp [peBarrier])
  contradiction

/-- error: unsupported NVSHMEM signal operation 'libshmem_device.NVSHMEM_SIGNAL_XOR' -/
#guard_msgs in
#check (triton {
  libshmem_device.signal_op(signal, 7, libshmem_device.NVSHMEM_SIGNAL_XOR, 2)
} : Shmem.Source)

/-- error: unsupported NVSHMEM signal comparison 'libshmem_device.NVSHMEM_CMP_INVALID' -/
#guard_msgs in
#check (triton {
  libshmem_device.signal_wait_until(signal, libshmem_device.NVSHMEM_CMP_INVALID, 7)
} : Shmem.Source)

/-- error: use TritonDist.Body for a block with several distributed call families -/
#guard_msgs in
#check (triton {
  libshmem_device.fence()
  __syncthreads()
} : Shmem.Source)

/-- error: random source helper requires an explicit tl.source_helper binding -/
#guard_msgs in
#check (triton {
  libshmem_device.fence()
  x = dl.allocate_smem(1)
} : Shmem.Source)

/-- error: use TritonDist.Body for a block with several distributed call families -/
#guard_msgs in
#check (triton {
  libshmem_device.fence()
  r = dl.rank()
} : Shmem.Source)

/-- error: tl.load: unknown kwarg `volatile`. Only `mask`, `other`, `dtype`, `boundary_check`, `padding_option`, and `eviction_policy` are recognized. -/
#guard_msgs in
#check (triton {
  libshmem_device.fence()
  tl.region p = tl.int32
  x = tl.load(p + 0, volatile=True)
} : Shmem.Source)

section WaitResult
open VeriTile.Triton

private def binding (p : RegionName) : Body := triton {
  observed = libshmem_device.signal_wait_until(p, libshmem_device.NVSHMEM_CMP_GE, 7)
  seen = observed
}

/-- The same checked first-iteration cursor is used for every runtime source PE. -/
private noncomputable def readyAt (layout : LaunchArgs) (state : BlockState) :=
  (VeriTile.Bench.T07.repairedReady "signal" 7).start.prepare layout state

private def sourceState (pe : Int) :=
  (default : BlockState).setReg "source_pe" .int [] (Tile.scalar pe)

private def wordArgs : LaunchArgs :=
  { agent := block, numRanks := 1, symmetric := fun _ => Bool.true, waitReading := .eq,
    signalRegion := fun p => if p.region = "signal" then some (.nvshmem Bool.true) else none,
    order := fun _ _ => Equiv.refl _, wholeCta := Bool.true,
    byteRange := fun _ p off n => if off.isNone && n == 8 then some [p] else none }

private noncomputable def resumed (value : Option MemCell) : Option Nat := do
  let first ← (binding "signal").start.prepare wordArgs default
  let (group, rest) ← first.next
  let .wait (.word _) .ge 7 (.shmem .acquire) := group.head.event | none
  let after ← (rest.resume group [value]).prepare wordArgs first.evaluated.state
  return (← after.evaluated.state.regs .nat [] "seen").data PUnit.unit

private noncomputable def repairedDecision (layout : LaunchArgs) : Option Bool := do
  let first ← readyAt layout (sourceState 3)
  let (g, pc) ← first.next
  let .wait (.word p) .eq 7 (.shmem .acquire) := g.head.event | none
  guard (p == ⟨.global 0, "signal", 3⟩)
  let stop ← (pc.resume g [some (.of .nat 7)]).prepare layout first.evaluated.state
  return (← stop.evaluated.state.regs .bool [] "tile_ready").data PUnit.unit

/-- The scheduler witness for the GE case supplies the observed payload used
by the cursor, even when it exceeds the threshold. -/
theorem fireReturnsEight {P} (l : VeriTile.Dist.Launch P) (s : Machine) (p : Addr)
    (hs : s.mem.cell p = .of .nat 8) (a : Agent) :
    Fire l s ⟨a, .wait (.word p) .ge 7 (.shmem .acquire), .noValue⟩
      s.mem s.pending (some (.of .nat 8)) := by
  apply Fire.wait _ _ _ _ _ 8
  · simp [Machine.count?, hs]
  · change 7 ≤ 8
    decide

#axiomsClean fireReturnsEight

/-- The frozen scheduler reads only natural-tagged words. A physical int64
allocation enters S4 through its counting view (`int64ReadyFires` below). -/
theorem signedCellCannotFire {P} (l : VeriTile.Dist.Launch P) (s : Machine) (p : Addr)
    (hs : s.mem.cell p = .of .int (-1)) (a : Agent) (m : DistState)
    (pending : List Outstanding) (result : Option MemCell) :
    ¬ Fire l s ⟨a, .wait (.word p) .ge 7 (.shmem .acquire), .noValue⟩ m pending result := by
  intro h
  cases h with
  | wait _ _ _ _ _ old hw _ => simp [Machine.count?, hs, MemCell.readAs, MemCell.of] at hw

#axiomsClean signedCellCannotFire

set_option maxRecDepth 8192 in
theorem repairedGroupAndWidth : repairedDecision wordArgs = some Bool.true ∧
    repairedDecision {wordArgs with byteRange := fun _ _ _ _ => none} = none := by
  exact ⟨by rfl', by rfl'⟩

#axiomsClean repairedGroupAndWidth

set_option maxRecDepth 8192 in
theorem bindingReturnsObservation :
    resumed (some (.of .nat 8)) = some 8 ∧ resumed none = none ∧
      resumed (some (.of .nat (2^64))) = none ∧ resumed (some (.of .int (-1))) = none := by
  exact ⟨by rfl', by rfl', by rfl', by rfl'⟩

#axiomsClean bindingReturnsObservation

/-! #886. The repaired host allocates `ready` as int64 (T07:517). The NVSHMEM
counting view (`nvshmem_signal_uint64`) imports the word's uint64 bit pattern,
the frozen S4 wait fires on the imported word, and the cursor resumes the
source with the word S4 returns. -/
private def readyWord : Addr := ⟨.global 0, "signal", 3⟩
private def readyEvent : Event := .wait (.word readyWord) .eq 7 (.shmem .acquire)
private noncomputable def stored (v : Int) : DistState :=
  (DistState.single default).putCell readyWord (.of .int v)
private noncomputable def counted (v : Int) (n : Nat) : DistState :=
  (stored v).putCell readyWord (.of .nat n)
private noncomputable def install (signedStorage : Bool) (v : Int) : Except String DistState :=
  (Frontend.SignalRegion.Reading.nvshmem signedStorage).install "ready" (stored v) readyWord

private def viewArgs (signedStorage : Bool) : LaunchArgs :=
  { wordArgs with signalRegion := fun p =>
      if p.region = "signal" then some (.nvshmem signedStorage) else none }

/-- The event lowered from the source-checked K17 first iteration at runtime slot three. -/
private noncomputable def repairedEvent (layout : LaunchArgs) : Option Event := do
  let first ← readyAt layout (sourceState 3)
  return (← first.next).1.head.event

/-- `tile_ready` after resuming the checked K17 iteration with the returned word. -/
private noncomputable def tileReady (result : MemCell) : Option Bool := do
  let first ← readyAt wordArgs (sourceState 3)
  let (g, pc) ← first.next
  let stop ← (pc.resume g [some result]).prepare wordArgs first.evaluated.state
  return (← stop.evaluated.state.regs .bool [] "tile_ready").data PUnit.unit

set_option maxRecDepth 8192 in
/-- An int64 ready word holding 7 fires the lowered EQ 7 wait, which returns
the natural-tagged word 7; the resumed site sets `tile_ready`. -/
theorem int64ReadyFires {P} (l : VeriTile.Dist.Launch P) (a : Agent) :
    install Bool.true 7 = .ok (counted 7 7) ∧
    repairedEvent wordArgs = some readyEvent ∧
    Fire l ⟨counted 7 7, [], []⟩ ⟨a, readyEvent, .noValue⟩
      (counted 7 7) [] (some (.of .nat 7)) ∧
    tileReady (.of .nat 7) = some Bool.true := by
  refine ⟨by rfl, by rfl', ?_, by rfl'⟩
  apply Fire.wait _ _ _ _ _ 7
  · simp [Machine.count?, counted]
  · rfl

/-- Moving only the runtime register moves the signed acquire to slot one.
An absent binding cannot prepare the event. Supplying six to the continuation
sets the guard false (the signed EQ 7 itself returns only seven). -/
theorem readyRuntimeRegister :
    ((readyAt wordArgs (sourceState 1)).bind (·.next)).map (·.1.head.event) =
      some (.wait (.word ⟨.global 0,"signal",1⟩) .eq 7 (.shmem .acquire)) ∧
    readyAt wordArgs default = none ∧
    tileReady (.of .nat 6) = some Bool.false ∧
    Frontend.SignalRegion.checkEmission wordArgs.signalRegion (counted 7 7)
      ⟨block,readyEvent,.noValue⟩ = .ok () := by
  exact ⟨by rfl', by rfl', by rfl', by rfl'⟩

#axiomsClean readyRuntimeRegister

#axiomsClean int64ReadyFires

/-- Zero and signed −1 block the EQ 7 wait. −1 is the uint64 word 2^64−1. -/
theorem int64ReadyBlocks {P} (l : VeriTile.Dist.Launch P) (a : Agent) (m : DistState)
    (pending : List Outstanding) (result : Option MemCell) :
    repairedEvent wordArgs = some readyEvent ∧
    install Bool.true 0 = .ok (counted 0 0) ∧
    install Bool.true (-1) = .ok (counted (-1) (2^64-1)) ∧
    ¬ Fire l ⟨counted 0 0, [], []⟩ ⟨a, readyEvent, .noValue⟩ m pending result ∧
    ¬ Fire l ⟨counted (-1) (2^64-1), [], []⟩ ⟨a, readyEvent, .noValue⟩ m pending result := by
  refine ⟨by rfl', by rfl, by rfl, ?_, ?_⟩ <;>
  · intro h
    cases h with
    | wait _ _ _ _ _ old hw hc =>
      simp [Machine.count?, counted, DistState.cell_putCell] at hw
      subst hw
      simp [Cmp.holds] at hc

#axiomsClean int64ReadyBlocks

set_option maxRecDepth 8192 in
/-- A separate GE binding accepts the full uint64 result. At the checked K17
EQ site the signed int64 allocation installs through its NVSHMEM view, an
unsigned allocation declaration is rejected, and the resumed register requires
a counted word. -/
theorem int64ReadyTypeAndView :
    resumed (some (.of .nat (2^64-1))) = some (2^64-1) ∧
    install Bool.false 7 = .error "ready: expected a uint64 cell" ∧
    repairedEvent (viewArgs Bool.true) = some readyEvent ∧
    repairedEvent (viewArgs Bool.false) = none ∧
    tileReady (.of .int 7) = none := by
  exact ⟨by rfl', by rfl, by rfl', by rfl', by rfl'⟩

#axiomsClean int64ReadyTypeAndView
end WaitResult

end VeriTile.Tests.TritonDistShmem

namespace VeriTile.Tests.TritonDistShmem.Operands
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend VeriTile.Dist.Frontend.TritonDist
open scoped VeriTile.Dist.Frontend.TritonDist
private def actor := Agent.cta ⟨0, [0]⟩
private def flag : Addr := ⟨.global 0, "count", 0⟩
private def args (kind : SignalRegion.Reading := .int32) : LaunchArgs where
  agent := actor
  numRanks := 1
  symmetric := fun _ => Bool.true
  waitReading := .ge
  order := fun _ _ => Equiv.refl _
  wholeCta := Bool.true
  signalRegion := fun p => if p.region = flag.region then some kind else none

private def store (p : RegionName) (n : Int) : Body := triton {
  tl.region p = tl.int32
  st(p, $((n : Int)))
}
private def foreignStore (p : RegionName) : Body := triton {
  tl.region p = tl.int32
  st(p, 1.0)
}
private def load (p : RegionName) : Body := triton {
  tl.region p = tl.int32
  old = ld(p)
  st(p, old)
}
private def wait (p : RegionName) (n : Int) : Body := triton {
  tl.region p = tl.int32
  token = dl.wait(p, 1, "gpu", "acquire", waitValue=$((n : Int)))
}
private def spin (p : RegionName) (replacement : Int) : Body := triton {
  tl.region p = tl.int32
  while atomic_cas(p, 0, $((replacement : Int)), "sys", "acq_rel") != 0 { }
}
private def nvWait (p : RegionName) (n : Int) : Body := triton {
  observed = libshmem_device.signal_wait_until(p, libshmem_device.NVSHMEM_CMP_EQ, $((n : Int)))
}
private noncomputable def nvTarget (n : Int) (r : SignalRegion.Reading) : Option Nat := do
  let cfg := { args r with byteRange := fun _ p _ n => if n = 8 then some [p] else none }
  let cut ← (nvWait "count" n).start.prepare cfg default
  let (g,_) ← cut.next
  let .wait _ _ target _ := g.head.event | none
  return target
set_option maxRecDepth 16000 in
theorem unsignedSourceTarget :
    nvTarget (-1) (.nvshmem Bool.true) = some (2^64-1) ∧
    nvTarget (2^64) (.nvshmem Bool.true) = none ∧
    nvTarget 1 .int32 = none := by
  exact ⟨by rfl', by rfl', by rfl'⟩
#axiomsClean unsignedSourceTarget
private noncomputable def issued (body : Body) (r : SignalRegion.Reading := .int32) :
    Option (Event × Option Nat) := do
  let cut ← body.start.prepare (args r) default
  let (g,_) ← cut.next
  return (g.head.event, g.head.store.bind (·.readAs .nat))
set_option maxRecDepth 16000 in
theorem typedStore :
    issued (store "count" 8) = some (.access .store flag (.atomic .gpu .relaxed),some 8) ∧
    issued (store "count" (-1)) = none ∧
    issued (store "count" (2^31)) = none ∧
    issued (foreignStore "count") = none := by
  exact ⟨by rfl', by rfl', by rfl', by rfl'⟩
set_option maxRecDepth 16000 in
theorem checkedWaitAndCas :
    issued (wait "count" 8) = some (.wait (.word flag) .ge 8 (.atomic .gpu .acquire),none) ∧
    issued (wait "count" (-1)) = none ∧ issued (wait "count" (2^31)) = none ∧
    issued (spin "count" 1) = some (.wait (.word flag) .eq 0 (.atomic .sys .acquire),none) ∧
    issued (spin "count" (-1)) = none ∧ issued (spin "count" (2^31)) = none := by
  exact ⟨by rfl', by rfl', by rfl', by rfl', by rfl', by rfl'⟩
private def notify (p : RegionName) (n : Int) : Body := triton {
  tl.region p = tl.int32
  dl.notify(p, 0, signal=$((n : Int)), sig_op="set", comm_scope="gpu")
}
private def poll (p : RegionName) (n : Int) : Body := triton {
  tl.region p = tl.int32
  while ld(p) != $((n : Int)) { pass }
}
private def acquire (p : RegionName) (n : Int) : Body := triton {
  tl.region p = tl.int32
  while ld_acquire(p, "gpu") != $((n : Int)) { pass }
}
private def add (p : RegionName) (n : Int) : Body := triton {
  tl.region p = tl.int32
  atomic_add(p, $((n : Int)), scope="gpu", semantic="release")
}
private def foreignAdd (p : RegionName) : Body := triton {
  tl.region p = tl.int32
  atomic_add(p, 1.0, scope="gpu", semantic="release")
}
private def floatLoad (p : RegionName) : Body := triton {
  old = ld(p)
}
private noncomputable def ready (body : Body) (cfg : LaunchArgs) : Bool :=
  ((body.start.prepare cfg default).bind (·.next)).isSome

set_option maxRecDepth 16000 in
theorem boundedWordSources :
    ready (notify "count" 7) (args .int32) = Bool.true ∧
    ready (notify "count" (2^31)) (args .int32) = Bool.false ∧
    ready (poll "count" 7) (args .int32) = Bool.true ∧
    ready (poll "count" (2^31)) (args .int32) = Bool.false ∧
    ready (acquire "count" 7) (args .int32) = Bool.true ∧
    ready (acquire "count" (2^31)) (args .int32) = Bool.false ∧
    ready (add "count" 7) (args .int32) = Bool.true ∧
    ready (add "count" (-1)) (args .int32) = Bool.false ∧
    ready (add "count" (2^31)) (args .int32) = Bool.false ∧
    ready (foreignAdd "count") (args .int32) = Bool.false ∧
    ready (floatLoad "count") (args .int32) = Bool.false ∧
    ready (floatLoad "payload") (args .int32) = Bool.true := by
  exact ⟨by rfl', by rfl', by rfl', by rfl', by rfl', by rfl', by rfl', by rfl', by rfl', by rfl', by rfl', by rfl'⟩

private def wide (p : RegionName) (n : Int) : Body := triton {
  tl.region p = tl.int64
  alias_ptr = p + $((0 : Nat))
  token = dl.wait(alias_ptr, 1, "gpu", "acquire", waitValue=$((n : Int)))
}
set_option maxRecDepth 16000 in
theorem comparesDeclaredWidths :
    ready (wide "count" (2^31)) (args .int64) = Bool.true ∧
    ready (wide "count" 1) (args .int32) = Bool.false ∧
    ready (wait "count" 1) (args .int64) = Bool.false ∧
    ready (store "count" (2^31)) (args .int64) = Bool.false := by
  exact ⟨by rfl', by rfl', by rfl', by rfl'⟩
#axiomsClean comparesDeclaredWidths

private def undeclared := {args .int32 with signalRegion := fun _ => none}
private def storeThenWait (p : RegionName) : Body := triton {
  tl.region p = tl.int32
  st(p, $(((-1) : Int)))
  token = dl.wait(p, 1, "gpu", "acquire", waitValue=1)
}
private noncomputable def projectsBoth : Bool := Id.run do
  let some cut := (storeThenWait "count").start.prepare undeclared default | return Bool.false
  let some (group, rest) := cut.next | return Bool.false
  return (((rest.resume group []).prepare undeclared cut.evaluated.state).bind (·.next)).isSome

set_option maxRecDepth 16000 in
theorem undeclaredWordRejected :
    ready (wait "count" 1) undeclared = Bool.false ∧
    ready (notify "count" 1) undeclared = Bool.false ∧
    ready (spin "count" 1) undeclared = Bool.false ∧ projectsBoth = Bool.false := by
  exact ⟨by rfl', by rfl', by rfl', by rfl'⟩

#axiomsClean boundedWordSources
#axiomsClean undeclaredWordRejected
private noncomputable def returnedStore (cell : MemCell) : Option Nat := do
  let cfg := args .int32
  let cut ← (load "count").start.prepare cfg default
  let (g,k) ← cut.next
  let next ← (k.resume g [some cell]).prepare cfg cut.evaluated.state
  let (w,_) ← next.next
  let value ← w.head.store
  value.readAs .nat
set_option maxRecDepth 16000 in
theorem signedContinuation :
    returnedStore (.of .nat 8) = some 8 ∧ returnedStore (.of .bool Bool.true) = none ∧
    returnedStore (.of .nat (2^31)) = none := by
  exact ⟨by rfl', by rfl', by rfl'⟩

#axiomsClean typedStore
#axiomsClean checkedWaitAndCas
#axiomsClean signedContinuation
end VeriTile.Tests.TritonDistShmem.Operands

namespace VeriTile.Tests.TritonDistShmem.Counting
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend VeriTile.Dist.Frontend.TritonDist
open scoped VeriTile.Dist.Frontend.TritonDist
abbrev C := VeriTile.Dist.Frontend.TritonDist.Cursor

private def actor := Agent.cta ⟨0, [0]⟩
private def flag : Addr := ⟨.global 0, "counted", 0⟩
private def layout (p : Addr) : Option SignalRegion.Reading :=
  if p = flag then some .int32 else none
private def args : LaunchArgs where
  agent := actor
  numRanks := 1
  symmetric := fun _ => Bool.true
  waitReading := .ge
  order := fun _ _ => Equiv.refl _
  wholeCta := Bool.true
  signalRegion := layout
private def waiting (p : RegionName) : Body := triton {
  tl.region p = tl.int32
  token = dl.wait(p, 1, "gpu", "acquire", waitValue=7)
}
private def start := (waiting "counted").start
private noncomputable def raw := (DistState.single default).putCell flag (.of .int 8)
private noncomputable def first := raw.putCell flag (.of .nat 8)
private noncomputable def model : VeriTile.Dist.Launch C where
  program := fun _ => agentProgram args
  start := fun a => if a = actor then some start else none
  symm := fun _ => Bool.true
  reach := .global
  gridRank := fun _ => 1
  abstractInitial := fun _ => 0
  roster := fun _ => none
  cells := Tutorial01.putCellWrites
private def event : Emission :=
  ⟨actor, .wait (.word flag) .ge 7 (.atomic .gpu .acquire), .noValue⟩
private noncomputable def segment := (model.program actor).segment start
private def code : List Stmt := [
  .assign .ptr [] "__triton_dist_site0_arg0" (.ptrAdd .nil (.ptrBase (⟨"counted"⟩ : Region .real)) (.constNat 0)),
  .assign .nat [] "__triton_dist_site0_arg1" (.constNat 1),
  .assign .nat [] "__triton_dist_site0_arg2" (.constNat 7)]
private noncomputable def after := (segment.run first).getD first
private noncomputable def continuation : List (Option MemCell) → C :=
  match (model.program actor).next start first with
  | .emitGroup _ _ k => k
  | .finish => fun _ => start

private theorem valid {s : DistState} (cell : s.cell flag = .of .nat 8) :
    SignalRegion.CountsValid layout s := by
  intro p r h
  by_cases same : p = flag
  · subst p
    simp [layout] at h
    subst r
    rw [cell]
    exact ⟨8,rfl⟩
  · simp [layout,same] at h

set_option maxRecDepth 16000 in
set_option maxHeartbeats 2000000 in
theorem signedAllocationFires :
    SignalRegion.Reading.int32.install "flag" raw flag = .ok first ∧
    ∃ f, SignalRegion.CheckedRun args.signalRegion model (model.initial first)
      [.agent actor,.agent actor] f ∧
      f.history = [.segment actor ∅ ∅, .issued actor event] ∧
      f.pc actor = some (.ready (continuation [some (.of .nat 8)])) := by
  refine ⟨by rfl', ?_⟩
  let s := model.initial first
  have rawRun : (segment.run first).isSome := by
    let view := first.view actor
    have has : (start.prepare args view).isSome := by rfl'
    obtain ⟨cut, ok⟩ := Option.isSome_iff_exists.mp has
    have exec := start.prepare_code_runs ok (show start.enter view = some view by rfl')
    change ((start.prepare args view).bind (fun r =>
      (stepStmts r.evaluated.code view).map (first.setView actor))).isSome
    rw [ok]; simp only [Option.bind_some,exec,Option.map_some,Option.isSome_some]
  have ran : segment.run first = some after := by
    obtain ⟨m,hm⟩ := Option.isSome_iff_exists.mp rawRun
    simp [after,hm]
  have foot : stmtsFoot code (first.view actor) = (∅,∅) := by
    simp [code, stmtsFoot, stmtFoot, opReads, Foot.seq, stepStmt, evalOp]
  have point : (model.program actor).next start first = .emitGroup event [] continuation := by rfl'
  have sameR : segment.reads first = (Segment.ofStmts actor code).reads first := by rfl'
  have sameW : segment.writes first = (Segment.ofStmts actor code).writes first := by rfl'
  have sameRun : segment.run first = (Segment.ofStmts actor code).run first := by rfl'
  have rd : segment.reads first = ∅ := by
    rw [sameR]; simp [Segment.ofStmts,foot]
  have wr : segment.writes first = ∅ := by
    rw [sameW]; simp [Segment.ofStmts,foot]
  have before : first.cell flag = .of .nat 8 := by simp [first]
  have written : after.cell flag = .of .nat 8 := by
    rw [sameRun] at ran
    apply Eq.trans ((Segment.ofStmts_footprintSound ⟨0,[0]⟩ code).frame first after ran flag _) before
    change flag ∉ (Segment.ofStmts actor code).writes first
    rw [← sameW,wr]
    simp
  let mid : Config C := {s with
    mem := after
    history := [.segment actor ∅ ∅]
    pc := Function.update s.pc actor (some (.waiting event [] continuation))}
  have firstStep : step model s (.agent actor) mid := by
    have t := @step.segment C model s actor start segment after (by rfl') rfl rfl (by
      intro p hp
      change p ∈ segment.reads first ∪ segment.writes first at hp
      simp [rd,wr] at hp) ran
    simpa only [s, Launch.initial, rd, wr, point, Next.cursor, List.nil_append] using t
  have midPC : mid.pc actor = some (.waiting event [] continuation) := by simp [mid]
  have checkedFirst : SignalRegion.CheckedStep layout model s (.agent actor) mid := by
    refine ⟨firstStep, valid before, valid written, ?_⟩
    change ∀ p, p ∈ segment.writes first → layout p = none
    simp [wr]
  let m : Machine := {mid.toMachine with history := mid.history ++ [.issued actor event]}
  let vals : List (Option MemCell) := [some (.of .nat 8)]
  let f : Config C := {m with pc := Function.update mid.pc actor (some (.ready (continuation vals)))}
  have fire : Fire model mid.toMachine event mid.mem mid.pending (some (.of .nat 8)) := by
    apply Fire.wait _ _ _ _ _ 8
    · change (after.cell flag).readAs .nat = some 8
      rw [written]; rfl
    · exact (by decide : 7 ≤ 8)
  have group : FireGroup model actor mid.toMachine [event] m vals := by
    apply FireGroup.cons (mem := mid.mem) (pending := mid.pending)
    · intro k p mode h
      change (k,p,mode) ∈ [(.load,flag,.atomic .gpu .acquire)] at h
      simp only [List.mem_singleton,Prod.mk.injEq] at h
      obtain ⟨_,rfl,_⟩ := h
      exact (by decide : AccessibleAt model.symm actor flag)
    · intro _ _ _ _ inflight
      obtain ⟨tr,nonempty,_⟩ := inflight
      change 0 < tr.pending [] at nonempty
      simp [Transfer.pending] at nonempty
    · rintro (⟨_,h,_⟩ | ⟨_,_,h,_⟩) <;> exact List.not_mem_nil h
    · exact fire
    · exact .nil _
  have checked : SignalRegion.checkEmission layout mid.mem event = .ok () := by
    simp only [SignalRegion.checkEmission,event,layout,mid]
    rw [written]; rfl
  have ordinary : step model mid (.agent actor) f :=
    .fire midPC (by intro x h; simp at h; subst x; decide) group
  have checkedSecond : SignalRegion.CheckedStep layout model mid (.agent actor) f := by
    refine ⟨ordinary,valid written,valid written,?_⟩
    dsimp only
    rw [midPC]
    exact ⟨vals,.cons checked fire (.nil _),by simp [f]⟩
  exact ⟨f,.cons checkedFirst (.cons checkedSecond (.nil _ (valid written))),rfl,by simp [f, vals]⟩

/-- The same backing value has distinct approved readings. The NVSHMEM bit
pattern can satisfy an S4 wait, whereas the typed signed count rejects it. -/
theorem signedBitsWait (s : DistState) (p : Addr) (a : Agent) :
    let raw := s.putCell p (.of .int (-1))
    let projected := raw.putCell p (.of .nat (2^64-1))
    (SignalRegion.Reading.nvshmem Bool.true).install "flag" raw p = .ok projected ∧
    SignalRegion.Reading.int64.install "flag" raw p =
      .error "flag: signed flag outside counting range" ∧
    Fire model ⟨projected,[],[]⟩ ⟨a,.wait (.word p) .ge 7 (.shmem .acquire),.noValue⟩
      projected [] (some (.of .nat (2^64-1))) := by
  dsimp only
  constructor
  · simp only [SignalRegion.Reading.install,DistState.cell_putCell]
    rfl
  constructor
  · simp only [SignalRegion.Reading.install,DistState.cell_putCell]
    rfl
  · apply Fire.wait _ _ _ _ _ (2^64-1)
    · simp [Machine.count?]
    · exact (by decide : 7 ≤ 2^64-1)

#axiomsClean signedBitsWait
#axiomsClean signedAllocationFires
end VeriTile.Tests.TritonDistShmem.Counting


namespace VeriTile.Tests.TritonDistShmem.QuietExample

open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open scoped VeriTile.Dist.Frontend.TritonDist

private def actor : Agent := .cta ⟨0, [0]⟩
private def srcCell : Addr := ⟨.global 0, "src", 0⟩
private def dstCellRemote : Addr := ⟨.global 1, "dst", 0⟩

private def putThenQuiet (dst src : RegionName) : Body := triton {
  libshmem_device.putmem_nbi_block(dst, src, 8, 1)
  libshmem_device.quiet()
}

private def quietArgs : LaunchArgs :=
  { agent := actor, numRanks := 2, symmetric := fun _ => Bool.true,
    collectiveReady := fun _ => Bool.true, waitReading := .eq,
    order := fun _ _ => Equiv.refl _, wholeCta := Bool.true,
    byteRange := fun _ p off n =>
      if off.isNone && n == 8 then some [p] else none }

private def expectedPut : Transfer :=
  ⟨[srcCell], [dstCellRemote], Bool.true, some ⟨.delivered actor, .add, 1, .shmem .release⟩⟩

private def expectedQuiet : VeriTile.Dist.Event :=
  .wait (.delivered actor) .ge 1 (.shmem .acquire)

private def putEmission : Emission := ⟨actor, .initiate expectedPut, .noValue⟩
private def quietEmission : Emission := ⟨actor, expectedQuiet, .noValue⟩

private noncomputable def loweredEvents : Option (List SiteEvent) := do
  let step1 ← (putThenQuiet "dst" "src").start.prepare quietArgs default
  let (g1, pc1) ← step1.next
  guard (g1.tail.isEmpty && g1.readLane.isNone)
  let step2 ← (pc1.resume g1 [none]).prepare quietArgs step1.evaluated.state
  let (g2, pc2) ← step2.next
  guard (g2.tail.isEmpty && g2.readLane.isNone)
  let step3 ← (pc2.resume g2 [none]).prepare quietArgs step2.evaluated.state
  guard step3.next.isNone
  return [g1.head, g2.head]

/-- The small kernel with an NBI put followed by `libshmem_device.quiet()`
elaborates and lowers through `Segments` to the put initiation, the
delivered-counter wait with threshold 1, and return. -/
theorem putThenQuiet_lowers :
    loweredEvents = some [.mk (.initiate expectedPut) none, .mk expectedQuiet none] := by
  rfl'

#axiomsClean putThenQuiet_lowers

-- Negative examples: unselected quiet variants stay refused with the existing diagnostics.
/-- error: unexpected syntax
  triton {libshmem_device.quiet_pe()} -/
#guard_msgs in
#check (triton { libshmem_device.quiet_pe() } : Body)

/-- error: unexpected syntax
  triton {libshmem_device.quiet_pe(1)} -/
#guard_msgs in
#check (triton { libshmem_device.quiet_pe(1) } : Body)

/-- error: unexpected syntax
  triton {libshmem_device.quiet_block()} -/
#guard_msgs in
#check (triton { libshmem_device.quiet_block() } : Body)

/-- error: unexpected syntax
  triton {x = libshmem_device.quiet()} -/
#guard_msgs in
#check (triton { x = libshmem_device.quiet() } : Body)

private inductive Phase where
  | put | quiet | done
  deriving DecidableEq

private def emptySegment (a : Agent) : Segment where
  agent := a
  reads := fun _ => ∅
  writes := fun _ => ∅
  run := fun s => some s

private def model : Launch Phase where
  program := fun a => {
    segment := fun _ => emptySegment a
    next := fun pc _ => match pc with
      | .put => .emitGroup putEmission [] (fun _ => Phase.quiet)
      | .quiet => .emitGroup quietEmission [] (fun _ => Phase.done)
      | .done => .finish
  }
  start := fun a => if a = actor then some Phase.put else none
  symm := fun _ => Bool.true
  reach := .ownRank
  gridRank := fun _ => 1
  abstractInitial := fun _ => 0
  roster := fun _ => none
  cells := Tutorial01.putCellWrites

private noncomputable def initState : DistState :=
  (DistState.single default).putCell srcCell (.of .nat 42)

private def HasDelivered (h : History) (s : Nat) : Prop :=
  ∃ d, s < d ∧
    h[s]? = some (Occurrence.issued actor putEmission) ∧
    h[d]? = some (Occurrence.delivered actor expectedPut s)

private def HasReturned (h : History) : Prop :=
  ∃ s d q, s < d ∧ d < q ∧
    h[s]? = some (Occurrence.issued actor putEmission) ∧
    h[d]? = some (Occurrence.delivered actor expectedPut s) ∧
    h[q]? = some (Occurrence.issued actor quietEmission)

private def QuietState (c : Config Phase) : Prop :=
  (∃ s, s < c.history.length ∧ c.history[s]? = some (Occurrence.issued actor putEmission) ∧
    c.pending = [⟨actor, expectedPut, s, none⟩] ∧
    Counter.value model.initialCount c.trace (.delivered actor) = 0) ∨
  (∃ s, c.pending = [] ∧ HasDelivered c.history s ∧
    Counter.value model.initialCount c.trace (.delivered actor) = 1)

private def Inv (c : Config Phase) : Prop :=
  (∀ a, a ≠ actor → c.pc a = none) ∧
  match c.pc actor with
  | some (.ready Phase.put) =>
    c.pending = [] ∧ Counter.value model.initialCount c.trace (.delivered actor) = 0
  | some (.ready Phase.quiet) =>
    QuietState c
  | some (.ready Phase.done) | none =>
    c.pending = [] ∧ HasReturned c.history
  | some (.waiting hd tl k) =>
    (hd = putEmission ∧ tl = [] ∧ k = (fun _ => Phase.quiet) ∧
      c.pending = [] ∧ Counter.value model.initialCount c.trace (.delivered actor) = 0) ∨
    (hd = quietEmission ∧ tl = [] ∧ k = (fun _ => Phase.done) ∧ QuietState c)

private theorem count_append_nonbump (init : Counter → Nat) (tr : VeriTile.Dist.Trace)
    (a : Agent) (e : VeriTile.Dist.Event) (hnb : e.bump? = none) (c : Counter) :
    Counter.value init (tr ++ [(a, e)]) c = Counter.value init tr c := by
  simp [Counter.value, List.foldl_append, hnb]

private theorem count_append_delivered (init : Counter → Nat) (tr : VeriTile.Dist.Trace) :
    Counter.value init (tr ++ [(actor, VeriTile.Dist.Event.complete expectedPut)]) (.delivered actor) =
      Counter.value init tr (.delivered actor) + 1 := by
  simp [Counter.value, List.foldl_append, VeriTile.Dist.Event.bump?, expectedPut, SignalOp.apply]

private theorem hasDelivered_append (h : History) (o : Occurrence) (s : Nat)
    (hd : HasDelivered h s) : HasDelivered (h ++ [o]) s := by
  obtain ⟨d, hsd, hs, hdd⟩ := hd
  have hdl : d < h.length := by
    by_contra hge
    have := List.getElem?_eq_none (Nat.le_of_not_lt hge)
    rw [this] at hdd; cases hdd
  have hsl : s < h.length := Nat.lt_trans hsd hdl
  exact ⟨d, hsd, by rw [List.getElem?_append_left hsl]; exact hs,
    by rw [List.getElem?_append_left hdl]; exact hdd⟩

private theorem hasReturned_append (h : History) (o : Occurrence)
    (hr : HasReturned h) : HasReturned (h ++ [o]) := by
  obtain ⟨s, d, q, hsd, hdq, hs, hdd, hq⟩ := hr
  have hql : q < h.length := by
    by_contra hge
    have := List.getElem?_eq_none (Nat.le_of_not_lt hge)
    rw [this] at hq; cases hq
  have hdl : d < h.length := Nat.lt_trans hdq hql
  have hsl : s < h.length := Nat.lt_trans hsd hdl
  exact ⟨s, d, q, hsd, hdq,
    by rw [List.getElem?_append_left hsl]; exact hs,
    by rw [List.getElem?_append_left hdl]; exact hdd,
    by rw [List.getElem?_append_left hql]; exact hq⟩

private theorem quietState_segment (s : Config Phase) (mem : DistState) (r w : Set Addr)
    (pc' : Agent → Option (Cursor Phase)) (hq : QuietState s) :
    QuietState ⟨⟨mem, s.history ++ [Occurrence.segment actor r w], s.pending⟩, pc'⟩ := by
  have htr : Machine.trace { mem := mem, history := s.history ++ [Occurrence.segment actor r w], pending := s.pending } = s.trace := by
    simp [Machine.trace, List.filterMap_append, Occurrence.event?]
  rcases hq with ⟨s0, hs0l, hs0, hpend, hcnt⟩ | ⟨s0, hpend, hd, hcnt⟩
  · left
    exact ⟨s0, by simp [Nat.lt_succ_of_lt hs0l], by rw [List.getElem?_append_left hs0l]; exact hs0,
      hpend, by rw [htr]; exact hcnt⟩
  · right
    exact ⟨s0, hpend, hasDelivered_append _ _ _ hd, by rw [htr]; exact hcnt⟩

private theorem quietState_deliver (s : Config Phase) (mem : DistState)
    (pre post : List Outstanding) (o : Outstanding)
    (hout : s.pending = pre ++ o :: post) (hq : QuietState s) :
    QuietState ⟨⟨mem, s.history ++ [Occurrence.delivered o.owner o.transfer o.start], pre ++ post⟩, s.pc⟩ := by
  rcases hq with ⟨s0, hs0l, hs0, hpend, hzero⟩ | ⟨_, hpend, _, _⟩
  · rw [hpend] at hout
    cases pre with
    | nil =>
      cases post with
      | nil =>
        simp only [List.nil_append, List.cons.injEq, and_true] at hout
        subst hout
        right
        refine ⟨s0, rfl, ⟨s.history.length, hs0l,
          by rw [List.getElem?_append_left hs0l]; exact hs0, by simp⟩, ?_⟩
        have htr : Machine.trace { mem := mem, history := s.history ++ [Occurrence.delivered actor expectedPut s0], pending := [] } =
            s.trace ++ [(actor, VeriTile.Dist.Event.complete expectedPut)] := by
          simp [Machine.trace, List.filterMap_append, Occurrence.event?]
        dsimp only [List.nil_append]
        change Counter.value model.initialCount (Machine.trace _) (.delivered actor) = 1
        rw [htr, count_append_delivered, hzero]
      | cons _ _ => simp at hout
    | cons _ _ => simp at hout
  · rw [hpend] at hout; cases pre <;> simp at hout

private theorem inv_initial : Inv (model.initial initState) := by
  refine ⟨fun a ha => by simp [Launch.initial, model, ha], ?_⟩
  simp [Launch.initial, model, Machine.trace, Counter.value, Launch.initialCount]

private theorem inv_step {s t : Config Phase} {c : Choice} (hs : Inv s) (hstep : step model s c t) :
    Inv t := by
  obtain ⟨hother, hmain⟩ := hs
  cases hstep with
  | @segment a pc seg mem atPC code owner access success =>
    have ha : a = actor := by
      by_contra hne
      rw [hother a hne] at atPC; cases atPC
    subst ha
    have hother' : ∀ b, b ≠ actor →
        Function.update s.pc actor (((model.program actor).next pc s.mem).cursor) b = none := by
      intro b hb; simp [Function.update_of_ne hb, hother b hb]
    have htr : Machine.trace { mem := mem, history := s.history ++ [Occurrence.segment actor (seg.reads s.mem) (seg.writes s.mem)], pending := s.pending } = s.trace := by
      simp [Machine.trace, List.filterMap_append, Occurrence.event?]
    rw [atPC] at hmain
    cases pc with
    | put =>
      refine ⟨hother', ?_⟩
      simp only [Function.update_self, model, Next.cursor]
      exact Or.inl ⟨trivial, trivial, trivial, hmain.1, by rw [htr]; exact hmain.2⟩
    | quiet =>
      refine ⟨hother', ?_⟩
      simp only [Function.update_self, model, Next.cursor]
      exact Or.inr ⟨trivial, trivial, trivial, quietState_segment s mem _ _ _ hmain⟩
    | done =>
      refine ⟨hother', ?_⟩
      simp only [Function.update_self, model, Next.cursor]
      exact ⟨hmain.1, hasReturned_append _ _ hmain.2⟩
  | @fire a h tail k final values atPC owned events =>
    have ha : a = actor := by
      by_contra hne
      rw [hother a hne] at atPC; cases atPC
    subst ha
    have hother' : ∀ b, b ≠ actor → Function.update s.pc actor (some (.ready (k values))) b = none := by
      intro b hb; simp [Function.update_of_ne hb, hother b hb]
    rw [atPC] at hmain
    rcases hmain with ⟨rfl, rfl, rfl, hpend, hcnt⟩ | ⟨rfl, rfl, rfl, hqstate⟩
    · cases events with
      | cons _ _ _ hfire hrest =>
        cases hrest
        cases hfire with
        | initiate =>
          refine ⟨hother', ?_⟩
          simp only [Function.update_self]
          left
          refine ⟨s.history.length, by simp, by simp, by simp [hpend, expectedPut], ?_⟩
          have htr : Machine.trace ⟨s.mem, s.history ++ [Occurrence.issued actor putEmission],
              ⟨actor, expectedPut, s.history.length, if expectedPut.nbi then none else some (expectedPut.src.map s.mem.cell)⟩ :: s.pending⟩ =
              s.trace ++ [(putEmission.actor, putEmission.event)] := by
            simp [Machine.trace, List.filterMap_append, Occurrence.event?]
          change Counter.value model.initialCount (Machine.trace _) (.delivered actor) = 0
          rw [htr, count_append_nonbump _ _ _ _ rfl]
          exact hcnt
    · cases events with
      | cons _ _ _ hfire hrest =>
        cases hrest
        cases hfire with
        | wait _ _ _ _ _ old hread henab =>
          simp only [Machine.count?, Option.some.injEq] at hread
          subst hread
          rcases hqstate with ⟨_, _, _, _, hcnt⟩ | ⟨s0, hpend, hd, _⟩
          · rw [hcnt] at henab
            exact absurd henab (by simp [Cmp.holds])
          · refine ⟨hother', ?_⟩
            simp only [Function.update_self]
            refine ⟨hpend, ?_⟩
            obtain ⟨d, hsd, hs0, hdd⟩ := hd
            have hdl : d < s.history.length := by
              by_contra hge
              have := List.getElem?_eq_none (Nat.le_of_not_lt hge)
              rw [this] at hdd; cases hdd
            have hsl : s0 < s.history.length := Nat.lt_trans hsd hdl
            exact ⟨s0, d, s.history.length, hsd, hdl,
              by rw [List.getElem?_append_left hsl]; exact hs0,
              by rw [List.getElem?_append_left hdl]; exact hdd,
              by simp⟩
  | @deliver pre post o b old hout hbound hcnt hord hdisj hacc hfree =>
    refine ⟨hother, ?_⟩
    cases hpa : s.pc actor with
    | none =>
      rw [hpa] at hmain
      rw [hmain.1] at hout; cases pre <;> simp at hout
    | some cur =>
      cases cur with
      | ready ph =>
        cases ph with
        | put =>
          rw [hpa] at hmain
          rw [hmain.1] at hout; cases pre <;> simp at hout
        | quiet =>
          rw [hpa] at hmain
          exact quietState_deliver s _ pre post o hout hmain
        | done =>
          rw [hpa] at hmain
          rw [hmain.1] at hout; cases pre <;> simp at hout
      | waiting hd tl k =>
        rw [hpa] at hmain
        rcases hmain with ⟨_, _, _, hpend, _⟩ | ⟨rfl, rfl, rfl, hqstate⟩
        · rw [hpend] at hout; cases pre <;> simp at hout
        · exact Or.inr ⟨rfl, rfl, rfl, quietState_deliver s _ pre post o hout hqstate⟩

private theorem inv_run {s t : Config Phase} {sched : Schedule}
    (hs : Inv s) (hrun : Run model s sched t) : Inv t := by
  induction hrun with
  | nil => exact hs
  | cons hstep _ ih => exact ih (inv_step hs hstep)

/-- In every S4.1 run of the lowered `putmem_nbi_block` + `quiet` kernel that
returns (`final.pc actor = none`), the NBI put's completion strictly precedes
the `quiet` return in the execution history. -/
theorem putCompletionPrecedesReturn {sched : Schedule} {final : Config Phase}
    (hrun : Run model (model.initial initState) sched final)
    (hret : final.pc actor = none) :
    ∃ s d q, s < d ∧ d < q ∧
      final.history[s]? = some (Occurrence.issued actor putEmission) ∧
      final.history[d]? = some (Occurrence.delivered actor expectedPut s) ∧
      final.history[q]? = some (Occurrence.issued actor quietEmission) := by
  have hinv := inv_run inv_initial hrun
  obtain ⟨_, hmain⟩ := hinv
  rw [hret] at hmain
  exact hmain.2

#axiomsClean putCompletionPrecedesReturn

/-- Before the NBI put is delivered, `quiet` is blocked in S4.1 and cannot fire. -/
theorem quietBlockedBeforeCompletion :
    let mid : Machine := {
      mem := initState
      history := [Occurrence.segment actor ∅ ∅, Occurrence.issued actor putEmission, Occurrence.segment actor ∅ ∅]
      pending := [⟨actor, expectedPut, 1, none⟩]
    }
    BlockedMember model mid quietEmission := by
  dsimp only
  refine ⟨?_, fun k p m h => by simp [quietEmission, expectedQuiet, VeriTile.Dist.Event.accesses] at h,
    Or.inr ⟨.delivered actor, .ge, 1, .shmem .acquire, 0, rfl, rfl, ?_, by simp [Cmp.holds]⟩⟩
  · intro k p m h; simp [quietEmission, expectedQuiet, VeriTile.Dist.Event.accesses] at h
  · simp [Machine.count?, Machine.trace, Occurrence.event?, Counter.value,
      putEmission, VeriTile.Dist.Event.bump?, model, Launch.initialCount]

#axiomsClean quietBlockedBeforeCompletion

/-- Non-vacuity: the lowered kernel has a complete S4.1 execution in which the
put is initiated, delivered, waited on by `quiet`, and returned. -/
theorem admissibleRunCompletes :
    ∃ sched final, Run model (model.initial initState) sched final ∧ Complete final := by
  let s0 := model.initial initState
  let s1 : Config Phase := { s0 with
    history := [Occurrence.segment actor ∅ ∅]
    pc := Function.update s0.pc actor (some (.waiting putEmission [] (fun _ => Phase.quiet))) }
  have step1 : step model s0 (.agent actor) s1 := by
    have h := step.segment (l := model) (s := s0) (a := actor) (pc := Phase.put)
      (seg := emptySegment actor) (mem := initState)
      (by simp [s0, Launch.initial, model]) rfl rfl
      (fun p hp => by simp [emptySegment] at hp) rfl
    simpa only [s1, s0, Launch.initial, model, emptySegment, Next.cursor, List.nil_append] using h
  let s2 : Config Phase := {
    mem := initState
    history := [Occurrence.segment actor ∅ ∅, Occurrence.issued actor putEmission]
    pending := [⟨actor, expectedPut, 1, none⟩]
    pc := Function.update s1.pc actor (some (.ready Phase.quiet)) }
  have step2 : step model s1 (.agent actor) s2 := by
    refine step.fire (a := actor) (h := putEmission) (t := []) (k := fun _ => Phase.quiet) (values := [none])
      (by simp [s1]) (by intro x hx; simp at hx; subst hx; decide) ?_
    refine FireGroup.cons (fun _ _ _ hm => by simp [putEmission, expectedPut, VeriTile.Dist.Event.accesses] at hm) (fun _ _ _ _ hin => ?_) ?_ (Fire.initiate _ _ rfl) (.nil _)
    · obtain ⟨_, hpos, _⟩ := hin
      simp [Transfer.pending, s1, Machine.trace, Occurrence.event?] at hpos
    · rintro (⟨_, hm, _⟩ | ⟨_, _, hm, _⟩) <;> cases hm
  let mem3 : DistState := initState.putCell dstCellRemote (initState.cell srcCell)
  let s3 : Config Phase := { s2 with
    mem := mem3
    pending := []
    history := s2.history ++ [Occurrence.delivered actor expectedPut 1] }
  have step3 : step model s2 (.delivery 1) s3 := by
    have hacc : (VeriTile.Dist.Event.complete expectedPut).AccessibleBy model.symm actor := by
      intro k p m hm
      simp [VeriTile.Dist.Event.accesses, expectedPut, Bump.accesses] at hm
      rcases hm with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ <;>
        simp [AccessibleAt, Accessible, actor, srcCell, dstCellRemote, model]
    have h := step.deliver (l := model) (s := s2) (pre := []) (post := [])
      (o := ⟨actor, expectedPut, 1, none⟩)
      (b := ⟨.delivered actor, .add, 1, .shmem .release⟩) (old := 0)
      rfl rfl
      (fun _ => by
        simp [s2, Machine.count?, Machine.trace, Occurrence.event?, Counter.value,
          putEmission, VeriTile.Dist.Event.bump?, model, Launch.initialCount])
      (fun _ hm => by cases hm)
      (fun _ hc => by cases hc)
      hacc
      (fun _ _ _ _ _ hm => by cases hm)
    simpa only [s3, mem3, model, Tutorial01.putCellWrites, expectedPut, List.nil_append] using h
  let s4 : Config Phase := { s3 with
    history := s3.history ++ [Occurrence.segment actor ∅ ∅]
    pc := Function.update s3.pc actor (some (.waiting quietEmission [] (fun _ => Phase.done))) }
  have step4 : step model s3 (.agent actor) s4 := by
    have h := step.segment (l := model) (s := s3) (a := actor) (pc := Phase.quiet)
      (seg := emptySegment actor) (mem := mem3)
      (by simp [s3, s2]) rfl rfl
      (fun p hp => by simp [emptySegment] at hp) rfl
    simpa only [s4, s3, model, emptySegment, Next.cursor] using h
  let s5 : Config Phase := {
    mem := mem3
    history := s4.history ++ [Occurrence.issued actor quietEmission]
    pending := []
    pc := Function.update s4.pc actor (some (.ready Phase.done)) }
  have step5 : step model s4 (.agent actor) s5 := by
    refine step.fire (a := actor) (h := quietEmission) (t := []) (k := fun _ => Phase.done) (values := [none])
      (by simp [s4]) (by intro x hx; simp at hx; subst hx; decide) ?_
    refine FireGroup.cons
      (fun _ _ _ h => by simp [quietEmission, expectedQuiet, VeriTile.Dist.Event.accesses] at h)
      (fun _ _ _ h _ => by simp [quietEmission, expectedQuiet, VeriTile.Dist.Event.accesses] at h)
      (by rintro (⟨_, hm, _⟩ | ⟨_, _, hm, _⟩) <;> cases hm) ?_ (.nil _)
    apply Fire.wait _ _ _ _ _ 1
    · simp [s4, s3, s2, Machine.count?, Machine.trace, Occurrence.event?, Counter.value,
        putEmission, expectedPut, VeriTile.Dist.Event.bump?, SignalOp.apply, model, Launch.initialCount]
    · simp [Cmp.holds]
  let s6 : Config Phase := { s5 with
    history := s5.history ++ [Occurrence.segment actor ∅ ∅]
    pc := Function.update s5.pc actor none }
  have step6 : step model s5 (.agent actor) s6 := by
    have h := step.segment (l := model) (s := s5) (a := actor) (pc := Phase.done)
      (seg := emptySegment actor) (mem := mem3)
      (by simp [s5]) rfl rfl
      (fun p hp => by simp [emptySegment] at hp) rfl
    simpa only [s6, s5, model, emptySegment, Next.cursor] using h
  refine ⟨[.agent actor, .agent actor, .delivery 1, .agent actor, .agent actor, .agent actor], s6,
    .cons step1 (.cons step2 (.cons step3 (.cons step4 (.cons step5 (.cons step6 (.nil _)))))), ?_⟩
  refine ⟨fun a => ?_, fun _ hm => by cases hm⟩
  by_cases ha : a = actor
  · subst ha; simp [s6]
  · simp [s6, s5, s4, s3, s2, s1, s0, Launch.initial, model, ha]

#axiomsClean admissibleRunCompletes

end VeriTile.Tests.TritonDistShmem.QuietExample
