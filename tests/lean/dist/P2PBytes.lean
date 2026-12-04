-- Source: Triton-distributed@7908e4ea python/triton_dist/kernels/nvidia/p2p.py:89-115 (MIT).
import VeriTile.Dist.Frontend.TritonExt.P2PBytes
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonExt.PointerCasts
open VeriTile.Dist.Frontend.P2PBytes

namespace VeriTile.Tests.P2PBytes

private def alloc (name : String) (base n : Nat) (dtype : SourceDType) : Allocation :=
  ⟨.global 0, name, base, n, dtype, Bool.true⟩

private def ports (n : Nat) : Ports :=
  ⟨alloc "sender" 0x10000000 n .bf16, alloc "receiver" 0x20000000 n .bf16,
   alloc "flags" 0x30000000 128 .i64, 1⟩

private def rangeAndSignal (p : Ports) (n sm pid : Nat) := do
  let x ← issue p n sm pid 1
  return (x.start, x.count, x.signal.address, x.signal.signedStorage, x.signal.op, x.signal.value)

private def flag (pid : Nat) : Addr := ⟨.global 1,"flags",pid⟩

-- Actual benchmark's split and aligned control. No giant source array is evaluated.
example : rangeAndSignal (ports 100663296) 100663296 7 0 =
    .ok (0,14380471,flag 0,Bool.true,.set,1) := rfl
example : rangeAndSignal (ports 100663296) 100663296 7 1 =
    .ok (14380471,14380471,flag 1,Bool.true,.set,1) := rfl
example : rangeAndSignal (ports 100663296) 100663296 8 7 =
    .ok (88080384,12582912,flag 7,Bool.true,.set,1) := rfl

private def sevenIssued := (List.range 7).mapM fun pid =>
  issue (ports 100663296) 100663296 7 pid 1

private def seven := sevenIssued.toOption.getD []

example : sevenIssued = .ok seven ∧ seven.length = 7 := ⟨rfl,rfl⟩

private theorem seven_coverage (i : Nat) (bound : i < 100663296) :
    seven.any (·.covers i) = Bool.true := by
  let intervals : List (Nat × Nat) := [(0,14380471),(14380471,14380471),
    (28760942,14380471),(43141413,14380471),(57521884,14380471),
    (71902355,14380471),(86282826,14380470)]
  have coords : seven.map (fun x => (x.start,x.count)) = intervals := rfl
  have check : (seven.map fun x => (x.start,x.count)).any
      (fun q => decide (q.1 ≤ i) && decide (i < q.1 + q.2)) = seven.any (·.covers i) := by
    simp [List.any_map, Packet.covers,Function.comp_def]
  rw [← check, coords]
  simp [intervals,List.any,Bool.or_eq_true,Bool.and_eq_true]
  omega

/-- Every typed word of the benchmark's split seven-CTA launch, with arbitrary source bits
and receiver state, follows from completed packets in any permutation of their delivery order. -/
theorem benchmark_words (src : Words) (s t : Receiver) (jobs : List (Packet (ports 100663296)))
    (order : jobs.Perm seven) (completed : receive src s jobs = .ok t)
    (k : Nat) (bound : k < 50331648) : word t.payload k = src k := by
  apply received_word src jobs s t completed
  · rw [List.any_eq_true]
    obtain ⟨x,hx,hc⟩ := List.any_eq_true.mp (seven_coverage (2*k) (by omega))
    exact ⟨x,order.mem_iff.mpr hx,hc⟩
  · rw [List.any_eq_true]
    obtain ⟨x,hx,hc⟩ := List.any_eq_true.mp (seven_coverage (2*k+1) (by omega))
    exact ⟨x,order.mem_iff.mpr hx,hc⟩

#axiomsClean benchmark_words

private def source : Words := fun k => FP.Value.ofBits .bf16 (if k == 0 then 0x7FC3 else 0x8000)
private def old : Words := fun _ => FP.Value.ofBits .bf16 0x1234
private def control : DistState where
  numRanks := 2
  cell _ := MemCell.of .int 0
  context _ := ⟨fun _ _ _ => none, fun _ _ => 0, fun _ => 1⟩

-- A real pointer check reads the two remote signals using the same signed storage as the caller.
private def observed (pid : Nat) (s : DistState) : Except String (Option (BitVec 64)) :=
  (⟨flag pid, Bool.true, .eq, 1⟩ : SignalWait).observe s.cell

-- The remote int64 flags belong to the launch, even when only one put has
-- completed. Import each signed zero exactly once before observing any subset.
private def initialReceiver (raw : DistState) (count : Nat := 4) : Except String Receiver := do
  let s ← (List.range count).foldlM (fun st i =>
    (⟨flag i, Bool.true, .eq, 1⟩ : SignalWait).install st) raw
  return ⟨bytes old,s⟩

private def wrongFlagTag := do
  let t ← initialReceiver (control.putCell (flag 2) (.of .nat 0))
  observed 2 t.control

example : wrongFlagTag = .error "signal wait: expected an int64 cell" := by decide

private def benchmarkStart := initialReceiver control 7

private def successfulWaits (s : Receiver) :=
  (List.range 7).mapM fun pid => observed pid s.control

private def sevenSignals : List (Option (BitVec 64)) := List.replicate 7 (some 1)

private def benchmarkRun := do
  let initial ← benchmarkStart
  let before ← successfulWaits initial
  let finished ← receive source initial seven
  let signals ← successfulWaits finished
  return ((word initial.payload 7190235).bits, before, (word finished.payload 7190235).bits, signals)

/-- The seven nonempty puts in this two-rank launch complete. The receiver's split BF16
word changes from `0x1234` to `0x8000`, and all seven actual EQ-1 signal observations succeed. -/
theorem benchmarkRun_observes : benchmarkRun =
    .ok ((0x1234 : BitVec 16), List.replicate 7 none, (0x8000 : BitVec 16), sevenSignals) := by decide

/-- A closed instance of `benchmark_words` on the seven original benchmark partitions.
Every word agrees with this fixed source after the displayed successful completion order. -/
theorem benchmark_instance : ∃ initial finished,
    benchmarkStart = .ok initial ∧ receive source initial seven = .ok finished ∧
    (∀ k, k < 50331648 → word finished.payload k = source k) ∧
    successfulWaits finished = .ok sevenSignals := by
  have got := benchmarkRun_observes
  cases hs : benchmarkStart with
  | error e => simp [benchmarkRun, hs, Bind.bind, Except.bind] at got
  | ok initial =>
    cases hbefore : successfulWaits initial with
    | error e => simp [benchmarkRun, hs, hbefore, Bind.bind, Except.bind] at got
    | ok before =>
      cases hf : receive source initial seven with
      | error e => simp [benchmarkRun, hs, hbefore, hf, Bind.bind, Except.bind] at got
      | ok finished =>
        refine ⟨initial, finished, rfl, hf, benchmark_words source initial finished seven (.refl _) hf, ?_⟩
        cases hw : successfulWaits finished with
        | error e => simp [benchmarkRun, hs, hbefore, hf, hw, Bind.bind, Except.bind] at got
        | ok signals =>
          simp [benchmarkRun, hs, hbefore, hf, hw, Bind.bind, Except.bind, pure, Except.pure] at got
          rw [got.2.2.2]

#axiomsClean benchmarkRun_observes
#axiomsClean benchmark_instance

private def run (order : List Nat) := do
  let ps ← order.mapM fun pid => issue (ports 4) 4 4 pid 1
  let result ← receive source (← initialReceiver control) ps
  return ((word result.payload 0).bits, (word result.payload 1).bits,
    ← observed 0 result.control, ← observed 1 result.control)

theorem one_signal_partial : run [0] = .ok (0x12C3,0x1234,some 1,none) := by decide
theorem other_signal_partial : run [1] = .ok (0x7F34,0x1234,none,some 1) := by decide
theorem both_orders : run [0,1] = .ok (0x7FC3,0x1234,some 1,some 1) ∧
    run [1,0] = run [0,1] := by decide
theorem complete_payload : run [3,0,2,1] = .ok (0x7FC3,0x8000,some 1,some 1) := by decide

private def outOfWorld := do
  let x ← issue (ports 4) 4 4 0 1
  let t ← complete source x (← initialReceiver {control with numRanks := 1})
  observed 0 t.control

example : outOfWorld = .error "BF16 put: endpoint outside the receiver launch" := by decide

private def readResult (order : List Nat) (k : Nat) := do
  let ps ← order.mapM fun pid => issue (ports 4) 4 4 pid 1
  readAfter source (← initialReceiver control) ps k

example : readResult [1] 0 = .error "BF16 put: word not fully received" := by decide
example : readResult [0,0] 0 = .error "BF16 put: word not fully received" := by decide
example : readResult [0,1] 0 = .ok (FP.Value.ofBits .bf16 0x7FC3) := by decide
example : readResult [3,2,0,1] 1 = .ok (FP.Value.ofBits .bf16 0x8000) := by decide

example : (issue {ports 4 with src := alloc "sender" 0x10000000 4 .fp16} 4 4 0 1).toOption = none := by decide
example : (issue {ports 4 with peer := 0} 4 4 0 1).toOption = none := by decide
example : (issue {ports 4 with flags := alloc "receiver" 0x30000000 128 .i64} 4 4 0 1).toOption = none := by decide
example : (issue (ports 4) 0 (2^31) 0 1).toOption = none := by decide
example : (issue {ports 4 with peer := 2^31} 4 4 0 1).toOption = none := by decide
example : (issue (ports 4) 3 1 0 1).toOption = none := by decide
example : (issue (ports 4) 4 5 5 1).toOption = none := by decide
example : (issue (ports 4) 4 6 5 1).toOption = none := by decide
example : (issue (ports 4) 6 1 0 1).toOption = none := by decide
#axiomsClean one_signal_partial
#axiomsClean both_orders
#axiomsClean complete_payload
end VeriTile.Tests.P2PBytes
