-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/p2p.py:66-85
-- Licence: MIT
-- Changes: transcribed to Lean; inline the byte view at the two pointer operands
import VeriTile.Triton.DSL.CallSignature
import VeriTile.Dist.Frontend.TritonDist.Segments
import VeriTile.Dist.Frontend.TritonExt.PointerCasts
import VeriTile.Meta.StatementAudit
import bench.dist.p2p.Partition
import bench.dist.p2p.Smoke

namespace VeriTile.Bench.P2P
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open scoped VeriTile.Dist.Frontend.TritonDist
set_option maxHeartbeats 8000000

def signature : CallSignature where
  pointers := [("src_ptr", .bf16)]
  scalars := [("src_pe", .integer), ("data_size_byte", .integer)]
  constexpr := []

/-- Inline the sole int8 view at its two uses. The original binding goes through
`sourceGet` separately. See check_sources.py for the checked source delta. -/
def root55 (src_ptr : RegionName) : Body := with_triton_signature signature in triton {
    NUM_SMS = tl.num_programs(0)
    pid = tl.program_id(0)
    data_size_byte_per_pid = tl.cdiv(data_size_byte, NUM_SMS)
    data_copy_begin = pid * data_size_byte_per_pid
    data_copy_end = min(data_copy_begin + data_size_byte_per_pid, data_size_byte)

    data_copy_real_size = data_copy_end - data_copy_begin

    libshmem_device.getmem_block(
        tl.cast(src_ptr, tl.pointer_type(tl.int8)) + data_copy_begin,
        tl.cast(src_ptr, tl.pointer_type(tl.int8)) + data_copy_begin,
        data_copy_real_size,
        src_pe,
    )
}

open private bytesAt operandNat stepPrefixCode from VeriTile.Dist.Frontend.TritonDist.Segments
set_option maxRecDepth 22000

def arg (bytes pid : Nat) : LaunchArgs where
  agent := issuer pid
  numRanks := 2
  symmetric := fun n => n == "buf"
  waitReading := .eq
  order := fun _ _ => Equiv.refl _
  wholeCta := Bool.true
  threadCount := 1024
  collectiveReady := fun _ => Bool.true
  byteRange := fun _ addr offset count => do
    let b ← offset
    guard (addr == buf 0 0 && b % 2 == 0 && count % 2 == 0 && b + count ≤ bytes)
    return ((List.range (count / 2)).map fun i => {addr with offset := addr.offset + b / 2 + i})

def block (bytes grid pid : Nat) : BlockState :=
  let st := { (default : BlockState) with pids := DistState.programIds [pid], numPids := fun _ => grid }
  (st.setReg "data_size_byte" .int [] (Tile.scalar bytes)).setReg "src_pe" .int [] (Tile.scalar 1)

noncomputable def plan (bytes grid pid : Nat) : Option Shmem.TransferPlan := do
  let [.code code, .site site] := (root55 "buf").nodes | none
  let .shmem c := site.call | none
  let s ← stepPrefixCode code (block bytes grid pid)
  let args := arg bytes pid
  let ctx : Shmem.Context := {
    issuer := args.agent, peCount := 2, symmetric := args.symmetric,
    evalNat := operandNat s site, evalByteRange := bytesAt s site args,
    evalSignalWord := fun _ => none, collectiveReady := args.collectiveReady }
  let .transfer t ← c.lower ctx | none
  return t

/-- Check both compiled offsets, byte count, PE, and operation kind without
materializing a list of millions of addresses. The test callback consumes
the operands only. It is never used to construct a transfer plan. -/
noncomputable def checkOperands (words grid pid : Nat) : Option Unit := do
  let [.code code, .site site] := (root55 "buf").nodes | none
  let .shmem (.copy (.get Bool.false) dst src len pe) := site.call | none
  let s ← stepPrefixCode code (block (2 * words) grid pid)
  let n ← operandNat s site len
  guard ((← operandNat s site pe) == 1 && n == count words grid pid)
  let args := {arg (2 * words) pid with byteRange := fun _ addr offset _ => do
    guard (addr == buf 0 0 && offset == some (start words grid pid))
    return []}
  let _ ← bytesAt s site args dst n
  let _ ← bytesAt s site args src n
  return ()

/-- Reuse the projected gets only after every compiled CTA agrees on its
symmetric base, peers and byte interval. -/
noncomputable def checkedRead (words grid : Nat) (order : List Nat)
    (src stage target : Buffer) : Option Buffer := do
  guard (order.all fun pid => (checkOperands words grid pid).isSome)
  receive words grid order src stage target

theorem checked_copy {words grid : Nat} (accepted : Accepted words grid)
    (checks : ∀ pid < grid, checkOperands words grid pid = some ())
    (order : List Nat) (done : order.Perm (List.range grid)) (src stage target : Buffer) :
    checkedRead words grid order src stage target =
      some (fun i => if i < words then src i else target i) := by
  have ok : (order.all fun pid => (checkOperands words grid pid).isSome) = Bool.true := by
    apply List.all_eq_true.mpr
    intro pid hp
    rw [checks pid (List.mem_range.mp (done.mem_iff.mp hp))]
    rfl
  unfold checkedRead
  rw [ok]
  exact copy_complete accepted order done src stage target

theorem default_operands (pid : Nat) (hp : pid < 8) :
    checkOperands (8192 * 6144) 8 pid = some () := by
  interval_cases pid <;> rfl'

theorem default_read (order : List Nat) (done : order.Perm (List.range 8)) (src stage target : Buffer) :
    checkedRead (8192 * 6144) 8 order src stage target =
      some (fun i => if i < 8192 * 6144 then src i else target i) :=
  checked_copy default_launch default_operands order done src stage target

/-- Unlike the compact operand check, the small fixtures use full M1 lowering. -/
theorem smoke_plan :
    plan 2 1 0 = some ⟨issuer 0, oneWord 0, Bool.true⟩ := by rfl'

theorem paired_plans (pid : Nat) (hp : pid < 2) :
    plan 4 2 pid = some ⟨issuer pid, oneWord pid, Bool.true⟩ := by
  interval_cases pid <;> rfl'

theorem blocking_events :
    (plan 2 1 0).map Shmem.TransferPlan.callStep =
      some [.initiate (oneWord 0), .complete (oneWord 0)] := by
  rw [smoke_plan]
  rfl

/-- Explicit limit of the current run-level lowering, even on one aligned word. -/
theorem cursor_refuses :
    (root55 "buf").start.prepare (arg 2 0) (block 2 1 0) = none := by rfl'

example : plan 2 2 0 = none := by rfl'
example : plan 2 2 1 = none := by rfl'

#axiomsClean default_operands
#axiomsClean checked_copy
#axiomsClean default_read
#print_trust_assumptions default_read
#axiomsClean smoke_plan
#axiomsClean paired_plans
#axiomsClean blocking_events
#axiomsClean cursor_refuses

end VeriTile.Bench.P2P
