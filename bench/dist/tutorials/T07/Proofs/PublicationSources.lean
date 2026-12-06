-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a tutorials/07-overlapping-allgather-gemm.py
-- Licence: MIT
-- Changes: transcribed to Lean; instantiate the complete producer and repaired consumer quotations.
import bench.dist.tutorials.T07.Kernels
import bench.dist.tutorials.T07.Proofs.Concurrent
import VeriTile.Staging.Dist.TritonDistProgram
import VeriTile.Dist.HB
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions
namespace VeriTile.Bench.T07.Publication
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
noncomputable section
set_option maxRecDepth 200000
set_option maxHeartbeats 2000000

def buffer (r k : Nat) : Addr := ⟨.global r,"A",k⟩
def ready (r owner : Nat) : Addr := ⟨.global r,"ready",owner⟩
def lane (r pid : Nat) : Agent := .cta ⟨r,[pid]⟩
def cells (r start n : Nat) := (List.range n).map fun j => buffer r (start+j)
def packet (src dst count : Nat) : Transfer :=
  ⟨cells src (src*count) count,cells dst (src*count) count,Bool.false,
   some ⟨.word (ready dst src),.set,1,.shmem .release⟩⟩

/-- Host half-precision operand and int64 ready allocations, both symmetric.
Whole-CTA participation is supplied through the signed collective callback. -/
def args (world elems rank pid : Nat) (participates : Bool) : LaunchArgs :=
  { agent := lane rank pid, numRanks := world,
    symmetric := fun name => name == "A" || name == "ready", waitReading := .eq,
    order := fun _ _ => Equiv.refl _, wholeCta := Bool.true,
    collectiveReady := fun _ => participates,
    signalRegion := fun p => if p.region == "ready" && p.offset < world then some (.nvshmem Bool.true) else none,
    byteRange := fun _ p off n =>
      if off.isSome then none
      else if p.region == "A" && n % 2 == 0 && p.offset + n / 2 ≤ world * elems then
        some ((List.range (n/2)).map fun k => {p with offset := p.offset + k})
      else if p.region == "ready" && p.offset < world && n == 8 then some [p] else none }

def registers (world localSize elems rank pid : Nat) : BlockState :=
  ({ (default : BlockState) with pids := fun _ => pid, numPids := fun _ => world / localSize - 1 } : BlockState)
    |>.setReg "elem_per_rank" .int [] (Tile.scalar (elems:Int))
    |>.setReg "size_per_elem" .int [] (Tile.scalar (2:Int))
    |>.setReg "signal_target" .int [] (Tile.scalar (1:Int))
    |>.setReg "rank" .int [] (Tile.scalar (rank:Int))
    |>.setReg "local_world_size" .int [] (Tile.scalar (localSize:Int))
    |>.setReg "world_size" .int [] (Tile.scalar (world:Int))

def emitted (world localSize elems rank pid : Nat) (participates : Bool) :=
  let b := nvshmem_device_producer_p2p_put_block_kernel "A" "ready"
  (projectFlat (args world elems rank pid participates) 3 b.start (registers world localSize elems rank pid)).map
    (List.filterMap Sum.getRight?)

/-- A sender at local rank zero on the second node targets PE0. One source shard
has 128 rows and one half word per row, so the source byte count is 256. -/
theorem source_packet : emitted 4 2 128 2 0 Bool.true =
    some [⟨lane 2 0,.initiate (packet 2 0 128),.noValue⟩] := by rfl'

/-- Two CTAs on PE3 of three two-PE nodes target different nodes at local rank 1,
including the wraparound to PE1. The excluded pid has no send. -/
theorem source_grid : emitted 6 2 2 3 0 Bool.true =
    some [⟨lane 3 0,.initiate (packet 3 5 2),.noValue⟩] ∧
    emitted 6 2 2 3 1 Bool.true =
    some [⟨lane 3 1,.initiate (packet 3 1 2),.noValue⟩] ∧
    emitted 6 2 2 3 2 Bool.true = some [] ∧
    emitted 4 2 2 2 0 Bool.false = none := by
  refine ⟨?_,?_,?_,?_⟩ <;> rfl'

abbrev W := lane 2 0
abbrev R := lane 0 2
abbrev transfer_ := packet 2 0 128
abbrev sig := ready 0 2
abbrev send_ : Emission := ⟨W,.initiate transfer_,.noValue⟩
abbrev wait_ : Emission := ⟨R,.wait (.word sig) .eq 1 (.shmem .acquire),.noValue⟩

def initialCell (p : Addr) : MemCell :=
  if p.region = "ready" then MemCell.of .nat 0
  else if p.space = Space.global 2 then MemCell.of .fp16 (some (if p.offset % 2 = 0 then 9 else 11))
  else MemCell.of .fp16 (some 7)

def base : DistState :=
  let regs := registers 4 2 128 2 0
  let gregs := (regs.setReg "M" .int [] (Tile.scalar (512:Int))).setReg "N" .int [] (Tile.scalar (256:Int))
  let gregs := { (gregs.setReg "K" .int [] (Tile.scalar (1:Int))) with numPids := fun _ => 132 }
  { DistState.single regs with context := fun a => if a = R then (DistState.single gregs).context a else (DistState.single regs).context a, numRanks := 4, cell := initialCell }
def wrArgs := args 4 128 2 0 Bool.true
def rdArgs := args 4 128 0 2 Bool.true
def wrBody := nvshmem_device_producer_p2p_put_block_kernel "A" "ready"
def rdBody := repairedConsumer "A" "B" "C" "ready" "comm"
  512 256 1 0 4 128 256 64 8 132 1 2 (by decide)
def stage (w : CellWrites) : Launch VeriTile.Dist.Frontend.TritonDist.Cursor where
  program a := if a=W then agentProgram wrArgs else agentProgram {rdArgs with agent:=a}
  start a := if a=W then some wrBody.start else if a=R then some rdBody.start else none
  symm := wrArgs.symmetric
  reach := .global
  gridRank := fun _ => 1
  abstractInitial := fun _ => 0
  roster := fun _ => none
  cells := w


namespace ReaderCut
open Concurrent (fastPrefix prefix_exact initialPC take selectAt Stop)
open private visitWork visitNodes visitNode visitIterations iterationBindings from VeriTile.Dist.Frontend.TritonDist.Segments
open private Prefix.run from VeriTile.Dist.Frontend.TritonDist.Segments
def part : Concurrent.Pieces :=
  match rdBody.nodes with
  | [.code pre,.loop idx bounds rest] => ⟨pre,idx,bounds,rest⟩
  | _ => ⟨[],"",.counted "",[]⟩
theorem exact_source : rdBody.nodes = [.code part.pro,.loop part.idx part.bounds part.iter] := by rfl
def work := selectAt part
theorem iter_eq : part.iter = [.code work.header,.branch work.cond [.code work.select,work.inner] [],
    .code work.work] := by rfl
def f0 := {state := (base.view rdArgs.agent),code := [] : Prefix}
def f1 := take f0 part.pro (by rfl')
def iter := Stmt.assign .int [] "_" (.constInt 0)
theorem bounds1 : iterationBindings f1.state part.idx part.bounds = some [iter] := by rfl'
def f2 := take f1 [iter] (by rfl')
def f3 := take f2 work.header (by rfl')
def f4 := take f3 work.select (by rfl')
theorem test : f3.state.regs .bool [] work.cond=some (Tile.scalar Bool.true) := by rfl'
open private Advance Advance.cut Advance.more from VeriTile.Dist.Frontend.TritonDist.Segments
def actualInner := visitNode rdArgs work.inner f4 (initialPC rdBody)
structure Stop where
  p : Prefix
  g : SiteGroup
  k : Cursor
def found : Option Stop := do
  let Advance.cut p g k ← actualInner | none
  return ⟨p,g,k⟩
def innerStop := found.get (by rfl')
theorem actual_stop : actualInner = some (Advance.cut innerStop.p innerStop.g innerStop.k) := by rfl'
def actualEvent := Event.wait (.word sig) .eq 1 (.shmem .acquire)
theorem saw : innerStop.g.head.event = actualEvent := by rfl'
def firstCut := rdBody.start.prepare rdArgs ((base.view rdArgs.agent))
/-- Starting at the first instruction reaches an actual return-carrying wait
cut after selection of the first tile. Only its remaining work stack is hidden. -/
theorem first_wait : ∃ w : List Work, firstCut = some ⟨innerStop.p,some (innerStop.g,{innerStop.k with work := innerStop.k.work ++ w})⟩ := by
  change ∃ w : List Work, visitWork rdArgs [.code rdBody.nodes] f0 (initialPC rdBody) = some ⟨innerStop.p,some (innerStop.g,{innerStop.k with work := innerStop.k.work ++ w})⟩
  rw [exact_source]
  change ∃ w : List Work, visitWork _ [.code [.code part.pro,.loop part.idx part.bounds part.iter]] _ _ = some ⟨innerStop.p,some (innerStop.g,{innerStop.k with work := innerStop.k.work ++ w})⟩
  rw [iter_eq]
  have r1 : Prefix.run f0 part.pro = some f1 := by rw [prefix_exact]; rfl'
  have r2 : Prefix.run f1 [iter] = some f2 := by rw [prefix_exact]; rfl'
  have r3 : Prefix.run f2 work.header = some f3 := by rw [prefix_exact]; rfl'
  have r4 : Prefix.run f3 work.select = some f4 := by rw [prefix_exact]; rfl'

  have arrived := actual_stop
  unfold actualInner at arrived
  simp only [visitWork,visitNodes,visitNode,r1,bounds1,visitIterations,r2,r3,test,r4,arrived,
    Bind.bind,Option.bind,Pure.pure]
  simp only [Tile.scalar,ite_true,List.append_nil,List.append_assoc]
  exact ⟨_,rfl⟩

theorem first_code : Concurrent.Footprint.Empty innerStop.p.code := by
  apply Concurrent.Footprint.all_pure (Concurrent.Footprint.statement_empty 4)
  rfl'

theorem one : innerStop.g.head.emission rdArgs.agent = wait_ ∧ innerStop.g.tail = [] := by exact ⟨by rfl',by rfl'⟩
theorem coordinates : (f4.state.regs .int [] "offs_am").map (·.data PUnit.unit) = some 256 ∧
    (f4.state.regs .int [] "offs_bn").map (·.data PUnit.unit) = some 0 := by exact ⟨by rfl',by rfl'⟩
def resumed (extra : List Work) (count : Nat) :=
  ({innerStop.k with work := innerStop.k.work ++ extra} : Cursor).resume innerStop.g [some (.of .nat count)]
theorem returned_ready (extra : List Work) :
    Concurrent.readiness (resumed extra 1) innerStop.p.state = some Bool.true ∧
    Concurrent.readiness (resumed extra 0) innerStop.p.state = some Bool.false := by
  constructor <;> unfold Concurrent.readiness Concurrent.resumePrefix
  all_goals simp only [← Concurrent.fold_eq _ (Concurrent.stage_eq 3)]
  all_goals rfl'
#axiomsClean first_wait
#axiomsClean first_code
#axiomsClean one
#axiomsClean coordinates
#axiomsClean returned_ready
end ReaderCut

end
end VeriTile.Bench.T07.Publication
