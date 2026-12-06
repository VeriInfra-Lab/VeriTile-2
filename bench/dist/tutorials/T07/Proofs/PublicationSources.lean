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

abbrev R := lane 0 2
abbrev transfer_ := packet 2 0 128
abbrev sig := ready 0 2
abbrev wait_ : Emission := ⟨R,.wait (.word sig) .eq 1 (.shmem .acquire),.noValue⟩
def initialCell (p : Addr) : MemCell :=
  if p.region = "ready" then MemCell.of .nat 0
  else if p.space = Space.global 2 then MemCell.of .fp16 (some (if p.offset % 2 = 0 then 9 else 11))
  else MemCell.of .fp16 (some 7)
def wrBody := nvshmem_device_producer_p2p_put_block_kernel "A" "ready"

namespace ReaderCut
structure Stop where
  p : Prefix
  g : SiteGroup
  k : Cursor
end ReaderCut

/-- Source geometries used by the checked two-CTA publication executions. In both,
PE2 sends its 128-word shard to PE0. On the three-node ring this is PID1. -/
inductive DirectGrid | twoNodes | threeNodes
namespace DirectGrid
def world : DirectGrid → Nat | .twoNodes => 4 | .threeNodes => 6
def pid : DirectGrid → Nat | .twoNodes => 0 | .threeNodes => 1
abbrev W (grid : DirectGrid) := lane 2 grid.pid
abbrev send_ (grid : DirectGrid) : Emission := ⟨grid.W,.initiate transfer_,.noValue⟩
def base (grid : DirectGrid) : DistState :=
  let regs := registers grid.world 2 128 2 grid.pid
  let gregs := (regs.setReg "M" .int [] (Tile.scalar ((grid.world * 128 : Nat):Int))).setReg "N" .int [] (Tile.scalar (256:Int))
  let gregs := { (gregs.setReg "K" .int [] (Tile.scalar (1:Int))) with numPids := fun _ => 132 }
  { DistState.single regs with context := fun a => if a = R then (DistState.single gregs).context a else (DistState.single regs).context a, numRanks := grid.world, cell := initialCell }
def wrArgs (grid : DirectGrid) := args grid.world 128 2 grid.pid Bool.true
def rdArgs (grid : DirectGrid) := args grid.world 128 0 2 Bool.true
def rdBody (grid : DirectGrid) := repairedConsumer "A" "B" "C" "ready" "comm"
  (grid.world * 128) 256 1 0 grid.world 128 256 64 8 132 1 2 (by decide)
def stage (grid : DirectGrid) (w : CellWrites) : Launch VeriTile.Dist.Frontend.TritonDist.Cursor where
  program a := if a=grid.W then agentProgram grid.wrArgs else agentProgram {grid.rdArgs with agent:=a}
  start a := if a=grid.W then some wrBody.start else if a=R then some grid.rdBody.start else none
  symm := grid.wrArgs.symmetric
  reach := .global
  gridRank := fun _ => 1
  abstractInitial := fun _ => 0
  roster := fun _ => none
  cells := w



namespace ReaderCut

open Concurrent (fastPrefix prefix_exact initialPC take selectAt Stop)
open private visitWork visitNodes visitNode visitIterations iterationBindings from VeriTile.Dist.Frontend.TritonDist.Segments
open private Prefix.run from VeriTile.Dist.Frontend.TritonDist.Segments
def part (grid : DirectGrid) : Concurrent.Pieces :=
  match grid.rdBody.nodes with
  | [.code pre,.loop idx bounds rest] => ⟨pre,idx,bounds,rest⟩
  | _ => ⟨[],"",.counted "",[]⟩
theorem exact_source (grid : DirectGrid) : grid.rdBody.nodes = [.code (part grid).pro,.loop (part grid).idx (part grid).bounds (part grid).iter] := by cases grid <;> rfl
def work (grid : DirectGrid) := selectAt (part grid)
theorem iter_eq (grid : DirectGrid) : (part grid).iter = [.code (work grid).header,.branch (work grid).cond [.code (work grid).select,(work grid).inner] [],
    .code (work grid).work] := by cases grid <;> rfl
def f0 (grid : DirectGrid) := {state := (grid.base.view grid.rdArgs.agent),code := [] : Prefix}
def f1 (grid : DirectGrid) := take (f0 grid) (part grid).pro (by cases grid <;> rfl')
def iter := Stmt.assign .int [] "_" (.constInt 0)
theorem bounds1 (grid : DirectGrid) : iterationBindings (f1 grid).state (part grid).idx (part grid).bounds = some [iter] := by cases grid <;> rfl'
def f2 (grid : DirectGrid) := take (f1 grid) [iter] (by cases grid <;> rfl')
def f3 (grid : DirectGrid) := take (f2 grid) (work grid).header (by cases grid <;> rfl')
def f4 (grid : DirectGrid) := take (f3 grid) (work grid).select (by cases grid <;> rfl')
theorem test (grid : DirectGrid) : (f3 grid).state.regs .bool [] (work grid).cond=some (Tile.scalar Bool.true) := by cases grid <;> rfl'
open private Advance Advance.cut Advance.more from VeriTile.Dist.Frontend.TritonDist.Segments
def actualInner (grid : DirectGrid) := visitNode grid.rdArgs (work grid).inner (f4 grid) (initialPC grid.rdBody)
abbrev Stop := Publication.ReaderCut.Stop
def found (grid : DirectGrid) : Option Stop := do
  let Advance.cut p g k ← (actualInner grid) | none
  return ⟨p,g,k⟩
def innerStop (grid : DirectGrid) := (found grid).get (by cases grid <;> rfl')
theorem actual_stop (grid : DirectGrid) : (actualInner grid) = some (Advance.cut (innerStop grid).p (innerStop grid).g (innerStop grid).k) := by cases grid <;> rfl'
def actualEvent := Event.wait (.word sig) .eq 1 (.shmem .acquire)
theorem saw (grid : DirectGrid) : (innerStop grid).g.head.event = actualEvent := by cases grid <;> rfl'
def firstCut (grid : DirectGrid) := grid.rdBody.start.prepare grid.rdArgs ((grid.base.view grid.rdArgs.agent))
/-- Starting at the first instruction reaches an actual return-carrying wait
cut after selection of the first tile. Only its remaining work stack is hidden. -/
theorem first_wait (grid : DirectGrid) : ∃ w : List Work, (firstCut grid) = some ⟨(innerStop grid).p,some ((innerStop grid).g,{(innerStop grid).k with work := (innerStop grid).k.work ++ w})⟩ := by
  have start : firstCut grid = visitWork grid.rdArgs [.code grid.rdBody.nodes]
      (f0 grid) (initialPC grid.rdBody) := by cases grid <;> rfl
  rw [start]
  rw [(exact_source grid)]
  change ∃ w : List Work, visitWork _ [.code [.code (part grid).pro,.loop (part grid).idx (part grid).bounds (part grid).iter]] _ _ = some ⟨(innerStop grid).p,some ((innerStop grid).g,{(innerStop grid).k with work := (innerStop grid).k.work ++ w})⟩
  rw [(iter_eq grid)]
  have r1 : Prefix.run (f0 grid) (part grid).pro = some (f1 grid) := by rw [prefix_exact]; cases grid <;> rfl'
  have r2 : Prefix.run (f1 grid) [iter] = some (f2 grid) := by rw [prefix_exact]; cases grid <;> rfl'
  have r3 : Prefix.run (f2 grid) (work grid).header = some (f3 grid) := by rw [prefix_exact]; cases grid <;> rfl'
  have r4 : Prefix.run (f3 grid) (work grid).select = some (f4 grid) := by rw [prefix_exact]; cases grid <;> rfl'

  have arrived := (actual_stop grid)
  unfold actualInner at arrived
  simp only [visitWork,visitNodes,visitNode,r1,(bounds1 grid),visitIterations,r2,r3,(test grid),r4,arrived,
    Bind.bind,Option.bind,Pure.pure]
  simp only [Tile.scalar,ite_true,List.append_nil,List.append_assoc]
  exact ⟨_,rfl⟩

theorem first_code (grid : DirectGrid) : Concurrent.Footprint.Empty (innerStop grid).p.code := by
  apply Concurrent.Footprint.all_pure (Concurrent.Footprint.statement_empty 4)
  cases grid <;> rfl'

theorem one (grid : DirectGrid) : (innerStop grid).g.head.emission grid.rdArgs.agent = wait_ ∧ (innerStop grid).g.tail = [] := by cases grid <;> exact ⟨by rfl',by rfl'⟩
theorem coordinates (grid : DirectGrid) : ((f4 grid).state.regs .int [] "offs_am").map (·.data PUnit.unit) = some 256 ∧
    ((f4 grid).state.regs .int [] "offs_bn").map (·.data PUnit.unit) = some 0 := by exact ⟨by cases grid <;> rfl',by cases grid <;> rfl'⟩
def resumed (grid : DirectGrid) (extra : List Work) (count : Nat) :=
  ({(innerStop grid).k with work := (innerStop grid).k.work ++ extra} : Cursor).resume (innerStop grid).g [some (.of .nat count)]
theorem returned_ready (grid : DirectGrid) (extra : List Work) :
    Concurrent.readiness ((resumed grid) extra 1) (innerStop grid).p.state = some Bool.true ∧
    Concurrent.readiness ((resumed grid) extra 0) (innerStop grid).p.state = some Bool.false := by
  constructor <;> unfold Concurrent.readiness Concurrent.resumePrefix
  all_goals simp only [← Concurrent.fold_eq _ (Concurrent.stage_eq 3)]
  all_goals cases grid <;> rfl'
end ReaderCut
end DirectGrid

abbrev W := DirectGrid.W .twoNodes
abbrev send_ := DirectGrid.send_ .twoNodes
abbrev base := DirectGrid.base .twoNodes
abbrev wrArgs := DirectGrid.wrArgs .twoNodes
abbrev rdArgs := DirectGrid.rdArgs .twoNodes
abbrev rdBody := DirectGrid.rdBody .twoNodes
abbrev stage := DirectGrid.stage .twoNodes
namespace ReaderCut
abbrev part := DirectGrid.ReaderCut.part .twoNodes
abbrev exact_source := DirectGrid.ReaderCut.exact_source .twoNodes
abbrev work := DirectGrid.ReaderCut.work .twoNodes
abbrev iter_eq := DirectGrid.ReaderCut.iter_eq .twoNodes
abbrev f0 := DirectGrid.ReaderCut.f0 .twoNodes
abbrev f1 := DirectGrid.ReaderCut.f1 .twoNodes
abbrev iter := DirectGrid.ReaderCut.iter
abbrev bounds1 := DirectGrid.ReaderCut.bounds1 .twoNodes
abbrev f2 := DirectGrid.ReaderCut.f2 .twoNodes
abbrev f3 := DirectGrid.ReaderCut.f3 .twoNodes
abbrev f4 := DirectGrid.ReaderCut.f4 .twoNodes
abbrev test := DirectGrid.ReaderCut.test .twoNodes
abbrev actualInner := DirectGrid.ReaderCut.actualInner .twoNodes
abbrev found := DirectGrid.ReaderCut.found .twoNodes
abbrev innerStop := DirectGrid.ReaderCut.innerStop .twoNodes
abbrev actual_stop := DirectGrid.ReaderCut.actual_stop .twoNodes
abbrev actualEvent := DirectGrid.ReaderCut.actualEvent
abbrev saw := DirectGrid.ReaderCut.saw .twoNodes
abbrev firstCut := DirectGrid.ReaderCut.firstCut .twoNodes
abbrev first_wait := DirectGrid.ReaderCut.first_wait .twoNodes
abbrev first_code := DirectGrid.ReaderCut.first_code .twoNodes
abbrev one := DirectGrid.ReaderCut.one .twoNodes
abbrev coordinates := DirectGrid.ReaderCut.coordinates .twoNodes
abbrev resumed := DirectGrid.ReaderCut.resumed .twoNodes
abbrev returned_ready := DirectGrid.ReaderCut.returned_ready .twoNodes
#axiomsClean first_wait
#axiomsClean first_code
#axiomsClean one
#axiomsClean coordinates
#axiomsClean returned_ready
end ReaderCut
end
end VeriTile.Bench.T07.Publication
