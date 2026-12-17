import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveJudgment
import bench.dist.moe.all_to_all_single_2d.Proofs.StageSuffix

/-! #1472. One launch starts both the rank-local D1:177 staging
agents and all compiled receiver CTAs. The aggregate receiver is disabled. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined
open VeriTile.Dist VeriTile.Triton Layout SingleCall StagedPrefix
open HostBarrier (midBook midMarker)
open Staging (book)
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain

variable {p : Params} {rows cols sms : Nat} {w : CellWrites} {d s : Fin p.W}
variable {init : DistState} {cs : Schedule} {f g : Config PC}

/-- The former copy agent stages the input and releases its marker.
Its next idle segment retires it instead of starting the aggregate copy.
Each worker retains its own acquire and compiled tile loop. -/
noncomputable def launch (p : Params) (rows cols : Nat) (base : Launch PC) : Launch PC :=
  { prepend p base with
    start := fun a =>
      match decode p.W a with
      | some _ => some .copyAcquire
      | none => (prepend p base).start a
    program := fun a =>
      match decode p.W a with
      | some (d,s) => program p rows cols d s
      | none => { (prepend p base).program a with
          next := fun pc mem =>
            match roleOf p.W a, pc with
            | some (.copy _), .copyAcquire => .finish
            | _, _ => ((prepend p base).program a).next pc mem } }

theorem copy_start (r : Fin p.W) :
    (launch p rows cols (Grid.launch p sms w)).start (copyAgentOf r) = some .done := by
  simp only [launch,decode_none (roleOf_copy r),prepend,Grid.launch,Grid.withRoutes,Grid.start,
    roleOf_copy,launch_start_copy,Option.map_some]

theorem worker_start (r t : Fin p.W) :
    (launch p rows cols (Grid.launch p sms w)).start (worker r t) = some .copyAcquire := by
  simp [launch,decode_worker]


#axiomsClean copy_start
/--
info: Trust assumptions used by copy_start:
  none
-/
#guard_msgs in
#print_trust_assumptions copy_start

#axiomsClean worker_start
/--
info: Trust assumptions used by worker_start:
  none
-/
#guard_msgs in
#print_trust_assumptions worker_start

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined
