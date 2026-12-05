import VeriTile.Dist.Frontend.TritonDist.Segments
import VeriTile.Meta.StatementAudit

namespace VeriTile.Tests.D2RepeatedK11
open VeriTile.Triton VeriTile.Dist.Frontend.TritonDist
open scoped VeriTile.Dist.Frontend.TritonDist

private def sig : CallSignature := {pointers := [("flags", .i32), ("p", .i32)]}

-- Independent private names for each lexical invocation, even with an
-- intervening explicit lane region and a CTA launch branch.
private def repeated (flags p : RegionName) : Body := with_triton_signature sig in triton {
  rank = dl.rank()
  n = dl.num_ranks()
  pid = tl.program_id(0)
  if pid == 0:
    barrier_all_intra_node_atomic_cas_block(rank, rank, n, flags)
    with dl.simt_exec_region() as (lane, width):
      st(p + lane, lane)
    barrier_all_intra_node_atomic_cas_block(rank, rank, n, flags)
}

mutual
private def casCount : Node → Nat
  | .site s => match s.call with
    | .extra (.compareExchangeSpin ..) => 1
    | _ => 0
  | .branch _ a b => casCounts a + casCounts b
  | .loop _ _ b => casCounts b
  | _ => 0
private def casCounts : List Node → Nat
  | [] => 0
  | node :: rest => casCount node + casCounts rest
end

set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
theorem bothCallsRetained (flags p : RegionName) : casCounts (repeated flags p).nodes = 4 := by rfl'
#axiomsClean bothCallsRetained

-- A non-K11 common helper must not consume the historical first K11
-- namespace. Walk generated register bindings, including branches inside regions.
private def single (flags : RegionName) : Body := with_triton_signature
    {pointers := [("flags", .i32)]} in triton {
  rank = dl.rank()
  n = dl.num_ranks()
  barrier_all_intra_node_atomic_cas_block(rank, rank, n, flags)
}

private def afterGrid (flags p : RegionName) : Body := with_triton_signature sig in triton {
  rank = dl.rank()
  n = dl.num_ranks()
  barrier_on_this_grid(p, use_cooperative=true)
  barrier_all_intra_node_atomic_cas_block(rank, rank, n, flags)
}

mutual
private def bindingNames : Node → List RegName
  | .code stmts => stmts.filterMap fun s => match s with
    | .assign _ _ reg _ => some reg
    | _ => none
  | .site s => s.dest.toList.map (·.name)
  | .branch _ a b => nodeBindingNames a ++ nodeBindingNames b
  | .loop _ _ b => nodeBindingNames b
  | _ => []
private def nodeBindingNames : List Node → List RegName
  | [] => []
  | node :: rest => bindingNames node ++ nodeBindingNames rest
end

private def originalK11Name (body : Body) : Bool :=
  let names := nodeBindingNames body.nodes
  names.contains "__triton_dist_k11_remote" &&
    !(names.any (·.startsWith "__triton_dist_call_"))

set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
theorem firstCallNamesPreserved (flags p : RegionName) :
    originalK11Name (single flags) = Bool.true ∧ originalK11Name (afterGrid flags p) = Bool.true :=
  ⟨by rfl', by rfl'⟩
#axiomsClean firstCallNamesPreserved

/-- error: TritonDist: region input depends on CTA memory or an event -/
#guard_msgs in
example (flags p : RegionName) : Body := with_triton_signature sig in triton {
  rank = dl.rank()
  n = dl.num_ranks()
  barrier_all_intra_node_atomic_cas_block(rank, rank, n, flags)
  value = tl.load(p)
  with dl.simt_exec_region() as (lane, width):
    st(p + lane, value)
  barrier_all_intra_node_atomic_cas_block(rank, rank, n, flags)
}
end VeriTile.Tests.D2RepeatedK11
