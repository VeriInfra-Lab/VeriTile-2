import bench.dist.tutorials.T08.K20
import bench.dist.tutorials.T06.Proofs.Nodes.Implements
import bench.dist.tutorials.T06.Proofs.Nodes.JoinAdmission

/-! Owner list 72 item 5 (a). The T08 full-mesh suffix K20 (RS:622) → RS:632
join → RS:815 `nvshmem_barrier_all_on_stream` → RS:818 `ring_reduce`, on N ≥ 2
nodes with L local ranks and a variable shard size. RS:815 and RS:818 call the
same imported functions with the same arguments as T06:398 and T06:406
(`check_sources.py`), so the signed T06 Nodes grid is the model of this suffix,
with the RS sites in place of the T06 sites. The K20 quotation is
definitionally the K12 quotation (`K20.k20_eq_k12`).

The intra-node part (RS:599-613: peer copies, RS:608 barrier and local
reduction) is not executed here. Its result is the premise `ComposedIntraNode`
of the signed row `whole_grid_implements_s7`. The open RS:573-579 → RS:608 →
RS:612 peer-memory edge is therefore assumed, not proved. -/

namespace VeriTile.Bench.T08.K20Suffix
open VeriTile VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.TritonDist
open VeriTile.Dist.HostBarrier
open VeriTile.Tests.T05Pilot (Coordinate)
open VeriTile.Bench.T06.ShardReaders (offset)
open VeriTile.Bench.T06.Nodes.Readers (output)
open VeriTile.Bench.T06.WorldBarrier (round)
open VeriTile.Bench.T06.Nodes.Grid
open private args set from bench.dist.tutorials.T06.TransferHandoff

noncomputable section
variable {N L : Nat}

/-- First body event of the pinned K20 quotation, bound exactly as
`T06.Nodes.sourceCut` binds K12: offset `i`, `L` local ranks, `rows × cols`
BF16 words per shard, regions `rs_per_node` and `p2p` (RS:627-628). -/
def sourceCut (r : Fin (N*L)) (i : Fin (N-1)) (rows cols : Nat) : Option (Option Event) := do
  let k := K20.kernel_inter_node_p2p_for_same_local_rank "rs_per_node" "p2p"
  let b := set (set (set (set default "offset" i.val) "local_world_size" L) "M_per_rank" rows) "N" cols
  let cut ← k.start.prepare {args (N*L) with
    agent := T06.Nodes.sender r
    byteRange := fun _ addr off bytes => T06.Nodes.elements N (rows*cols) addr off bytes} b
  return cut.next.map fun g => g.1.head.event

theorem sourceCut_eq_k12 (r : Fin (N*L)) (i : Fin (N-1)) (rows cols : Nat) :
    sourceCut r i rows cols = T06.Nodes.sourceCut r i rows cols := by
  unfold sourceCut T06.Nodes.sourceCut
  rw [K20.k20_eq_k12]

/-- Each quoted remote K20 iteration emits the signed T06 packet: one put to
the same local rank on node `(node + i + 1) % N`. -/
theorem k20_emitted_general (r : Fin (N*L)) (i : Fin (N-1)) (rows cols : Nat) :
    sourceCut r i rows cols = some (some (.initiate (T06.Nodes.packet r i (rows*cols)))) :=
  (sourceCut_eq_k12 r i rows cols).trans (T06.Nodes.emitted_general r i rows cols)

/-- Every completed run issues, at each remote offset, the event of the
pinned K20 quotation. -/
theorem completed_k20_offsets {tma : Bool} {rows cols : Nat} {w : CellWrites} {init : DistState}
    {cs f}
    (run : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) cs f)
    (done : Complete f) (r : Fin (N*L)) :
    ∃ p : Nat → Nat, StrictMono p ∧ ∀ i : Fin (N-1),
      sourceCut r i rows cols = some (some (.initiate (T06.Nodes.packet r i (rows*cols)))) ∧
      f.history[p i.val]? = some (.issued (T06.Nodes.sender r)
        ⟨T06.Nodes.sender r,.initiate (T06.Nodes.packet r i (rows*cols)),.noValue⟩) := by
  obtain ⟨p, inc, hit⟩ := completed_k12_offsets run done r
  exact ⟨p, inc, fun i => ⟨k20_emitted_general r i rows cols, (hit i).2⟩⟩

/-- The K20 → RS:815 → RS:818 suffix. Given the intra-node result as the
premise `composed`, and the stream-join order of signed
`whole_grid_ordered_admission` (B3(b) `same_rank_stream_join_order`, as
that row prints), every reachable barrier call is admitted, the K20 quotation emits the modeled packets, and
every completion gives the real-number reading of the BF16 hierarchical
reduce-scatter, with safety, a race-free completion and a completing
extension from every prefix. -/
theorem k20_suffix_s7 (hn : 2 ≤ N) {tma : Bool} {rows cols : Nat} {w : CellWrites}
    {init : DistState} {words : Fin (N*L) → Fin N → Fin (rows*cols) → T05.BF16.Word}
    (x : GlobalWords N L rows cols) (value : GlobalValues N L rows cols)
    (finite : ∀ s d u, (x s d u).toRat? = some (value s d u))
    (localExact : LocalExact value)
    (nodeExact : NodeExact value)
    (composed : ComposedIntraNode rows cols x words)
    (valid : ValidInit rows cols init words)
    (order : ∀ k ∈ world N L tma rows cols, ∀ u ∈ k.joins, StreamJoinOrder.ordered u) :
    let l := launch N L tma rows cols w
    (∀ (r : Fin (N*L)) (i : Fin (N-1)),
      sourceCut r i rows cols = some (some (.initiate (T06.Nodes.packet r i (rows*cols))))) ∧
    (∀ cs f, Run l (l.initial init) cs f → ∀ r : Fin (N*L),
      (call N tma rows cols r.val).RunAdmitted (world N L tma rows cols) (issued N) round l f.history) ∧
    ImplementsAll l init (fun f =>
      (∀ (r : Fin (N*L)) (v : Coordinate rows cols), observation f r v = some (reference value r v)) ∧
      (∀ p, (∀ r : Fin (N*L), p ≠ marker r) →
        (∀ (r : Fin (N*L)) (i : Fin (N-1)) (j : Fin (rows*cols)), p ≠ T06.Nodes.dest r i (rows*cols) j) →
        (∀ (r : Fin (N*L)) (v : Coordinate rows cols), p ≠ output r (offset v)) →
        f.mem.cell p = init.cell p)) ∧
    CanCompleteFromEveryPrefix l init ∧ Completes l init :=
  ⟨fun r i => k20_emitted_general r i rows cols,
   fun _ _ run r => whole_grid_ordered_admission hn r run order,
   whole_grid_implements_s7 x value finite localExact nodeExact composed valid⟩

end

#axiomsClean k20_emitted_general
/--
info: Trust assumptions used by k20_emitted_general:
  none
-/
#guard_msgs in
#print_trust_assumptions k20_emitted_general

#axiomsClean k20_suffix_s7
/--
info: Trust assumptions used by k20_suffix_s7:
  same_rank_stream_join_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions k20_suffix_s7

end VeriTile.Bench.T08.K20Suffix
