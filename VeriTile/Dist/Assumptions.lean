import Lean

namespace VeriTile.Dist

/-- Signed (#56). Owner: S5.3. The two classes of named trust assumptions. -/
inductive TrustAssumptionClass where
  | semanticSource
  | translationCorrectness
  deriving DecidableEq, Repr

/-- Signed (#56). Owner: S5.3. Metadata attached to a proposition used as an
explicit trust premise. The statement does not carry a proof. -/
structure TrustAssumption where
  name : Lean.Name
  statement : Prop
  sourceOrRationale : String
  affectedKernels : List String
  assumptionClass : TrustAssumptionClass

open Lean

namespace Assumption

/- Opaque propositions reserve the names until the source and trace
semantics can state each guarantee in the main target. Proofs that cite
an entry must supply it as a hypothesis. -/

/-- A1. Opaque pending the scoped primitive semantics for undocumented vocabulary. -/
opaque undocumented_scope_order_vocabulary : Prop

/-- A2. Opaque pending the call-to-event interpretation for release updates by notify. -/
opaque notify_atomic_release : Prop

/-- A3. Opaque pending the trace interpretation of empty-body spin loops. -/
opaque spin_wait_one_blocking_event : Prop

/-- A4. Opaque pending the two-argument TileScale group-barrier interpretation. -/
opaque sync_threads_group_barrier : Prop

/-- A5. Opaque pending happens-before for the documented TileScale barrier cases. -/
opaque tilescale_barrier_orders_memory : Prop

/-- A6. Opaque pending translation of the DeepEP v1 wait calls and their modes. -/
opaque deepep_v1_wait_scope_order : Prop

/-- A7. Opaque pending the interpretation of the selected DeepEP v1 volatile loads. -/
opaque deepep_v1_volatile_load_relaxed : Prop

/-- A8. Opaque pending the trace predicate selecting the accessing and resident devices. -/
opaque p2p_native_atomic_supported : Prop

/-- A9. Opaque pending the trace and happens-before interpretation of the grid barrier. -/
opaque grid_barrier_cooperative_sync : Prop

/-- A10. Opaque pending the call-to-event interpretation of the v1 port. -/
opaque deepep_v1_calls_read_by_main_rows : Prop

/-- S3.1 N5′, narrowed by #82 (S3). Opaque: the reading of the pinned sources
that its registry entry states remains trusted. -/
opaque documented_atomic_update_lowering : Prop

/-- A11. The `cta` scope of DeepEP v1's intranode TileScale port denotes one CUDA thread block. -/
opaque deepep_v1_cta_scope_is_block : Prop

/-- A12. T05's ordinary current stream orders the local copy engine, K11 and K10. -/
opaque t05_current_stream_order : Prop

/-- A13, the Q8(a) reading of M2 for launches with one agent per CTA. -/
opaque triton_cta_single_barrier_participant : Prop

end Assumption

namespace TrustAssumptions

private def semantic (name : Name) (statement : Prop) (source : String)
    (affected : List String) : TrustAssumption where
  name := name
  statement := statement
  sourceOrRationale := source
  affectedKernels := affected
  assumptionClass := .semanticSource

def undocumented_scope_order_vocabulary : TrustAssumption :=
  semantic `undocumented_scope_order_vocabulary
    Assumption.undocumented_scope_order_vocabulary
    "PrimitiveSources.md §7 A1"
    ["Triton-distributed reduce_scatter.py", "Triton-distributed allgather_gemm.py",
      "Triton-distributed common_ops.py", "Triton-distributed gemm_reduce_scatter.py",
      "Triton-distributed tutorial 08", "TileScale example_allgather_gemm_overlapped.py",
      "TileScale example_allgather_gemm_specialized.py", "TileScale example_gemm_ar_specialized.py",
      "TileScale example_gemm_rs_overlapped.py", "K-M D2", "K-M D3", "K-M D4", "K-M D5", "K-M D6"]

def notify_atomic_release : TrustAssumption :=
  semantic `notify_atomic_release Assumption.notify_atomic_release
    "PrimitiveSources.md §7 A2"
    ["Triton-distributed tutorial 01", "Triton-distributed tutorial 08",
      "Triton-distributed gemm_reduce_scatter.py"]

def spin_wait_one_blocking_event : TrustAssumption :=
  semantic `spin_wait_one_blocking_event Assumption.spin_wait_one_blocking_event
    "PrimitiveSources.md §7 A3"
    ["K11", "K15", "K16"]

def sync_threads_group_barrier : TrustAssumption :=
  semantic `sync_threads_group_barrier Assumption.sync_threads_group_barrier
    "PrimitiveSources.md §7 A4"
    ["K25", "K26", "K28"]

def tilescale_barrier_orders_memory : TrustAssumption :=
  semantic `tilescale_barrier_orders_memory Assumption.tilescale_barrier_orders_memory
    "PrimitiveSources.md §7 A5"
    ["K23", "K25", "K26", "K28"]

def deepep_v1_wait_scope_order : TrustAssumption :=
  semantic `deepep_v1_wait_scope_order Assumption.deepep_v1_wait_scope_order
    "PrimitiveSources.md §7 A6"
    ["K25", "K26", "K28"]

def deepep_v1_volatile_load_relaxed : TrustAssumption :=
  semantic `deepep_v1_volatile_load_relaxed Assumption.deepep_v1_volatile_load_relaxed
    "PrimitiveSources.md §7 A7"
    ["K25", "K26"]

def p2p_native_atomic_supported : TrustAssumption :=
  semantic `p2p_native_atomic_supported Assumption.p2p_native_atomic_supported
    "PrimitiveSources.md §7 A8. cudaDevP2PAttrNativeAtomicSupported is a platform condition, a property of the machine of a run, kept in the semantic-source class."
    ["K1", "K11", "K15", "K16", "K25", "K26", "K28"]

def grid_barrier_cooperative_sync : TrustAssumption :=
  semantic `grid_barrier_cooperative_sync Assumption.grid_barrier_cooperative_sync
    "PrimitiveSources.md §7 A9"
    ["D2 all_to_all_v_2d_kernel", "D2 all_to_all_v_2d_kernel_v2",
      "D3 all_to_all_v_2d_inter_node_kernel", "D4 reduce_topk_reduce_scatter_a2a_intra_node_kernel",
      "D5 reduce_topk_allreduce_kernel", "D6 _copy_and_reset_and_barrier_all_kernel"]

def deepep_v1_calls_read_by_main_rows : TrustAssumption :=
  semantic `deepep_v1_calls_read_by_main_rows Assumption.deepep_v1_calls_read_by_main_rows
    "PrimitiveSources.md §7 A10"
    ["K23", "K24", "K25", "K26", "K27", "K28"]

def deepep_v1_cta_scope_is_block : TrustAssumption :=
  semantic `deepep_v1_cta_scope_is_block Assumption.deepep_v1_cta_scope_is_block
    "PrimitiveSources.md §7 A11; TileScale 9ba8a605, examples/distributed/deepseek_deepep/intranode only."
    ["K28"]

def t05_current_stream_order : TrustAssumption :=
  semantic `t05_current_stream_order Assumption.t05_current_stream_order
    "PrimitiveSources.md §7 A12; Triton-distributed 7908e4ea, ordinary current stream."
    ["K10", "K11"]

def documented_atomic_update_lowering : TrustAssumption where
  name := `documented_atomic_update_lowering
  statement := Assumption.documented_atomic_update_lowering
  sourceOrRationale :=
    "S3.1 N5′, narrowed by #82 (S3: #696, PR #754). The front end proves that every " ++
    "`AccessValue.update` payload is `AtomicOp.toValue op` with `op` in the closed " ++
    "`AtomicOp` table, and that `AtomicOp.apply` agrees with the upstream `stepStmt` " ++
    "atomic add on one lane. What remains trusted is a reading of the pinned sources: " ++
    "(1) the `AtomicOp` table and `AtomicOp.apply` match the pinned documentation of each " ++
    "source atomic they model (TR-CORE `v3.5.1` E-TR1 for `tl.atomic_add`, whose operand " ++
    "is first cast to the pointer's element type as `semantic.py` line 1329 casts it, " ++
    "E-TR2; TD-API/TD-LEC at `7908e4e` for `language_extra` `atomic_add`, with the " ++
    "old-value return under A1(b)); and (2) the front end attaches the `SiteEvent.atomic` " ++
    "tag only to those documented atomic forms, which holds by construction and per-form " ++
    "regression tests, not by a theorem. A plain load, computation and store never " ++
    "becomes one atomic event."
  affectedKernels := []
  assumptionClass := .translationCorrectness

def triton_cta_single_barrier_participant : TrustAssumption :=
  semantic `triton_cta_single_barrier_participant Assumption.triton_cta_single_barrier_participant
    ("TritonDistSubset.md M2, reading Q8(a) of #82. When the whole CTA is one agent, " ++
      "the CTA is the single participant of Counter.phase c 0 for __syncthreads. " ++
      "Races between threads inside the CTA are not visible at this granularity. " ++
      "A CTA with thread programs cannot also use this CTA-level barrier.")
    ["K1", "Triton-distributed tutorial 01"]

/-- The built-in registry entries, pairing each statement and its metadata. -/
def builtinTrustAssumptionDeclarations : Array (Name × Name) :=
  #[(``Assumption.undocumented_scope_order_vocabulary, ``undocumented_scope_order_vocabulary),
      (``Assumption.notify_atomic_release, ``notify_atomic_release),
      (``Assumption.spin_wait_one_blocking_event, ``spin_wait_one_blocking_event),
      (``Assumption.sync_threads_group_barrier, ``sync_threads_group_barrier),
      (``Assumption.tilescale_barrier_orders_memory, ``tilescale_barrier_orders_memory),
      (``Assumption.deepep_v1_wait_scope_order, ``deepep_v1_wait_scope_order),
      (``Assumption.deepep_v1_volatile_load_relaxed, ``deepep_v1_volatile_load_relaxed),
      (``Assumption.p2p_native_atomic_supported, ``p2p_native_atomic_supported),
      (``Assumption.grid_barrier_cooperative_sync, ``grid_barrier_cooperative_sync),
      (``Assumption.deepep_v1_calls_read_by_main_rows, ``deepep_v1_calls_read_by_main_rows),
      (``Assumption.deepep_v1_cta_scope_is_block, ``deepep_v1_cta_scope_is_block),
      (``Assumption.t05_current_stream_order, ``t05_current_stream_order),
      (``Assumption.documented_atomic_update_lowering, ``documented_atomic_update_lowering),
      (``Assumption.triton_cta_single_barrier_participant, ``triton_cta_single_barrier_participant)]

end TrustAssumptions
end VeriTile.Dist
