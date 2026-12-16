import Mathlib.Data.Nat.Pairing
import VeriTile.Dist.Event.Transfer
import VeriTile.Dist.Frontend.TritonDist.DL
import VeriTile.Dist.Frontend.TritonDist.Shmem
import VeriTile.Dist.Frontend.TritonDist.LanguageExtra

/-! Instantiation table for PrimitiveSources.md §5. Each row identifies the
source section as well as the spelling (for example, three modules export a
different `wait_eq`). Operands below are physical cells and previously
evaluated source arguments. Address evaluation, launch admission, machine
steps, and proofs under the named assumptions live in their respective layers. -/

namespace VeriTile.Dist.Primitive
open Frontend.TritonDist

inductive Pattern where
  | a | b | c | none
  deriving BEq, Repr, Inhabited

/-- Which mode the source reading admits. `cuda` uses validated frontend
operands: a plain fallback or the scope and order of an admitted CUDA operation.
A W1/W2 row always resolves to plain, even if passed stronger arguments. -/
inductive Ordering where
  | plain | cuda | shmemRelease | shmemAcquire
  deriving BEq, Repr

inductive CudaMode where
  | plain | atomic (scope : Scope) (order : MemOrder)

def Ordering.mode (policy : Ordering) (cuda : CudaMode) : Mode :=
  match policy, cuda with
  | .plain, _ | .cuda, .plain => .plain
  | .cuda, .atomic scope order => .atomic scope order
  | .shmemRelease, _ => .shmem .release
  | .shmemAcquire, _ => .shmem .acquire

/-- A transfer's *own* completion. W5 explicitly has no completion. A
collective copies into the caller's local destination before returning. -/
inductive Copy where
  | put (nbi : Bool) | get (nbi : Bool) | signal (nbi : Bool)
  | uncompleted (nbi : Bool) | collective | localWait
  deriving BEq, Repr

inductive Rendezvous where
  | cta | shmemBarrier | shmemSync | grid | blockRelease | blockSync
  deriving BEq, Repr

/-- Source-reading recipes. `body` requires the concrete callee expansion
(W4), `unspecified` withholds a protocol omitted by the documentation, and
`unavailable` rejects the binding at the pin. Each retains its documented
pattern, including when it cannot generate a standalone event. -/
inductive Recipe where
  | pureValue | unmodeled | unscopedAtomic
  | access (kind : AccessKind) (ordering : Ordering)
  | copyCells | fence (ordering : Ordering)
  | dlWait | dlNotify | compareExchange
  | wait (cmp : Option Cmp) (ordering : Ordering)
  | signal (op : Option SignalOp) (ordering : Ordering)
  | replicaSignal (op : SignalOp)
  | rendezvous (kind : Rendezvous) | quiet
  | transfer (kind : Copy)
  /-- W4 follows the actual body. These are its relevant callees at the
  pinned source, not an unconditional event list or an order between calls. -/
  | body (callees : List String)
  | unspecified | unavailable

/-- The counter helpers in the source include plain loads/stores. Keeping
pattern separate from the generated event preserves the W1/W2 reading. -/
inductive Participants where
  | individual | block | warp
  deriving BEq

structure Row where
  sectionId : Nat
  sourceName : String
  pattern : Pattern
  recipe : Recipe
  participants : Participants

/-- A source call can issue more than one event. A transfer finishing after
return has only its initiation here. A barrier also records the caller’s
obligation concerning earlier transfers under M6. `barrier` has distinct
arrival and return steps. `wordWait` keeps the D6 reading and each separate
word observation, so neither an atomic group nor a fixed traversal order
is imposed on a multiword wait. -/
inductive Instance where
  | events (steps : List Event)
  /-- The wait and write fire as a single A3 group. -/
  | group (head : Event) (tail : List Event)
  /-- Each lane has its own sequence; there is no specified inter-lane order. -/
  | lanes (operations : List (List Event))
  | barrier (arrive resume : Event) (coverEarlierTransfers : Bool)
  | quiet (issuer : Agent) (guard : Event)
  | wordWait (wait : DL.Wait) (reading : DL.WaitReading)
  | transfer (plan : Shmem.TransferPlan)
  /-- The source states atomicity but gives no enclosing scope (W6). A consumer
  may use only a conclusion valid at every scope. -/
  | unscopedAtomic (cells : List Addr)
  | sourceBody (sectionId : Nat) (name : String) (callees : List String)
  | unspecified (sectionId : Nat) (name : String)
  | unavailable (sectionId : Nat) (name : String)

/-- Operands after evaluating and validating a call at the source. The
addresses are in lane/replica order. Callers supply masks and choose the
admitted A1/A7/A11 reading at the source site before instantiation. `epoch`
is one-based; `count` is the participating roster size or the wait width. -/
structure Args where
  issuer : Agent
  cells : List Addr
  src : List Addr
  dst : List Addr
  word : Addr
  value : Nat := 0
  targetRank : Rank := 0
  cuda : CudaMode := .plain
  cmp : Cmp := .eq
  signalOp : SignalOp := .set
  scope : Scope := .gpu
  order : MemOrder := .acquire
  notifyScope : DL.NotifyScope := .intraNode
  symmetric : VeriTile.Triton.RegionName → Bool := fun _ => Bool.false
  reading : DL.WaitReading := .eq
  key : Nat := 0
  epoch : Nat := 1
  count : Nat := 1
  /-- For quiet, the delivered counter target derived from earlier calls whose
  completion actually bumps that counter, including local-wait TMA copies. Signal-bound completions are covered
  separately by the occurrence condition. -/
  deliveredTarget : Nat := 0
  /-- Present only for the strong CAS polling-loop form under A3. -/
  casReplacement : Option Nat := none
  /-- A9 only applies to a cooperative invocation of the grid barrier wrapper. -/
  cooperative : Bool := Bool.false
  /-- E-NV16: every member of the named block or warp reaches this call
  with the same arguments. Obtained from launch/control-flow validation. -/
  uniformCollective : Bool := Bool.false

/-- Quiet must cover every outstanding transfer issued before this call, including
signalling puts. Checking a scalar delivered counter alone cannot establish
this occurrence-wise condition (M6, E-NV2). -/
def QuietReturns {Op : Type} (issuer : Agent) (earlier : List (Agent × Op))
    (completed : Op → Prop) : Prop :=
  ∀ op, (issuer, op) ∈ earlier → completed op

private def instantiateCopy (kind : Copy) (x : Args) : Option Instance := do
  guard (x.src.length = x.dst.length)
  let delivered := some ⟨Counter.delivered x.issuer, SignalOp.add, 1, Mode.shmem .release⟩
  let bound : Bump := ⟨.word x.word, x.signalOp, x.value, .shmem .release⟩
  let (nbi, complete, inCall) := match kind with
    | .put nbi => (nbi, delivered, Bool.false)
    | .get nbi => (nbi, delivered, !nbi)
    | .signal nbi => (nbi, some bound, Bool.false)
    | .uncompleted nbi => (nbi, none, Bool.false)
    | .collective => (Bool.false, delivered, Bool.true)
    | .localWait => (Bool.true, some ⟨.delivered x.issuer, .add, 1, .plain⟩, Bool.false)
  return .transfer ⟨x.issuer, ⟨x.src, x.dst, nbi, complete⟩, inCall⟩

private def instantiateRound (kind : Rendezvous) (x : Args) : Option Instance := do
  guard (0 < x.epoch ∧ 0 < x.count)
  let n := x.epoch * x.count
  let mk := fun counter arrival resume =>
    Instance.barrier (.bump ⟨counter, .add, 1, arrival⟩) (.wait counter .ge n resume)
      (kind == .shmemBarrier)
  match kind with
  | .cta =>
    let c ← x.issuer.cta?
    return mk (.phase c 0) (.atomic .cta .release) (.atomic .cta .acquire)
  | .shmemBarrier | .shmemSync =>
    let b : Shmem.Barrier := ⟨x.issuer, ⟨x.key, x.epoch⟩, x.count⟩
    return mk b.counter (.shmem .release) (.shmem .acquire)
  | .grid =>
    -- The W4 noncooperative fallback needs its source body and has no standalone instance.
    guard x.cooperative
    -- An A9 grid never joins the same launch ordinal on another rank.
    return mk (.rendezvous (4 * Nat.pair x.issuer.rankOf x.key)) (.atomic .gpu .release) (.atomic .gpu .acquire)
  | .blockRelease => return mk (.rendezvous (4 * x.key + 2)) (.atomic .sys .release) .plain
  | .blockSync => return mk (.rendezvous (4 * x.key + 2)) .plain .plain

private def instantiateResolved (r : Row) (x : Args) : Option Instance :=
  match r.recipe with
  | .pureValue => some (.events [])
  | .unmodeled => some (.unspecified r.sectionId r.sourceName)
  | .unscopedAtomic => some (.unscopedAtomic x.cells)
  | .access .update .cuda => do
    let .atomic scope order := x.cuda | none
    return .lanes (x.cells.map fun p => [.access .update p (.atomic scope order)])
  | .access k policy => some (.lanes (x.cells.map (fun p => [.access k p (policy.mode x.cuda)])))
  | .copyCells => do
    guard (x.src.length = x.dst.length)
    return .lanes ((x.src.zip x.dst).map (fun (src,dst) =>
      [.access .load src .plain, .access .store dst .plain]))
  | .fence policy => some (.events [.fence (policy.mode x.cuda)])
  | .dlWait => some (.wordWait ⟨x.word, x.count, x.value, x.scope, x.order⟩ x.reading)
  | .dlNotify => (DL.notify x.symmetric x.word x.targetRank x.value x.notifyScope x.signalOp).map
      (fun e => .events [e])
  | .wait op policy => some (.events [.wait (.word x.word) (op.getD x.cmp) x.value (policy.mode x.cuda)])
  | .signal op policy => some (.events [.bump ⟨.word x.word, op.getD x.signalOp, x.value, policy.mode x.cuda⟩])
  | .replicaSignal op => some (.lanes (x.cells.map (fun p => [.bump ⟨.word p, op, x.value, .plain⟩])))
  | .quiet => some (.quiet x.issuer (.wait (.delivered x.issuer) .ge x.deliveredTarget (.shmem .acquire)))
  | .compareExchange => do
    let .atomic scope order := x.cuda | none
    let mode := Mode.atomic scope order
    match x.casReplacement with
    | none => some (.lanes (x.cells.map (fun p => [.access .update p mode])))
    | some v =>
      let readMode := Mode.atomic scope (if order.acquires then .acquire else .relaxed)
      let writeMode := Mode.atomic scope (if order.releases then .release else .relaxed)
      some (.group (.wait (.word x.word) .eq x.value readMode)
        [.bump ⟨.word x.word, .set, v, writeMode⟩])
  | .rendezvous kind => instantiateRound kind x
  | .transfer kind => instantiateCopy kind x
  | .body callees => some (.sourceBody r.sectionId r.sourceName callees)
  | .unspecified => some (.unspecified r.sectionId r.sourceName)
  | .unavailable => some (.unavailable r.sectionId r.sourceName)


/-- Instantiate one documented row using the signed event constructors.
For a W4 row the caller must lower its real body; it receives no extra event
or synchronization edge from this table. -/
def Row.instantiate (r : Row) (x : Args) : Option Instance := do
  match r.participants, x.issuer with
  | .individual, _ => pure ()
  | .block, .cta _ | .warp, .group .. => guard x.uniformCollective
  | _, _ => none
  instantiateResolved r x

/-- The ordinary CTA barrier uses phase object 0. A4 named barriers retain
their actual source IDs. Choose the warp objects above all those IDs for
this launch, so two warps never share a counter with each other or A4/D8. -/
def warpPhaseId (named : List Nat) (warp : Nat) := named.foldr max 0 + 1 + warp

theorem warpPhaseId_ne_named {id : Nat} (h : id ∈ named) (warp : Nat) :
    warpPhaseId named warp ≠ id := by
  have bound : id ≤ named.foldr max 0 := by
    induction named with
    | nil => contradiction
    | cons first rest ih =>
      rcases List.mem_cons.mp h with rfl | mem
      · exact Nat.le_max_left ..
      · exact (ih mem).trans (Nat.le_max_right ..)
  unfold warpPhaseId
  omega

theorem warpPhaseId_ne_cta (named : List Nat) (warp : Nat) : warpPhaseId named warp ≠ 0 := by
  unfold warpPhaseId
  omega

theorem warpPhaseId_injective (named : List Nat) : Function.Injective (warpPhaseId named) := by
  intro w v eq
  unfold warpPhaseId at eq
  omega

/-- Signed (#1362, owner list 9 of 2026-12-12); owner decision Q1 (a) on #89, 2026-12-09. The phase object of the
whole-block barrier `T.sync_threads()`: one above the phase objects of the launch's
`warps` warps, which `warpPhaseId named w` gives for `w < warps`. -/
def blockPhaseId (named : List Nat) (warps : Nat) : Nat := named.foldr max 0 + 1 + warps

/-- Signed (#1362, owner list 9 of 2026-12-12). The block barrier is not the CTA barrier object 0. -/
theorem blockPhaseId_ne_cta (named : List Nat) (warps : Nat) : blockPhaseId named warps ≠ 0 := by
  unfold blockPhaseId
  omega

/-- Signed (#1362, owner list 9 of 2026-12-12). The block barrier is no named barrier of the launch. -/
theorem blockPhaseId_ne_named {named : List Nat} {id : Nat} (h : id ∈ named) (warps : Nat) :
    blockPhaseId named warps ≠ id :=
  warpPhaseId_ne_named h warps

/-- Signed (#1362, owner list 9 of 2026-12-12). The block barrier is no warp barrier of the launch's warps; the
premise `w < warps` is the one Q1 (a) accepts. -/
theorem blockPhaseId_ne_warpPhaseId (named : List Nat) {warps w : Nat} (h : w < warps) :
    blockPhaseId named warps ≠ warpPhaseId named w := by
  unfold blockPhaseId warpPhaseId
  omega

private def phaseRound (cta : Cta) (id epoch n : Nat) : Instance :=
  let counter := Counter.phase cta id
  .barrier (.bump ⟨counter, .add, 1, .atomic .cta .release⟩)
    (.wait counter .ge (epoch * n) (.atomic .cta .acquire)) Bool.false

/-- PrimitiveSources.md §7 A4 and A5(b), the two-argument TileScale
`sync_threads(id,count)` form. The roster records the actual participants
for this CTA and ID throughout its invocation; a mismatch rejects the form. -/
def tileNamedBarrier (cta : Cta) (id count epoch : Nat) (roster : List Agent)
    (actor : Agent) : Option Instance := do
  guard (0 < count ∧ 0 < epoch ∧ count = roster.length ∧ roster.Nodup ∧ actor ∈ roster)
  guard (roster.all (fun a => match a with | .thread c .. => c == cta | _ => Bool.false))
  return phaseRound cta id epoch count

/-- PrimitiveSources.md §7 A5(c), the no-mask TileScale warp rendezvous.
The launch supplies the complete list of named phase IDs for this CTA and the
physical warp width. The thread identifies both its own CTA and warp. -/
def tileWarpBarrier (named : List Nat) (actor : Agent) (mask : Option Nat)
    (epoch width : Nat) : Option Instance := do
  let .thread c group _ := actor | none
  guard (mask.isNone && (epoch > 0) && (width > 0))
  return phaseRound c (warpPhaseId named group) epoch width

namespace Rows.DL

/-- PrimitiveSources.md §5.1, row `wait`. -/
def «wait» : Row := ⟨1, "wait", .b, .dlWait, .individual⟩

/-- PrimitiveSources.md §5.1, row `consume_token`. -/
def «consume_token» : Row := ⟨1, "consume_token", .none, .pureValue, .individual⟩

/-- PrimitiveSources.md §5.1, row `rank`. -/
def «rank» : Row := ⟨1, "rank", .none, .pureValue, .individual⟩

/-- PrimitiveSources.md §5.1, row `num_ranks`. -/
def «num_ranks» : Row := ⟨1, "num_ranks", .none, .pureValue, .individual⟩

/-- PrimitiveSources.md §5.1, row `symm_at`. -/
def «symm_at» : Row := ⟨1, "symm_at", .none, .pureValue, .individual⟩

/-- PrimitiveSources.md §5.1, row `notify`. -/
def «notify» : Row := ⟨1, "notify", .b, .dlNotify, .individual⟩

/-- PrimitiveSources.md §5.1, row `simt_exec_region`. -/
def «simt_exec_region» : Row := ⟨1, "simt_exec_region", .none, .pureValue, .individual⟩

/-- PrimitiveSources.md §5.1, row `extract`. -/
def «extract» : Row := ⟨1, "extract", .none, .pureValue, .individual⟩

/-- PrimitiveSources.md §5.1, row `insert`. -/
def «insert» : Row := ⟨1, "insert", .none, .pureValue, .individual⟩

/-- PrimitiveSources.md §5.1, row `vector`. -/
def «vector» : Row := ⟨1, "vector", .none, .pureValue, .individual⟩

/-- PrimitiveSources.md §5.1, row `make_vector`. -/
def «make_vector» : Row := ⟨1, "make_vector", .none, .pureValue, .individual⟩

/-- PrimitiveSources.md §5.1, row `zeros_vector`. -/
def «zeros_vector» : Row := ⟨1, "zeros_vector", .none, .pureValue, .individual⟩

/-- PrimitiveSources.md §5.1, row `ld_vector`. -/
def «ld_vector» : Row := ⟨1, "ld_vector", .a, .access .load .cuda, .individual⟩

/-- PrimitiveSources.md §5.1, row `st_vector`. -/
def «st_vector» : Row := ⟨1, "st_vector", .a, .access .store .cuda, .individual⟩

/-- PrimitiveSources.md §5.1, row `SMEM_GENERIC_POINTER_ADDR_SPACE`. -/
def «SMEM_GENERIC_POINTER_ADDR_SPACE» : Row := ⟨1, "SMEM_GENERIC_POINTER_ADDR_SPACE", .none, .pureValue, .individual⟩

/-- PrimitiveSources.md §5.1, row `SharedMemoryDesc`. -/
def «SharedMemoryDesc» : Row := ⟨1, "SharedMemoryDesc", .none, .pureValue, .individual⟩

/-- PrimitiveSources.md §5.1, row `allocate_smem`. -/
def «allocate_smem» : Row := ⟨1, "allocate_smem", .none, .pureValue, .individual⟩

/-- PrimitiveSources.md §5.1, row `smem_index`. -/
def «smem_index» : Row := ⟨1, "smem_index", .none, .pureValue, .individual⟩

/-- PrimitiveSources.md §5.1, row `smem_load`. -/
def «smem_load» : Row := ⟨1, "smem_load", .a, .access .load .plain, .individual⟩

/-- PrimitiveSources.md §5.1, row `smem_store`. -/
def «smem_store» : Row := ⟨1, "smem_store", .a, .access .store .plain, .individual⟩

/-- PrimitiveSources.md §5.1, row `smem_get_ptr`. -/
def «smem_get_ptr» : Row := ⟨1, "smem_get_ptr", .none, .pureValue, .individual⟩

/-- PrimitiveSources.md §5.1, row `get_smem_shared_address_u32`. -/
def «get_smem_shared_address_u32» : Row := ⟨1, "get_smem_shared_address_u32", .none, .pureValue, .individual⟩

/-- PrimitiveSources.md §5.1, row `smem_dealloc`. -/
def «smem_dealloc» : Row := ⟨1, "smem_dealloc", .none, .pureValue, .individual⟩

/-- PrimitiveSources.md §5.1, row `tma`. -/
def «tma» : Row := ⟨1, "tma", .none, .pureValue, .individual⟩

/-- PrimitiveSources.md §5.1, row `extern_call`. -/
def «extern_call» : Row := ⟨1, "extern_call", .none, .unmodeled, .individual⟩

def rows : List Row :=
  [«wait», «consume_token», «rank», «num_ranks», «symm_at»,
   «notify», «simt_exec_region», «extract», «insert», «vector»,
   «make_vector», «zeros_vector», «ld_vector», «st_vector», «SMEM_GENERIC_POINTER_ADDR_SPACE»,
   «SharedMemoryDesc», «allocate_smem», «smem_index», «smem_load», «smem_store»,
   «smem_get_ptr», «get_smem_shared_address_u32», «smem_dealloc», «tma», «extern_call»]

end Rows.DL

namespace Rows.TMA

/-- PrimitiveSources.md §5.2, row `create_tmap_2d`. -/
def «create_tmap_2d» : Row := ⟨2, "create_tmap_2d", .a,
  .body ["get_smem_shared_address_u32", "_tensormap_build_publish_2d"], .individual⟩

/-- PrimitiveSources.md §5.2, row `tmap_update_address`. -/
def «tmap_update_address» : Row := ⟨2, "tmap_update_address", .a,
  .body ["get_smem_shared_address_u32", "tid", "__syncthreads", "cvta_global_to_generic_u64", "tensormap_replace_global_address", "tensormap_cp_fenceproxy", "fence_proxy_tensormap_acquire"], .individual⟩

/-- PrimitiveSources.md §5.2, row `PipelineState`. -/
def «PipelineState» : Row := ⟨2, "PipelineState", .none, .pureValue, .individual⟩

/-- PrimitiveSources.md §5.2, row `TmaPipeline`. -/
def «TmaPipeline» : Row := ⟨2, "TmaPipeline", .c,
  .body ["mbarrier_wait_parity", "smem_get_ptr", "mbarrier_expect_tx", "tma_load_2d", "smem_index", "tma_store_2d", "cp_async_bulk_commit_group", "mbarrier_arrive", "mbarrier_init", "mbarrier_invalidate"], .individual⟩

/-- PrimitiveSources.md §5.2, row `store_and_wait`. -/
def «store_and_wait» : Row := ⟨2, "store_and_wait", .c,
  .body ["tma_store_2d", "cp_async_bulk_commit_group", "cp_async_bulk_wait_group", "smem_get_ptr"], .individual⟩

def rows : List Row :=
  [«create_tmap_2d», «tmap_update_address», «PipelineState», «TmaPipeline», «store_and_wait»]

end Rows.TMA

namespace Rows.Shmem

/-- PrimitiveSources.md §5.3, row `set_rocshmem_ctx`. -/
def «set_rocshmem_ctx» : Row := ⟨3, "set_rocshmem_ctx", .none, .unavailable, .individual⟩

/-- PrimitiveSources.md §5.3, row `my_pe`. -/
def «my_pe» : Row := ⟨3, "my_pe", .none, .pureValue, .individual⟩

/-- PrimitiveSources.md §5.3, row `n_pes`. -/
def «n_pes» : Row := ⟨3, "n_pes", .none, .pureValue, .individual⟩

/-- PrimitiveSources.md §5.3, row `team_my_pe`. -/
def «team_my_pe» : Row := ⟨3, "team_my_pe", .none, .pureValue, .individual⟩

/-- PrimitiveSources.md §5.3, row `team_n_pes`. -/
def «team_n_pes» : Row := ⟨3, "team_n_pes", .none, .pureValue, .individual⟩

/-- PrimitiveSources.md §5.3, row `int_p`. -/
def «int_p» : Row := ⟨3, "int_p", .c, .transfer (.put Bool.false), .individual⟩

/-- PrimitiveSources.md §5.3, row `remote_ptr`. -/
def «remote_ptr» : Row := ⟨3, "remote_ptr", .none, .pureValue, .individual⟩

/-- PrimitiveSources.md §5.3, row `remote_mc_ptr`. -/
def «remote_mc_ptr» : Row := ⟨3, "remote_mc_ptr", .none, .pureValue, .individual⟩

/-- PrimitiveSources.md §5.3, row `barrier_all`. -/
def «barrier_all» : Row := ⟨3, "barrier_all", .b, .rendezvous .shmemBarrier, .individual⟩

/-- PrimitiveSources.md §5.3, row `barrier_all_vec`. -/
def «barrier_all_vec» : Row := ⟨3, "barrier_all_vec", .b, .unavailable, .individual⟩

/-- PrimitiveSources.md §5.3, row `barrier_all_block`. -/
def «barrier_all_block» : Row := ⟨3, "barrier_all_block", .b, .rendezvous .shmemBarrier, .block⟩

/-- PrimitiveSources.md §5.3, row `barrier_all_warp`. -/
def «barrier_all_warp» : Row := ⟨3, "barrier_all_warp", .b, .rendezvous .shmemBarrier, .warp⟩

/-- PrimitiveSources.md §5.3, row `barrier_all_wave`. -/
def «barrier_all_wave» : Row := ⟨3, "barrier_all_wave", .b, .unavailable, .individual⟩

/-- PrimitiveSources.md §5.3, row `barrier_all_wg`. -/
def «barrier_all_wg» : Row := ⟨3, "barrier_all_wg", .b, .unavailable, .individual⟩

/-- PrimitiveSources.md §5.3, row `barrier`. -/
def «barrier» : Row := ⟨3, "barrier", .b, .rendezvous .shmemBarrier, .individual⟩

/-- PrimitiveSources.md §5.3, row `barrier_vec`. -/
def «barrier_vec» : Row := ⟨3, "barrier_vec", .b, .unavailable, .individual⟩

/-- PrimitiveSources.md §5.3, row `barrier_block`. -/
def «barrier_block» : Row := ⟨3, "barrier_block", .b, .rendezvous .shmemBarrier, .block⟩

/-- PrimitiveSources.md §5.3, row `barrier_warp`. -/
def «barrier_warp» : Row := ⟨3, "barrier_warp", .b, .rendezvous .shmemBarrier, .warp⟩

/-- PrimitiveSources.md §5.3, row `sync_all`. -/
def «sync_all» : Row := ⟨3, "sync_all", .b, .rendezvous .shmemSync, .individual⟩

/-- PrimitiveSources.md §5.3, row `sync_all_block`. -/
def «sync_all_block» : Row := ⟨3, "sync_all_block", .b, .rendezvous .shmemSync, .block⟩

/-- PrimitiveSources.md §5.3, row `sync_all_warp`. -/
def «sync_all_warp» : Row := ⟨3, "sync_all_warp", .b, .rendezvous .shmemSync, .warp⟩

/-- PrimitiveSources.md §5.3, row `sync`. -/
def «sync» : Row := ⟨3, "sync", .b, .rendezvous .shmemSync, .individual⟩

/-- PrimitiveSources.md §5.3, row `team_sync_block`. -/
def «team_sync_block» : Row := ⟨3, "team_sync_block", .b, .rendezvous .shmemSync, .block⟩

/-- PrimitiveSources.md §5.3, row `team_sync_warp`. -/
def «team_sync_warp» : Row := ⟨3, "team_sync_warp", .b, .rendezvous .shmemSync, .warp⟩

/-- PrimitiveSources.md §5.3, row `quiet`. -/
def «quiet» : Row := ⟨3, "quiet", .b, .quiet, .individual⟩

/-- PrimitiveSources.md §5.3, row `quiet_pe`. -/
def «quiet_pe» : Row := ⟨3, "quiet_pe", .b, .unavailable, .individual⟩

/-- PrimitiveSources.md §5.3, row `fence`. -/
def «fence» : Row := ⟨3, "fence", .a, .fence .shmemRelease, .individual⟩

/-- PrimitiveSources.md §5.3, row `getmem_nbi_block`. -/
def «getmem_nbi_block» : Row := ⟨3, "getmem_nbi_block", .c, .transfer (.get Bool.true), .block⟩

/-- PrimitiveSources.md §5.3, row `getmem_block`. -/
def «getmem_block» : Row := ⟨3, "getmem_block", .c, .transfer (.get Bool.false), .block⟩

/-- PrimitiveSources.md §5.3, row `getmem_nbi_warp`. -/
def «getmem_nbi_warp» : Row := ⟨3, "getmem_nbi_warp", .c, .transfer (.get Bool.true), .warp⟩

/-- PrimitiveSources.md §5.3, row `getmem_warp`. -/
def «getmem_warp» : Row := ⟨3, "getmem_warp", .c, .transfer (.get Bool.false), .warp⟩

/-- PrimitiveSources.md §5.3, row `getmem_nbi`. -/
def «getmem_nbi» : Row := ⟨3, "getmem_nbi", .c, .transfer (.get Bool.true), .individual⟩

/-- PrimitiveSources.md §5.3, row `getmem_nbi_wave`. -/
def «getmem_nbi_wave» : Row := ⟨3, "getmem_nbi_wave", .c, .unavailable, .individual⟩

/-- PrimitiveSources.md §5.3, row `getmem_nbi_wg`. -/
def «getmem_nbi_wg» : Row := ⟨3, "getmem_nbi_wg", .c, .unavailable, .individual⟩

/-- PrimitiveSources.md §5.3, row `getmem`. -/
def «getmem» : Row := ⟨3, "getmem", .c, .transfer (.get Bool.false), .individual⟩

/-- PrimitiveSources.md §5.3, row `getmem_wave`. -/
def «getmem_wave» : Row := ⟨3, "getmem_wave", .c, .unavailable, .individual⟩

/-- PrimitiveSources.md §5.3, row `getmem_wg`. -/
def «getmem_wg» : Row := ⟨3, "getmem_wg", .c, .unavailable, .individual⟩

/-- PrimitiveSources.md §5.3, row `putmem_block`. -/
def «putmem_block» : Row := ⟨3, "putmem_block", .c, .transfer (.put Bool.false), .block⟩

/-- PrimitiveSources.md §5.3, row `putmem_nbi_block`. -/
def «putmem_nbi_block» : Row := ⟨3, "putmem_nbi_block", .c, .transfer (.put Bool.true), .block⟩

/-- PrimitiveSources.md §5.3, row `putmem_warp`. -/
def «putmem_warp» : Row := ⟨3, "putmem_warp", .c, .transfer (.put Bool.false), .warp⟩

/-- PrimitiveSources.md §5.3, row `putmem_nbi_warp`. -/
def «putmem_nbi_warp» : Row := ⟨3, "putmem_nbi_warp", .c, .transfer (.put Bool.true), .warp⟩

/-- PrimitiveSources.md §5.3, row `putmem`. -/
def «putmem» : Row := ⟨3, "putmem", .c, .transfer (.put Bool.false), .individual⟩

/-- PrimitiveSources.md §5.3, row `putmem_wave`. -/
def «putmem_wave» : Row := ⟨3, "putmem_wave", .c, .unavailable, .individual⟩

/-- PrimitiveSources.md §5.3, row `putmem_wg`. -/
def «putmem_wg» : Row := ⟨3, "putmem_wg", .c, .unavailable, .individual⟩

/-- PrimitiveSources.md §5.3, row `putmem_nbi`. -/
def «putmem_nbi» : Row := ⟨3, "putmem_nbi", .c, .transfer (.put Bool.true), .individual⟩

/-- PrimitiveSources.md §5.3, row `putmem_nbi_wave`. -/
def «putmem_nbi_wave» : Row := ⟨3, "putmem_nbi_wave", .c, .unavailable, .individual⟩

/-- PrimitiveSources.md §5.3, row `putmem_nbi_wg`. -/
def «putmem_nbi_wg» : Row := ⟨3, "putmem_nbi_wg", .c, .unavailable, .individual⟩

/-- PrimitiveSources.md §5.3, row `putmem_signal_nbi`. -/
def «putmem_signal_nbi» : Row := ⟨3, "putmem_signal_nbi", .c, .transfer (.signal Bool.true), .individual⟩

/-- PrimitiveSources.md §5.3, row `putmem_signal`. -/
def «putmem_signal» : Row := ⟨3, "putmem_signal", .c, .transfer (.signal Bool.false), .individual⟩

/-- PrimitiveSources.md §5.3, row `putmem_signal_nbi_block`. -/
def «putmem_signal_nbi_block» : Row := ⟨3, "putmem_signal_nbi_block", .c, .transfer (.signal Bool.true), .block⟩

/-- PrimitiveSources.md §5.3, row `putmem_signal_block`. -/
def «putmem_signal_block» : Row := ⟨3, "putmem_signal_block", .c, .transfer (.signal Bool.false), .block⟩

/-- PrimitiveSources.md §5.3, row `putmem_signal_nbi_warp`. -/
def «putmem_signal_nbi_warp» : Row := ⟨3, "putmem_signal_nbi_warp", .c, .transfer (.signal Bool.true), .warp⟩

/-- PrimitiveSources.md §5.3, row `putmem_signal_warp`. -/
def «putmem_signal_warp» : Row := ⟨3, "putmem_signal_warp", .c, .transfer (.signal Bool.false), .warp⟩

/-- PrimitiveSources.md §5.3, row `putmem_signal_wave`. -/
def «putmem_signal_wave» : Row := ⟨3, "putmem_signal_wave", .c, .unavailable, .individual⟩

/-- PrimitiveSources.md §5.3, row `putmem_signal_wg`. -/
def «putmem_signal_wg» : Row := ⟨3, "putmem_signal_wg", .c, .unavailable, .individual⟩

/-- PrimitiveSources.md §5.3, row `putmem_signal_nbi_wave`. -/
def «putmem_signal_nbi_wave» : Row := ⟨3, "putmem_signal_nbi_wave", .c, .unavailable, .individual⟩

/-- PrimitiveSources.md §5.3, row `putmem_signal_nbi_wg`. -/
def «putmem_signal_nbi_wg» : Row := ⟨3, "putmem_signal_nbi_wg", .c, .unavailable, .individual⟩

/-- PrimitiveSources.md §5.3, row `signal_op`. -/
def «signal_op» : Row := ⟨3, "signal_op", .b, .signal none .shmemRelease, .individual⟩

/-- PrimitiveSources.md §5.3, row `signal_wait_until`. -/
def «signal_wait_until» : Row := ⟨3, "signal_wait_until", .b, .wait none .shmemAcquire, .individual⟩

/-- PrimitiveSources.md §5.3, row `uint64_wait_until_equals`. -/
def «uint64_wait_until_equals» : Row := ⟨3, "uint64_wait_until_equals", .b, .unavailable, .individual⟩

/-- PrimitiveSources.md §5.3, row `ulong_put_signal`. -/
def «ulong_put_signal» : Row := ⟨3, "ulong_put_signal", .c, .unavailable, .individual⟩

/-- PrimitiveSources.md §5.3, row `broadcastmem`. -/
def «broadcastmem» : Row := ⟨3, "broadcastmem", .c, .unavailable, .individual⟩

/-- PrimitiveSources.md §5.3, row `broadcastmem_warp`. -/
def «broadcastmem_warp» : Row := ⟨3, "broadcastmem_warp", .c, .unavailable, .individual⟩

/-- PrimitiveSources.md §5.3, row `broadcastmem_block`. -/
def «broadcastmem_block» : Row := ⟨3, "broadcastmem_block", .c, .transfer .collective, .block⟩

/-- PrimitiveSources.md §5.3, row `broadcast`. -/
def «broadcast» : Row := ⟨3, "broadcast", .c, .transfer .collective, .individual⟩

/-- PrimitiveSources.md §5.3, row `broadcast_warp`. -/
def «broadcast_warp» : Row := ⟨3, "broadcast_warp", .c, .transfer .collective, .warp⟩

/-- PrimitiveSources.md §5.3, row `broadcast_block`. -/
def «broadcast_block» : Row := ⟨3, "broadcast_block", .c, .transfer .collective, .block⟩

/-- PrimitiveSources.md §5.3, row `fcollectmem`. -/
def «fcollectmem» : Row := ⟨3, "fcollectmem", .c, .unavailable, .individual⟩

/-- PrimitiveSources.md §5.3, row `fcollectmem_warp`. -/
def «fcollectmem_warp» : Row := ⟨3, "fcollectmem_warp", .c, .unavailable, .individual⟩

/-- PrimitiveSources.md §5.3, row `fcollectmem_block`. -/
def «fcollectmem_block» : Row := ⟨3, "fcollectmem_block", .c, .unavailable, .individual⟩

/-- PrimitiveSources.md §5.3, row `fcollect`. -/
def «fcollect» : Row := ⟨3, "fcollect", .c, .transfer .collective, .individual⟩

/-- PrimitiveSources.md §5.3, row `fcollect_warp`. -/
def «fcollect_warp» : Row := ⟨3, "fcollect_warp", .c, .transfer .collective, .warp⟩

/-- PrimitiveSources.md §5.3, row `fcollect_block`. -/
def «fcollect_block» : Row := ⟨3, "fcollect_block", .c, .transfer .collective, .block⟩

/-- PrimitiveSources.md §5.3, row `putmem_rma`. -/
def «putmem_rma» : Row := ⟨3, "putmem_rma", .c, .transfer (.uncompleted Bool.false), .individual⟩

/-- PrimitiveSources.md §5.3, row `putmem_rma_block`. -/
def «putmem_rma_block» : Row := ⟨3, "putmem_rma_block", .c, .transfer (.uncompleted Bool.false), .block⟩

/-- PrimitiveSources.md §5.3, row `putmem_rma_warp`. -/
def «putmem_rma_warp» : Row := ⟨3, "putmem_rma_warp", .c, .transfer (.uncompleted Bool.false), .warp⟩

/-- PrimitiveSources.md §5.3, row `putmem_rma_nbi`. -/
def «putmem_rma_nbi» : Row := ⟨3, "putmem_rma_nbi", .c, .transfer (.uncompleted Bool.true), .individual⟩

/-- PrimitiveSources.md §5.3, row `putmem_rma_nbi_block`. -/
def «putmem_rma_nbi_block» : Row := ⟨3, "putmem_rma_nbi_block", .c, .transfer (.uncompleted Bool.true), .block⟩

/-- PrimitiveSources.md §5.3, row `putmem_rma_nbi_warp`. -/
def «putmem_rma_nbi_warp» : Row := ⟨3, "putmem_rma_nbi_warp", .c, .transfer (.uncompleted Bool.true), .warp⟩

/-- PrimitiveSources.md §5.3, row `putmem_signal_rma`. -/
def «putmem_signal_rma» : Row := ⟨3, "putmem_signal_rma", .c, .transfer (.uncompleted Bool.false), .individual⟩

/-- PrimitiveSources.md §5.3, row `putmem_signal_rma_nbi`. -/
def «putmem_signal_rma_nbi» : Row := ⟨3, "putmem_signal_rma_nbi", .c, .transfer (.uncompleted Bool.true), .individual⟩

/-- PrimitiveSources.md §5.3, row `putmem_signal_rma_warp`. -/
def «putmem_signal_rma_warp» : Row := ⟨3, "putmem_signal_rma_warp", .c, .transfer (.uncompleted Bool.false), .warp⟩

/-- PrimitiveSources.md §5.3, row `putmem_signal_rma_nbi_warp`. -/
def «putmem_signal_rma_nbi_warp» : Row := ⟨3, "putmem_signal_rma_nbi_warp", .c, .transfer (.uncompleted Bool.true), .warp⟩

/-- PrimitiveSources.md §5.3, row `putmem_signal_rma_block`. -/
def «putmem_signal_rma_block» : Row := ⟨3, "putmem_signal_rma_block", .c, .transfer (.uncompleted Bool.false), .block⟩

/-- PrimitiveSources.md §5.3, row `putmem_signal_rma_nbi_block`. -/
def «putmem_signal_rma_nbi_block» : Row := ⟨3, "putmem_signal_rma_nbi_block", .c, .transfer (.uncompleted Bool.true), .block⟩

/-- PrimitiveSources.md §5.3, row `team_translate_pe`. -/
def «team_translate_pe» : Row := ⟨3, "team_translate_pe", .none, .pureValue, .individual⟩

def rows : List Row :=
  [«set_rocshmem_ctx», «my_pe», «n_pes», «team_my_pe», «team_n_pes»,
   «int_p», «remote_ptr», «remote_mc_ptr», «barrier_all», «barrier_all_vec»,
   «barrier_all_block», «barrier_all_warp», «barrier_all_wave», «barrier_all_wg», «barrier»,
   «barrier_vec», «barrier_block», «barrier_warp», «sync_all», «sync_all_block»,
   «sync_all_warp», «sync», «team_sync_block», «team_sync_warp», «quiet»,
   «quiet_pe», «fence», «getmem_nbi_block», «getmem_block», «getmem_nbi_warp»,
   «getmem_warp», «getmem_nbi», «getmem_nbi_wave», «getmem_nbi_wg», «getmem»,
   «getmem_wave», «getmem_wg», «putmem_block», «putmem_nbi_block», «putmem_warp»,
   «putmem_nbi_warp», «putmem», «putmem_wave», «putmem_wg», «putmem_nbi»,
   «putmem_nbi_wave», «putmem_nbi_wg», «putmem_signal_nbi», «putmem_signal», «putmem_signal_nbi_block»,
   «putmem_signal_block», «putmem_signal_nbi_warp», «putmem_signal_warp», «putmem_signal_wave», «putmem_signal_wg»,
   «putmem_signal_nbi_wave», «putmem_signal_nbi_wg», «signal_op», «signal_wait_until», «uint64_wait_until_equals»,
   «ulong_put_signal», «broadcastmem», «broadcastmem_warp», «broadcastmem_block», «broadcast»,
   «broadcast_warp», «broadcast_block», «fcollectmem», «fcollectmem_warp», «fcollectmem_block»,
   «fcollect», «fcollect_warp», «fcollect_block», «putmem_rma», «putmem_rma_block»,
   «putmem_rma_warp», «putmem_rma_nbi», «putmem_rma_nbi_block», «putmem_rma_nbi_warp», «putmem_signal_rma»,
   «putmem_signal_rma_nbi», «putmem_signal_rma_warp», «putmem_signal_rma_nbi_warp», «putmem_signal_rma_block», «putmem_signal_rma_nbi_block»,
   «team_translate_pe»]

end Rows.Shmem

-- External spellings in §5.4 include leading double underscores.
namespace Rows.LanguageExtra
set_option linter.style.nameCheck false

/-- PrimitiveSources.md §5.4, row `tid`. -/
def «tid» : Row := ⟨4, "tid", .none, .pureValue, .individual⟩

/-- PrimitiveSources.md §5.4, row `atomic_cas`. -/
def «atomic_cas» : Row := ⟨4, "atomic_cas", .a, .compareExchange, .individual⟩

/-- PrimitiveSources.md §5.4, row `atomic_add`. -/
def «atomic_add» : Row := ⟨4, "atomic_add", .a, .access .update .cuda, .individual⟩

/-- PrimitiveSources.md §5.4, row `__syncthreads`. -/
def «__syncthreads» : Row := ⟨4, "__syncthreads", .b, .rendezvous .cta, .individual⟩

/-- PrimitiveSources.md §5.4, row `ld`. -/
def «ld» : Row := ⟨4, "ld", .a, .access .load .cuda, .individual⟩

/-- PrimitiveSources.md §5.4, row `st`. -/
def «st» : Row := ⟨4, "st", .a, .access .store .cuda, .individual⟩

/-- PrimitiveSources.md §5.4, row `ld_vector`. -/
def «ld_vector» : Row := ⟨4, "ld_vector", .a, .access .load .cuda, .individual⟩

/-- PrimitiveSources.md §5.4, row `st_vector`. -/
def «st_vector» : Row := ⟨4, "st_vector", .a, .access .store .cuda, .individual⟩

/-- PrimitiveSources.md §5.4, row `pack`. -/
def «pack» : Row := ⟨4, "pack", .none, .pureValue, .individual⟩

/-- PrimitiveSources.md §5.4, row `unpack`. -/
def «unpack» : Row := ⟨4, "unpack", .none, .pureValue, .individual⟩

/-- PrimitiveSources.md §5.4, row `threads_per_warp`. -/
def «threads_per_warp» : Row := ⟨4, "threads_per_warp", .none, .pureValue, .individual⟩

/-- PrimitiveSources.md §5.4, row `num_threads`. -/
def «num_threads» : Row := ⟨4, "num_threads", .none, .pureValue, .individual⟩

/-- PrimitiveSources.md §5.4, row `num_warps`. -/
def «num_warps» : Row := ⟨4, "num_warps", .none, .pureValue, .individual⟩

/-- PrimitiveSources.md §5.4, row `tl_type_to_ptx_suffix`. -/
def «tl_type_to_ptx_suffix» : Row := ⟨4, "tl_type_to_ptx_suffix", .none, .pureValue, .individual⟩

/-- PrimitiveSources.md §5.4, row `__fence`. -/
def «__fence» : Row := ⟨4, "__fence", .a, .fence .plain, .individual⟩

/-- PrimitiveSources.md §5.4, row `tma_sync`. -/
def «tma_sync» : Row := ⟨4, "tma_sync", .b, .unspecified, .individual⟩

/-- PrimitiveSources.md §5.4, row `load_v4_u32`. -/
def «load_v4_u32» : Row := ⟨4, "load_v4_u32", .a, .access .load .plain, .individual⟩

/-- PrimitiveSources.md §5.4, row `load_v4_b32`. -/
def «load_v4_b32» : Row := ⟨4, "load_v4_b32", .a, .access .load .plain, .individual⟩

/-- PrimitiveSources.md §5.4, row `load_v4_s32`. -/
def «load_v4_s32» : Row := ⟨4, "load_v4_s32", .a, .access .load .plain, .individual⟩

/-- PrimitiveSources.md §5.4, row `load_v2_b64`. -/
def «load_v2_b64» : Row := ⟨4, "load_v2_b64", .a, .access .load .plain, .individual⟩

/-- PrimitiveSources.md §5.4, row `st_v4_u32`. -/
def «st_v4_u32» : Row := ⟨4, "st_v4_u32", .a, .access .store .plain, .individual⟩

/-- PrimitiveSources.md §5.4, row `st_v4_b32`. -/
def «st_v4_b32» : Row := ⟨4, "st_v4_b32", .a, .access .store .plain, .individual⟩

/-- PrimitiveSources.md §5.4, row `st_v2_u32`. -/
def «st_v2_u32» : Row := ⟨4, "st_v2_u32", .a, .access .store .plain, .individual⟩

/-- PrimitiveSources.md §5.4, row `multimem_st_b64`. -/
def «multimem_st_b64» : Row := ⟨4, "multimem_st_b64", .a, .access .store .plain, .individual⟩

/-- PrimitiveSources.md §5.4, row `multimem_st_b32`. -/
def «multimem_st_b32» : Row := ⟨4, "multimem_st_b32", .a, .access .store .plain, .individual⟩

/-- PrimitiveSources.md §5.4, row `multimem_st_v2`. -/
def «multimem_st_v2» : Row := ⟨4, "multimem_st_v2", .a, .access .store .plain, .individual⟩

/-- PrimitiveSources.md §5.4, row `multimem_st_v4`. -/
def «multimem_st_v4» : Row := ⟨4, "multimem_st_v4", .a, .access .store .plain, .individual⟩

/-- PrimitiveSources.md §5.4, row `multimem_st_p_b32`. -/
def «multimem_st_p_b32» : Row := ⟨4, "multimem_st_p_b32", .a, .access .store .plain, .individual⟩

/-- PrimitiveSources.md §5.4, row `multimem_ld_reduce_p_v4`. -/
def «multimem_ld_reduce_p_v4» : Row := ⟨4, "multimem_ld_reduce_p_v4", .a, .access .load .plain, .individual⟩

/-- PrimitiveSources.md §5.4, row `multimem_ld_reduce_v4`. -/
def «multimem_ld_reduce_v4» : Row := ⟨4, "multimem_ld_reduce_v4", .a, .access .load .plain, .individual⟩

/-- PrimitiveSources.md §5.4, row `laneid`. -/
def «laneid» : Row := ⟨4, "laneid", .none, .pureValue, .individual⟩

/-- PrimitiveSources.md §5.4, row `ntid`. -/
def «ntid» : Row := ⟨4, "ntid", .none, .pureValue, .individual⟩

/-- PrimitiveSources.md §5.4, row `red_release`. -/
def «red_release» : Row := ⟨4, "red_release", .a, .access .update .plain, .individual⟩

/-- PrimitiveSources.md §5.4, row `arrive_inc`. -/
def «arrive_inc» : Row := ⟨4, "arrive_inc", .b,
  .body ["__syncthreads", "red_release"], .individual⟩

/-- PrimitiveSources.md §5.4, row `arrive_inc_asm`. -/
def «arrive_inc_asm» : Row := ⟨4, "arrive_inc_asm", .a, .access .update .plain, .individual⟩

/-- PrimitiveSources.md §5.4, row `ld_b32`. -/
def «ld_b32» : Row := ⟨4, "ld_b32", .a, .access .load .plain, .individual⟩

/-- PrimitiveSources.md §5.4, row `ld_acquire`. -/
def «ld_acquire» : Row := ⟨4, "ld_acquire", .a, .access .load .plain, .individual⟩

/-- PrimitiveSources.md §5.4, row `st_b32`. -/
def «st_b32» : Row := ⟨4, "st_b32", .a, .access .store .plain, .individual⟩

/-- PrimitiveSources.md §5.4, row `atomic_add_per_warp`. -/
def «atomic_add_per_warp» : Row := ⟨4, "atomic_add_per_warp", .a,
  .body ["laneid", "__shfl_sync_i32", "atomic_add"], .individual⟩

/-- PrimitiveSources.md §5.4, row `wait_eq`. -/
def «wait_eq» : Row := ⟨4, "wait_eq", .b,
  .body ["__syncthreads", "ld_acquire"], .individual⟩

/-- PrimitiveSources.md §5.4, row `__shfl_sync_with_mode_i32`. -/
def «__shfl_sync_with_mode_i32» : Row := ⟨4, "__shfl_sync_with_mode_i32", .none, .pureValue, .individual⟩

/-- PrimitiveSources.md §5.4, row `__shfl_sync_i32`. -/
def «__shfl_sync_i32» : Row := ⟨4, "__shfl_sync_i32", .none, .pureValue, .individual⟩

/-- PrimitiveSources.md §5.4, row `__shfl_up_sync_i32`. -/
def «__shfl_up_sync_i32» : Row := ⟨4, "__shfl_up_sync_i32", .none, .pureValue, .individual⟩

/-- PrimitiveSources.md §5.4, row `__shfl_down_sync_i32`. -/
def «__shfl_down_sync_i32» : Row := ⟨4, "__shfl_down_sync_i32", .none, .pureValue, .individual⟩

/-- PrimitiveSources.md §5.4, row `__shfl_xor_sync_i32`. -/
def «__shfl_xor_sync_i32» : Row := ⟨4, "__shfl_xor_sync_i32", .none, .pureValue, .individual⟩

/-- PrimitiveSources.md §5.4, row `__ballot_sync`. -/
def «__ballot_sync» : Row := ⟨4, "__ballot_sync", .none, .pureValue, .individual⟩

/-- PrimitiveSources.md §5.4, row `globaltimer_lo`. -/
def «globaltimer_lo» : Row := ⟨4, "globaltimer_lo", .none, .pureValue, .individual⟩

/-- PrimitiveSources.md §5.4, row `globaltimer_hi`. -/
def «globaltimer_hi» : Row := ⟨4, "globaltimer_hi", .none, .pureValue, .individual⟩

/-- PrimitiveSources.md §5.4, row `globaltimer`. -/
def «globaltimer» : Row := ⟨4, "globaltimer", .none, .pureValue, .individual⟩

/-- PrimitiveSources.md §5.4, row `smid`. -/
def «smid» : Row := ⟨4, "smid", .none, .pureValue, .individual⟩

/-- PrimitiveSources.md §5.4, row `membar`. -/
def «membar» : Row := ⟨4, "membar", .a, .fence .plain, .individual⟩

/-- PrimitiveSources.md §5.4, row `fence`. -/
def «fence» : Row := ⟨4, "fence", .a, .fence .plain, .individual⟩

/-- PrimitiveSources.md §5.4, row `pack_b32_v2`. -/
def «pack_b32_v2» : Row := ⟨4, "pack_b32_v2", .none, .pureValue, .individual⟩

def rows : List Row :=
  [«tid», «atomic_cas», «atomic_add», «__syncthreads», «ld»,
   «st», «ld_vector», «st_vector», «pack», «unpack»,
   «threads_per_warp», «num_threads», «num_warps», «tl_type_to_ptx_suffix», «__fence»,
   «tma_sync», «load_v4_u32», «load_v4_b32», «load_v4_s32», «load_v2_b64»,
   «st_v4_u32», «st_v4_b32», «st_v2_u32», «multimem_st_b64», «multimem_st_b32»,
   «multimem_st_v2», «multimem_st_v4», «multimem_st_p_b32», «multimem_ld_reduce_p_v4», «multimem_ld_reduce_v4»,
   «laneid», «ntid», «red_release», «arrive_inc», «arrive_inc_asm»,
   «ld_b32», «ld_acquire», «st_b32», «atomic_add_per_warp», «wait_eq»,
   «__shfl_sync_with_mode_i32», «__shfl_sync_i32», «__shfl_up_sync_i32», «__shfl_down_sync_i32», «__shfl_xor_sync_i32»,
   «__ballot_sync», «globaltimer_lo», «globaltimer_hi», «globaltimer», «smid»,
   «membar», «fence», «pack_b32_v2»]

end Rows.LanguageExtra

namespace Rows.TileScale

/-- PrimitiveSources.md §5.5, row `fence_gpu`. -/
def «fence_gpu» : Row := ⟨5, "fence_gpu", .a, .fence .plain, .individual⟩

/-- PrimitiveSources.md §5.5, row `fence_sys`. -/
def «fence_sys» : Row := ⟨5, "fence_sys", .a, .fence .plain, .individual⟩

/-- PrimitiveSources.md §5.5, row `get_rank`. -/
def «get_rank» : Row := ⟨5, "get_rank", .none, .pureValue, .individual⟩

/-- PrimitiveSources.md §5.5, row `get_num_ranks`. -/
def «get_num_ranks» : Row := ⟨5, "get_num_ranks", .none, .pureValue, .individual⟩

/-- PrimitiveSources.md §5.5, row `put_warp`. -/
def «put_warp» : Row := ⟨5, "put_warp", .a, .copyCells, .individual⟩

/-- PrimitiveSources.md §5.5, row `get_warp`. -/
def «get_warp» : Row := ⟨5, "get_warp", .a, .copyCells, .individual⟩

/-- PrimitiveSources.md §5.5, row `put_block`. -/
def «put_block» : Row := ⟨5, "put_block", .a, .copyCells, .individual⟩

/-- PrimitiveSources.md §5.5, row `get_block`. -/
def «get_block» : Row := ⟨5, "get_block", .a, .copyCells, .individual⟩

/-- PrimitiveSources.md §5.5, row `ld`. -/
def «ld» : Row := ⟨5, "ld", .a, .access .load .cuda, .individual⟩

/-- PrimitiveSources.md §5.5, row `st`. -/
def «st» : Row := ⟨5, "st", .a, .access .store .cuda, .individual⟩

/-- PrimitiveSources.md §5.5, row `atom_add`. -/
def «atom_add» : Row := ⟨5, "atom_add", .a, .access .update .cuda, .individual⟩

/-- PrimitiveSources.md §5.5, row `wait_eq`. -/
def «wait_eq» : Row := ⟨5, "wait_eq", .b, .wait (some .eq) .cuda, .individual⟩

/-- PrimitiveSources.md §5.5, row `wait_ne`. -/
def «wait_ne» : Row := ⟨5, "wait_ne", .b, .wait (some .ne) .cuda, .individual⟩

/-- PrimitiveSources.md §5.5, row `wait_ge`. -/
def «wait_ge» : Row := ⟨5, "wait_ge", .b, .wait (some .ge) .cuda, .individual⟩

/-- PrimitiveSources.md §5.5, row `wait_le`. -/
def «wait_le» : Row := ⟨5, "wait_le", .b, .wait (some .le) .cuda, .individual⟩

/-- PrimitiveSources.md §5.5, row `wait_gt`. -/
def «wait_gt» : Row := ⟨5, "wait_gt", .b, .wait (some .gt) .cuda, .individual⟩

/-- PrimitiveSources.md §5.5, row `wait_lt`. -/
def «wait_lt» : Row := ⟨5, "wait_lt", .b, .wait (some .lt) .cuda, .individual⟩

/-- PrimitiveSources.md §5.5, row `init_barrier_gpu`. -/
def «init_barrier_gpu» : Row := ⟨5, "init_barrier_gpu", .b, .unspecified, .individual⟩

/-- PrimitiveSources.md §5.5, row `arrive_barrier_gpu`. -/
def «arrive_barrier_gpu» : Row := ⟨5, "arrive_barrier_gpu", .b, .unspecified, .individual⟩

/-- PrimitiveSources.md §5.5, row `wait_barrier_gpu`. -/
def «wait_barrier_gpu» : Row := ⟨5, "wait_barrier_gpu", .b, .unspecified, .individual⟩

/-- PrimitiveSources.md §5.5, row `sync_barrier_gpu`. -/
def «sync_barrier_gpu» : Row := ⟨5, "sync_barrier_gpu", .b, .unspecified, .individual⟩

/-- PrimitiveSources.md §5.5, row `barrier_blocks`. -/
def «barrier_blocks» : Row := ⟨5, "barrier_blocks", .b, .rendezvous .blockRelease, .individual⟩

/-- PrimitiveSources.md §5.5, row `sync_blocks`. -/
def «sync_blocks» : Row := ⟨5, "sync_blocks", .b, .rendezvous .blockSync, .individual⟩

/-- PrimitiveSources.md §5.5, row `multimem_ld_reduce`. -/
def «multimem_ld_reduce» : Row := ⟨5, "multimem_ld_reduce", .a, .access .load .plain, .individual⟩

/-- PrimitiveSources.md §5.5, row `multimem_st`. -/
def «multimem_st» : Row := ⟨5, "multimem_st", .a, .access .store .plain, .individual⟩

/-- PrimitiveSources.md §5.5, row `multimem_red`. -/
def «multimem_red» : Row := ⟨5, "multimem_red", .a, .access .update .plain, .individual⟩

/-- PrimitiveSources.md §5.5, row `multimem_tma_store`. -/
def «multimem_tma_store» : Row := ⟨5, "multimem_tma_store", .c, .transfer .localWait, .individual⟩

/-- PrimitiveSources.md §5.5, row `multimem_signal`. -/
def «multimem_signal» : Row := ⟨5, "multimem_signal", .b, .replicaSignal .set, .individual⟩

/-- PrimitiveSources.md §5.5, row `multimem_signal_add`. -/
def «multimem_signal_add» : Row := ⟨5, "multimem_signal_add", .b, .replicaSignal .add, .individual⟩

/-- PrimitiveSources.md §5.5, row `copy`. -/
def «copy» : Row := ⟨5, "copy", .a, .copyCells, .individual⟩

/-- PrimitiveSources.md §5.5, row `tma_copy`. -/
def «tma_copy» : Row := ⟨5, "tma_copy", .c, .transfer .localWait, .individual⟩

/-- PrimitiveSources.md §5.5, row `atomic_add`. -/
def «atomic_add» : Row := ⟨5, "atomic_add", .a, .unscopedAtomic, .individual⟩

/-- PrimitiveSources.md §5.5, row `atomic_addx2`. -/
def «atomic_addx2» : Row := ⟨5, "atomic_addx2", .a, .unscopedAtomic, .individual⟩

def rows : List Row :=
  [«fence_gpu», «fence_sys», «get_rank», «get_num_ranks», «put_warp»,
   «get_warp», «put_block», «get_block», «ld», «st»,
   «atom_add», «wait_eq», «wait_ne», «wait_ge», «wait_le»,
   «wait_gt», «wait_lt», «init_barrier_gpu», «arrive_barrier_gpu», «wait_barrier_gpu»,
   «sync_barrier_gpu», «barrier_blocks», «sync_blocks», «multimem_ld_reduce», «multimem_st»,
   «multimem_red», «multimem_tma_store», «multimem_signal», «multimem_signal_add», «copy»,
   «tma_copy», «atomic_add», «atomic_addx2»]

end Rows.TileScale

namespace Rows.Host

/-- PrimitiveSources.md §5.6, row `set_signal`. -/
def «set_signal» : Row := ⟨6, "set_signal", .b, .signal (some .set) .plain, .individual⟩

/-- PrimitiveSources.md §5.6, row `wait_eq`. -/
def «wait_eq» : Row := ⟨6, "wait_eq", .b, .wait (some .eq) .plain, .individual⟩

def rows : List Row :=
  [«set_signal», «wait_eq»]

end Rows.Host

namespace Rows.Tutorial

/-- PrimitiveSources.md §5.7, row `common_ops.set_signal`. -/
def «common_ops.set_signal» : Row := ⟨7, "common_ops.set_signal", .b, .signal (some .set) .plain, .individual⟩

/-- PrimitiveSources.md §5.7, row `common_ops.wait_eq`. -/
def «common_ops.wait_eq» : Row := ⟨7, "common_ops.wait_eq", .b, .wait (some .eq) .plain, .individual⟩

/-- PrimitiveSources.md §5.7, row `tl.atomic_add`. -/
def «tl.atomic_add» : Row := ⟨7, "tl.atomic_add", .a, .access .update .cuda, .individual⟩

def rows : List Row :=
  [«common_ops.set_signal», «common_ops.wait_eq», «tl.atomic_add»]

end Rows.Tutorial

namespace Rows.Common

/-- PrimitiveSources.md §5.8, row `common_ops.barrier_all_intra_node_atomic_cas_block`. -/
def «common_ops.barrier_all_intra_node_atomic_cas_block» : Row := ⟨8, "common_ops.barrier_all_intra_node_atomic_cas_block", .b,
  .body ["dl.simt_exec_region", "dl.symm_at", "atomic_cas", "__syncthreads"], .individual⟩

/-- PrimitiveSources.md §5.8, row `common_ops.barrier_on_this_grid`. -/
def «common_ops.barrier_on_this_grid» : Row := ⟨8, "common_ops.barrier_on_this_grid", .b, .rendezvous .grid, .individual⟩

/-- PrimitiveSources.md §5.8, row `common_ops.next_power_of_2`. -/
def «common_ops.next_power_of_2» : Row := ⟨8, "common_ops.next_power_of_2", .none, .pureValue, .individual⟩

def rows : List Row :=
  [«common_ops.barrier_all_intra_node_atomic_cas_block», «common_ops.barrier_on_this_grid», «common_ops.next_power_of_2»]

end Rows.Common

/-- The 210 section-qualified rows in source order. -/
def rows : List Row :=
  Rows.DL.rows ++
  Rows.TMA.rows ++
  Rows.Shmem.rows ++
  Rows.LanguageExtra.rows ++
  Rows.TileScale.rows ++
  Rows.Host.rows ++
  Rows.Tutorial.rows ++
  Rows.Common.rows

def lookup (sectionId : Nat) (name : String) : Option Row :=
  rows.find? (fun row => row.sectionId == sectionId && row.sourceName == name)

end VeriTile.Dist.Primitive
