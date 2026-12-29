import bench.dist.tutorials.T08.K20Repaired
import bench.dist.tutorials.T08.Proofs.K20Suffix

/-! #2621 (owner list 73 item 5, option (ii)).
Symbolic proof of the repaired T08 full-mesh intra-node scatter edge
`RS:573–579 → RS:608 → RS:612` and composition with `K20Suffix.k20_suffix_s7`,
**discharging `ComposedIntraNode`** for arbitrary node count `N ≥ 2`, local rank
count `L ≥ 2`, shard dimensions `rows × cols`, and reduction dispatch
`tma : Bool`.

## Trust assumptions
Zero new trust assumptions and zero new `CountingEdge`s are introduced.
- `rs608_joins_empty`, `rs608_prefix_issues`, `rs608_call_plan`,
  `rs609_join_admitted`, `intra_delivery_hb_reduce`,
  `discharged_composed_intra_node`, `handoff_valid_init`, and
  `exists_handoff_state` print `none`.
- `rs608_run_admitted` uses zero cross-stream joins (`rs608_joins_empty`),
  while `Call.RunAdmitted`'s type syntactically references
  `same_rank_stream_join_order`.
- `k20_repaired_full_s7` and `k20_repaired_nonvacuity_witness` print only
  `same_rank_stream_join_order (semantic source)`, matching
  `K20Suffix.k20_suffix_s7`.

## Fixed in this model / scope disclosure
1. **Repaired variant delta (3 places vs 2):** covers `reduce_scatter_mesh_put_fixed.py`
   (3 changes vs pinned `reduce_scatter.py@7908e4ea`: signal zero-init at `RS:167`,
   same-stream device acquire `wait_for_gemm_shard` at `RS:570`, and same-stream
   `kernel_intra_node_p2p_put` / local `.copy_()` replacing `cudaMemcpyAsync` at
   `RS:573–579`). Original K20's `cudaMemcpyAsync` reliance (`RS:573 → RS:608`) is
   not proved here and is recorded in `REPORT.md` as an unregistered candidate of
   class `undocumented reliance` pending `#1709`.
2. **Relabelling between quoted kernel and `T06.Nodes.Grid` model (`DL-90`):**
   `intra_emitted_general` lowers the verbatim `kernel_intra_node_p2p_put`
   quotation to `intraPacket r i (rows * cols)` on physical rank `r`, agent
   `cta ⟨r, [0]⟩`, and regions `"input_intra" → "scatter"`. The intra-node order
   and S4 proofs run on the signed `T06.Nodes.Grid.launch L N` model on
   transposed ranks `q = transposeRank r`, agent `cta ⟨q, [0]⟩`, and renamed
   regions `"rs_per_node" → "p2p"`, with the `RS:612` `ring_reduce` readers
   represented by the `T06.Nodes` reader model (`T06.Nodes.Readers`). Per
   **DL-90** (`documents/LimitsRegister.md`), `k20_repaired_full_s7` runs every
   outer step `n` on the `num_sms = -1` reader grid (matching `RS:612`
   structurally at `n == nnodes - 1`, whereas non-final steps `0 ≤ n < nnodes - 1`
   cap the grid at `num_reduction_sms`, D1) and shares one agent `cta ⟨q, [0]⟩`
   between the sender and reader CTA 0 (D3, whereas `RS:612` runs as a separate
   launch on `reduction_stream` after `RS:609`); per-CTA BF16 output equality
   across every `SmsMode` is proved separately in `Proofs/RingReduceLink.lean`
   (`rs612_output_eq_t06_readers`, `#2666`).
   `relabelTransfer_intraPacket` (included in conjunct (1) of
   `k20_repaired_full_s7`) proves symbolically that `relabelTransfer N L` maps
   `intraPacket r i (rows * cols)` to
   `T06.Nodes.packet (N := L) (L := N) (transposeRank r) i (rows * cols)`
   (mapping `.global r ↦ .global (transposeRank r)`, `"input_intra" ↦ "rs_per_node"`,
   `"scatter" ↦ "p2p"`, and sender agent + `.delivered` bump identically).
3. **Stage structure & multi-iteration handoff:** each of the `N` outer node
   iterations `step : Fin N` runs its intra-node scatter-put (`RS:573–579`),
   world stream barrier (`RS:608`), stream join (`RS:609`), and `ring_reduce`
   (`RS:612`) on `T06.Nodes.Grid.launch L N tma rows cols w` and hands the
   completed intra-node BF16 words into the inter-node suffix
   `T06.Nodes.Grid.launch N L` through `IntraToInterHandoff` (proved non-empty
   by `exists_handoff_state`). Overlapping execution of consecutive outer
   iterations `n` and `n + 1` in one combined multi-iteration scheduler is not
   modeled here.
4. **Producer / local-copy boundary:** each intra-node iteration starts from
   `IntraValidInit`, assuming each rank's local GEMM shard values (and rank-local
   self-copy slot `i == L - 1`) are placed in initial memory before scatter; K19
   GEMM arithmetic and `wait_for_gemm_shard` publication are handled separately in
   `ProducerMath.lean` and `CombinedHandoff.lean`.
5. **Arithmetic & call count:** exact-real S7 readback requires finite BF16
   inputs (`finite`) and BF16-exact prefix sums at both reduction levels
   (`localExact`, `nodeExact`), with no general floating-point rounding claim.
   Scope is one call from cleared flags (owner Q6 (a); repeated calls are `#1274`).
   Device integer overflow bounds are outside the `sourceCut` lowering. -/

namespace VeriTile.Bench.T08.K20Repaired
open VeriTile VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.TritonDist
open VeriTile.Dist.HostBarrier hiding agentEvents
open VeriTile.Dist.CurrentStreamOrder (Action StreamId)
open VeriTile.Dist.StreamJoinOrder (HostStep submissions)
open VeriTile.Tests.T05Pilot (Coordinate outputSlot finiteCell senders)
open VeriTile.Bench.T05.BF16
open VeriTile.Bench.T06 (readBF16 bf16Payload read_written_word)
open VeriTile.Bench.T06.ShardReaders (offset index)
open VeriTile.Bench.T06.WorldBarrier (issuer arrive round)
open VeriTile.Bench.T06.WholeGrid (proxy proxyPid proxyPid_ne_zero numReaders)
open VeriTile.Bench.T06.Nodes.Grid
open private act stream submit join from tests.lean.dist.HostBarrier
open private agentEvents next_agentEvent arrivalPred from bench.dist.tutorials.T06.Proofs.WholeGrid

noncomputable section
set_option maxHeartbeats 1600000
set_option maxRecDepth 6000

/-! ### Part 1: Repaired `RS:573–579 → RS:608` §5.9 host barrier and `RS:609` join -/

def intraPutAction (r : Rank) (i : Nat) : Action := act r "RS:573.intra_put" i

private def rs608RemoteSteps (r : Rank) : Nat → List HostStep
  | 0 => []
  | i + 1 =>
      rs608RemoteSteps r i ++
        [submit r 0 (act r "RS:570.acquire" i), submit r 0 (intraPutAction r i)]

private def rs608BeforeBarrier (L : Nat) (r : Rank) : List HostStep :=
  rs608RemoteSteps r (L - 1) ++
    [submit r 0 (act r "RS:570.acquire" (L - 1)), submit r 0 (act r "RS:573.local_copy" (L - 1))]

/-- One rank's dynamic `RS:608` `nvshmem_barrier_all_on_stream(stream)` call on
the repaired variant, preceded on the same stream `stream r 0` by `L - 1`
device acquires + `kernel_intra_node_p2p_put` launches (`RS:573.intra_put`) and
the final local `.copy_()` (`RS:573.local_copy`), and followed by the `RS:609`
join into `reduction_stream` (`stream r 1`) and `RS:612` `ring_reduce`. -/
def rs608Call (L : Nat) (tma : Bool) (rows cols : Nat) (r : Rank) : HostBarrier.Call :=
  ⟨r, stream r 0, "RS:608",
    rs608BeforeBarrier L r ++
      [submit r 0 (act r "RS:608"), join r "RS:609" 0 1, submit r 1 (act r "RS:612")],
    2 * L, proxy tma rows cols r⟩

/-- All `N * L` (= `L * N`) ranks participating in the `RS:608` team barrier. -/
def rs608World (N L : Nat) (tma : Bool) (rows cols : Nat) : List HostBarrier.Call :=
  (ranks L N).map (rs608Call L tma rows cols)

/-- Unsignalled NVSHMEM put map for `RS:573.intra_put`: each of the `L - 1`
remote peer puts issues 1 unsignalled blocking transfer from `issuer r`. -/
def rs608Issued (L : Nat) : Issued := fun x =>
  if x.site = "RS:573.intra_put" ∧ x.occurrence < L - 1 then [(issuer x.issuer.rankOf, 1)] else []

/-- The `RS:609` cross-stream join `reduction_stream.wait_stream(stream)` between
`RS:608` (on `stream r 0`) and `RS:612` `ring_reduce` (on `stream r 1`). -/
def rs609JoinUse (L : Nat) (tma : Bool) (rows cols : Nat) (r : Rank) : StreamJoinOrder.Use :=
  ⟨r, stream r 0, stream r 1, "RS:609", (rs608Call L tma rows cols r).history, 2 * L + 1⟩

private theorem length_rs608RemoteSteps (r : Rank) (k : Nat) :
    (rs608RemoteSteps r k).length = 2 * k := by
  induction k with
  | zero => rfl
  | succ k ih =>
    simp only [rs608RemoteSteps, List.length_append, ih, List.length_cons, List.length_nil]
    omega

private theorem length_rs608BeforeBarrier (L : Nat) (hl : 1 ≤ L) (r : Rank) :
    (rs608BeforeBarrier L r).length = 2 * L := by
  simp only [rs608BeforeBarrier, List.length_append, length_rs608RemoteSteps,
    List.length_cons, List.length_nil]
  omega

private theorem rs608_covered_extend (xs ys : List HostStep) (s : StreamId) (n : Nat)
    (h : n ≤ xs.length) :
    coveredAt (xs ++ ys) s n = coveredAt xs s n := by
  induction n generalizing s with
  | zero => rfl
  | succ n ih =>
    have hs (t : StreamId) := ih t (by omega)
    simp only [coveredAt, List.getElem?_append_left (show n < xs.length from h), hs]

private theorem rs608_no_joins_before (L : Nat) (r : Rank) (k : Nat) :
    ((rs608BeforeBarrier L r)[k]?.bind (fun x : HostStep => x.join)) = none := by
  have noRem (m : Nat) : ∀ i : Nat, ((rs608RemoteSteps r m)[i]?.bind (fun x : HostStep => x.join)) = none := by
    induction m with
    | zero => intro i; simp [rs608RemoteSteps]
    | succ m ih =>
      intro i
      rw [rs608RemoteSteps]
      by_cases hi : i < (rs608RemoteSteps r m).length
      · rw [List.getElem?_append_left hi]; exact ih i
      · rw [List.getElem?_append_right (Nat.le_of_not_lt hi)]
        have hcase : i - (rs608RemoteSteps r m).length = 0 ∨
               i - (rs608RemoteSteps r m).length = 1 ∨
               2 ≤ i - (rs608RemoteSteps r m).length := by omega
        rcases hcase with h0 | h1 | h2
        · rw [h0]; rfl
        · rw [h1]; rfl
        · rw [List.getElem?_eq_none (by simp; omega)]; rfl
  rw [rs608BeforeBarrier]
  by_cases hk : k < (rs608RemoteSteps r (L - 1)).length
  · rw [List.getElem?_append_left hk]; exact noRem (L - 1) k
  · rw [List.getElem?_append_right (Nat.le_of_not_lt hk)]
    have hcase : k - (rs608RemoteSteps r (L - 1)).length = 0 ∨
           k - (rs608RemoteSteps r (L - 1)).length = 1 ∨
           2 ≤ k - (rs608RemoteSteps r (L - 1)).length := by omega
    rcases hcase with h0 | h1 | h2
    · rw [h0]; rfl
    · rw [h1]; rfl
    · rw [List.getElem?_eq_none (by simp; omega)]; rfl

/-- Because every `RS:573.intra_put` runs on the same stream as `RS:608`, the
`RS:608` host barrier draws on zero cross-stream joins. -/
theorem rs608_joins_empty (L : Nat) (hl : 1 ≤ L) (tma : Bool) (rows cols : Nat) (r : Rank) :
    (rs608Call L tma rows cols r).joins = [] := by
  unfold Call.joins rs608Call
  dsimp only
  have hlen := length_rs608BeforeBarrier L hl r
  let rest : List HostStep :=
    [submit r 0 (act r "RS:608"), join r "RS:609" 0 1, submit r 1 (act r "RS:612")]
  have go (n : Nat) (hn : n ≤ (rs608BeforeBarrier L r).length) :
      joinsAt (rs608BeforeBarrier L r ++ rest) (stream r 0) n = [] := by
    induction n with
    | zero => rfl
    | succ n ih =>
      rw [joinsAt, ih (by omega), List.getElem?_append_left (by omega)]
      have hj := rs608_no_joins_before L r n
      rw [hj]; rfl
  rw [← hlen]
  exact go _ le_rfl

private def isIntraPut (a : Action) : Bool := decide (a.site = "RS:573.intra_put")

private def intraPuts (xs : List HostStep) (s : StreamId) : List Action :=
  (coveredAt xs s xs.length).filter isIntraPut

private theorem intraPuts_snoc (xs : List HostStep) (s : StreamId) (x : HostStep)
    (hno : x.join = none) :
    intraPuts (xs ++ [x]) s = intraPuts xs s ++ (submissions s [x]).filter isIntraPut := by
  unfold intraPuts
  rw [List.length_append, List.length_singleton, coveredAt, List.getElem?_append_right le_rfl,
    Nat.sub_self, List.getElem?_cons_zero, rs608_covered_extend xs [x] s _ le_rfl]
  dsimp only
  rw [hno]
  simp [List.filter_append]

private theorem intraPuts_remote (r : Rank) (k : Nat) :
    intraPuts (rs608RemoteSteps r k) (stream r 0) = (List.range k).map (intraPutAction r) := by
  induction k with
  | zero => simp [rs608RemoteSteps, intraPuts, coveredAt]
  | succ k ih =>
    have form : rs608RemoteSteps r (k + 1) =
        (rs608RemoteSteps r k ++ [submit r 0 (act r "RS:570.acquire" k)]) ++
          [submit r 0 (intraPutAction r k)] := by
      simp [rs608RemoteSteps, List.append_assoc]
    rw [form, intraPuts_snoc _ _ _ rfl, intraPuts_snoc _ _ _ rfl, ih]
    simp [submissions, submit, stream, act, intraPutAction, isIntraPut, List.range_succ]

private theorem intraPuts_before (L : Nat) (r : Rank) :
    intraPuts (rs608BeforeBarrier L r) (stream r 0) = (List.range (L - 1)).map (intraPutAction r) := by
  have form : rs608BeforeBarrier L r =
      (rs608RemoteSteps r (L - 1) ++ [submit r 0 (act r "RS:570.acquire" (L - 1))]) ++
        [submit r 0 (act r "RS:573.local_copy" (L - 1))] := by
    simp [rs608BeforeBarrier, List.append_assoc]
  rw [form, intraPuts_snoc _ _ _ rfl, intraPuts_snoc _ _ _ rfl, intraPuts_remote]
  simp [submissions, submit, stream, act, isIntraPut]

private theorem intra_filter_dedup (xs : List Action) (h : (xs.filter isIntraPut).Nodup) :
    xs.dedup.filter isIntraPut = xs.filter isIntraPut := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    by_cases p : isIntraPut x = Bool.true
    · rw [List.filter_cons_of_pos p, List.nodup_cons] at h
      have hn : x ∉ xs := fun hm => h.1 (List.mem_filter.mpr ⟨hm, p⟩)
      rw [List.dedup_cons_of_notMem hn, List.filter_cons_of_pos p, ih h.2,
        List.filter_cons_of_pos p]
    · rw [List.filter_cons_of_neg p] at h
      rw [List.dedup_cons]
      split <;> simp [p, ih h]

private theorem intra_issue_filter (L : Nat) (xs : List Action) :
    xs.flatMap (rs608Issued L) = (xs.filter isIntraPut).flatMap (rs608Issued L) := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    by_cases p : x.site = "RS:573.intra_put"
    · rw [List.filter_cons_of_pos (show isIntraPut x = Bool.true by simp [isIntraPut, p])]
      simp only [List.flatMap_cons, ih]
    · have no : rs608Issued L x = [] := by simp [rs608Issued, p]
      rw [List.filter_cons_of_neg (show ¬ isIntraPut x = Bool.true by simp [isIntraPut, p])]
      rw [List.flatMap_cons, no, List.nil_append, ih]

/-- Every rank's same-stream `RS:608` prefix covers exactly `L - 1` unsignalled
intra-node puts from `issuer r` (and zero transfers from `RS:573.local_copy`). -/
theorem rs608_prefix_issues (L : Nat) (hl : 2 ≤ L) (tma : Bool) (rows cols : Nat) (r : Rank) :
    (rs608Call L tma rows cols r).covered.flatMap (rs608Issued L) =
      List.replicate (L - 1) (issuer r, 1) := by
  let k := rs608Call L tma rows cols r
  let raw := coveredAt k.history k.stream k.callAt
  have puts_raw : raw.filter isIntraPut = (List.range (L - 1)).map (intraPutAction r) := by
    dsimp only [raw, k, rs608Call]
    rw [← length_rs608BeforeBarrier L (by omega) r, rs608_covered_extend _ _ _ _ le_rfl]
    exact intraPuts_before L r
  have nodup : (raw.filter isIntraPut).Nodup := by
    rw [puts_raw]
    exact List.nodup_range.map fun _ _ h => congrArg Action.occurrence h
  change raw.dedup.flatMap (rs608Issued L) = _
  rw [intra_issue_filter, intra_filter_dedup _ nodup, puts_raw]
  have counted (xs : List Nat) (h : ∀ i ∈ xs, i < L - 1) :
      (xs.map (intraPutAction r)).flatMap (rs608Issued L) = List.replicate xs.length (issuer r, 1) := by
    induction xs with
    | nil => rfl
    | cons i xs ih =>
      have lt := h i List.mem_cons_self
      rw [List.map_cons, List.flatMap_cons, ih (fun j hj => h j (List.mem_cons_of_mem _ hj))]
      simp [rs608Issued, intraPutAction, act, Agent.rankOf, lt, List.replicate_succ]
  rw [counted _ (fun _ hi => List.mem_range.mp hi), List.length_range]

private theorem dedup_rep_issuer (a : Agent) (count : Nat) (positive : 0 < count) :
    (List.replicate count a).dedup = [a] := by
  induction count with
  | zero => omega
  | succ count ih =>
    rw [List.replicate_succ]
    by_cases h : count = 0
    · subst h; rfl
    · rw [List.dedup_cons_of_mem (by simp [h]), ih (by omega)]

private theorem rs608_wait_issuer (L : Nat) (hl : 2 ≤ L) (tma : Bool) (rows cols : Nat) (r : Rank) :
    (rs608Call L tma rows cols r).waits (rs608Issued L) = [waitFor L r] := by
  have pos : 0 < L - 1 := by omega
  have same (n : Nat) :
      (((List.replicate n (issuer r, 1)).filter (fun a => decide (a.1 = issuer r))).map
        (Prod.snd : Agent × Nat → Nat)).sum = n := by
    induction n with
    | zero => rfl
    | succ n _ => simp [List.replicate_succ, Nat.add_comm]
  simp only [Call.waits, Call.issuers, Call.count, rs608_prefix_issues L hl, List.map_replicate,
    dedup_rep_issuer _ _ pos, List.filterMap_cons, same, if_pos pos, List.filterMap_nil]
  rfl

/-- Under §5.9, replacing `cudaMemcpyAsync` with `kernel_intra_node_p2p_put`
turns `ScatterBarrier`'s empty wait list into the full `N * L` delivery waits
(`L - 1` puts per issuer) followed by the `N * L`-rank rendezvous. -/
theorem rs608_call_plan (N L : Nat) (hl : 2 ≤ L) (tma : Bool) (rows cols : Nat) (r : Fin (L * N)) :
    (rs608Call L tma rows cols r.val).plan (rs608World N L tma rows cols) (rs608Issued L) round =
      (ranks L N).map (waitFor L) ++ [arrive, waitAll L N] := by
  unfold HostBarrier.Call.plan rs608World
  rw [List.length_map, show (ranks L N).length = L * N from List.length_range]
  have mapWait (xs : List Rank) : xs.flatMap (fun q => [waitFor L q]) = xs.map (waitFor L) := by
    induction xs with
    | nil => rfl
    | cons x xs ih => simp only [List.flatMap_cons, List.singleton_append, List.map_cons, ih]
  simp only [List.flatMap_map, rs608_wait_issuer L hl, mapWait]
  simp [Frontend.TritonDist.Shmem.Barrier.events, Frontend.TritonDist.Shmem.Barrier.counter,
    T06.WorldBarrier.round, arrive, waitAll]

/-- `RS:608` team admission holds with zero cross-stream joins (`rs608_joins_empty`)
for any `N` nodes and `L ≥ 2` local ranks. -/
theorem rs608_team_admitted (N L : Nat) (hl : 2 ≤ L) (tma : Bool) (rows cols : Nat)
    (r : Fin (L * N)) :
    (rs608Call L tma rows cols r.val).TeamAdmitted (rs608World N L tma rows cols) (rs608Issued L) := by
  refine ⟨List.mem_map.mpr ⟨r.val, List.mem_range.mpr r.isLt, rfl⟩, ?_, ?_⟩
  · unfold rs608World
    rw [List.map_map]
    change ((ranks L N).map id).Nodup
    rw [List.map_id]
    exact List.nodup_range
  · intro k hk
    obtain ⟨q, _, rfl⟩ := List.mem_map.mp hk
    have only (x : Action) (hx : x ∈ (rs608Call L tma rows cols q).covered)
        (e : Agent × Nat) (he : e ∈ rs608Issued L x) : e = (issuer q, 1) := by
      have he' : e ∈ (rs608Call L tma rows cols q).covered.flatMap (rs608Issued L) :=
        List.mem_flatMap.mpr ⟨x, hx, he⟩
      rw [rs608_prefix_issues L hl, List.mem_replicate] at he'
      exact he'.2
    refine ⟨rfl, ⟨[proxyPid tma rows cols], rfl⟩, ⟨act q "RS:608", ?_⟩, ?_, ?_, ?_⟩
    · dsimp only [rs608Call]
      rw [← length_rs608BeforeBarrier L (by omega) q, List.getElem?_append_right le_rfl, Nat.sub_self]
      exact List.mem_cons_self
    · intro u hu
      rw [rs608_joins_empty L (by omega) tma rows cols q] at hu
      cases hu
    · intro x hx e he
      rw [only x hx e he]
      rfl
    · intro x hx e he
      rw [only x hx e he]
      change issuer q ≠ proxy tma rows cols q
      simp [issuer, proxy, Ne.symm (proxyPid_ne_zero tma rows cols)]

/-- Every reachable history of the intra-node scatter-put + `RS:608` + `RS:612`
launch satisfies §5.9 `HostBarrier.Call.RunAdmitted` for the repaired `RS:608`
host trace, with zero cross-stream joins (`rs608_joins_empty`). -/
theorem rs608_run_admitted {N L : Nat} (hl : 2 ≤ L) {tma rows cols w init cs f}
    (r : Fin (L * N))
    (run : Run (launch L N tma rows cols w) ((launch L N tma rows cols w).initial init) cs f) :
    (rs608Call L tma rows cols r.val).RunAdmitted (rs608World N L tma rows cols)
      (rs608Issued L) round (launch L N tma rows cols w) f.history := by
  have hown := run_ownership run
  have hmemWorld : ∀ k ∈ rs608World N L tma rows cols,
      ∃ q : Fin (L * N), k = rs608Call L tma rows cols q.val := by
    intro k hk
    obtain ⟨q, hq, rfl⟩ := List.mem_map.mp hk
    exact ⟨⟨q, List.mem_range.mp hq⟩, rfl⟩
  refine ⟨rs608_team_admitted N L hl tma rows cols r, ?_, rfl, ?_, ?_⟩
  · intro k hk
    obtain ⟨q, rfl⟩ := hmemWorld k hk
    have hpre : agentEvents (proxy tma rows cols q.val) f.history <+:
        (rs608Call L tma rows cols q.val).plan (rs608World N L tma rows cols) (rs608Issued L) round ++
          [(book tma rows cols q).release] := by
      rw [rs608_call_plan N L hl tma rows cols q]
      have h := agentEvents_prefix run (proxy tma rows cols q.val)
      rw [script_proxy] at h
      simpa [List.append_assoc] using h
    constructor
    · intro i a e hit act
      have ho := hown (.issued a e) (List.mem_of_getElem? hit) a rfl
      exact ho.symm.trans act
    · intro i x hit prog bound
      change x.program? = some (proxy tma rows cols q.val) at prog
      cases x with
      | delivered => trivial
      | segment a R W =>
        cases Option.some.inj prog
        exact run_proxy_empty_segments run q R W (List.mem_of_getElem? hit)
      | issued a e =>
        cases Option.some.inj prog
        have ho := hown (.issued (proxy tma rows cols q.val) e) (List.mem_of_getElem? hit)
          (proxy tma rows cols q.val) rfl
        refine ⟨ho, ?_⟩
        have h := next_agentEvent hit
        obtain ⟨more, eqn⟩ := hpre
        have hlt := (List.getElem?_eq_some_iff.mp h).1
        change (agentEvents (proxy tma rows cols q.val) (f.history.take i)).length + 1 <
          ((rs608Call L tma rows cols q.val).plan (rs608World N L tma rows cols) (rs608Issued L) round).length at bound
        change ((rs608Call L tma rows cols q.val).plan (rs608World N L tma rows cols) (rs608Issued L) round)[
          (agentEvents (proxy tma rows cols q.val) (f.history.take i)).length]? = some e.event
        rw [← List.getElem?_append_left (l₂ := [(book tma rows cols q).release]) (by omega),
          ← eqn, List.getElem?_append_left hlt]
        exact h
  · simp [launch, HostBarrier.counter, T06.WorldBarrier.round, rs608World, rs608Call]
  · intro k hk
    obtain ⟨q, rfl⟩ := hmemWorld k hk
    have hpre : f.trace.filter (fun y => decide (y.1 = proxy tma rows cols q.val)) <+:
        (((ranks L N).map (waitFor L) ++ [arrive, waitAll L N] ++ [(book tma rows cols q).release]).map
          (proxy tma rows cols q.val, ·)) := by
      rw [trace_filter_proxy run q]
      have h := agentEvents_prefix run (proxy tma rows cols q.val)
      rw [script_proxy] at h
      exact (by simpa [List.append_assoc] using h : _ <+: _).map _
    have hcnt := List.IsPrefix.countP_le (p := arrivalPred) hpre
    have hquiet : ([(book tma rows cols q).release].map (proxy tma rows cols q.val, ·)).countP arrivalPred = 0 := by
      simp [arrivalPred, book, CurrentStreamOrder.Bookkeeping.release, Event.bump?]
    have hone : (((ranks L N).map (waitFor L) ++ [arrive, waitAll L N] ++ [(book tma rows cols q).release]).map
        (proxy tma rows cols q.val, ·)).countP arrivalPred = 1 := by
      rw [List.map_append, List.countP_append, hquiet]
      have hnone : (((ranks L N).map (waitFor L)).map (proxy tma rows cols q.val, ·)).countP arrivalPred = 0 := by
        simp [waitFor, arrivalPred, Event.bump?]
      rw [List.map_append, List.countP_append, hnone]
      simp [arrive, waitAll, arrivalPred, Event.bump?]
    rw [hone, List.countP_filter] at hcnt
    simpa only [barrierArrivals, Machine.trace, arrivalPred, Bool.and_comm] using hcnt

/-- The `RS:609` join `reduction_stream.wait_stream(stream)` between `RS:608`
and `RS:612` `ring_reduce` is an admitted `StreamJoinOrder.Use` for any `L ≥ 2`. -/
theorem rs609_join_admitted (L : Nat) (hl : 2 ≤ L) (tma : Bool) (rows cols : Nat) (r : Rank) :
    (rs609JoinUse L tma rows cols r).Admitted := by
  have hlen : (rs608BeforeBarrier L r).length = 2 * L := length_rs608BeforeBarrier L (by omega) r
  have hjoin : (rs608Call L tma rows cols r).history[2 * L + 1]?.bind (fun x : HostStep => x.join) =
      some ⟨r, stream r 1, stream r 0, "RS:609"⟩ := by
    unfold rs608Call
    dsimp only
    rw [List.getElem?_append_right (by omega), hlen, show 2 * L + 1 - 2 * L = 1 by omega]
    rfl
  have sub_remote (k : Nat) :
      submissions (stream r 0) (rs608RemoteSteps r k) =
        (List.range k).flatMap fun i => [act r "RS:570.acquire" i, intraPutAction r i] := by
    induction k with
    | zero => simp [rs608RemoteSteps, submissions]
    | succ k ih =>
      simp only [rs608RemoteSteps, submissions, List.flatMap_append, List.range_succ]
      change submissions (stream r 0) (rs608RemoteSteps r k) ++ _ = _
      rw [ih]
      simp [submit, stream]
  have htake : (rs608Call L tma rows cols r).history.take (2 * L + 1) =
      rs608BeforeBarrier L r ++ [submit r 0 (act r "RS:608")] := by
    unfold rs608Call
    dsimp only
    rw [List.take_append, List.take_of_length_le (by omega), hlen,
      show 2 * L + 1 - 2 * L = 1 by omega]
    rfl
  have hdrop : (rs608Call L tma rows cols r).history.drop (2 * L + 1 + 1) =
      [submit r 1 (act r "RS:612")] := by
    unfold rs608Call
    dsimp only
    rw [List.drop_append, List.drop_eq_nil_of_le (by omega), List.nil_append, hlen,
      show 2 * L + 1 + 1 - 2 * L = 2 by omega]
    rfl
  have hnodup_remote (k : Nat) :
      ((List.range k).flatMap fun i => [act r "RS:570.acquire" i, intraPutAction r i]).Nodup := by
    induction k with
    | zero => simp
    | succ k ih =>
      rw [List.range_succ, List.flatMap_append, List.flatMap_singleton]
      refine List.nodup_append.mpr ⟨ih, ?_, ?_⟩
      · simp [act, intraPutAction]
      · intro a ha b hb eq
        subst eq
        obtain ⟨j, hj, hja⟩ := List.mem_flatMap.mp ha
        have hlt : j < k := List.mem_range.mp hj
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hja hb
        rcases hja with rfl | rfl <;> rcases hb with hb | hb <;>
          simp [act, intraPutAction] at hb <;> omega
  have hcov_eq : (rs609JoinUse L tma rows cols r).covered =
      ((List.range (L - 1)).flatMap fun i => [act r "RS:570.acquire" i, intraPutAction r i]) ++
        [act r "RS:570.acquire" (L - 1), act r "RS:573.local_copy" (L - 1), act r "RS:608"] := by
    unfold StreamJoinOrder.Use.covered rs609JoinUse
    dsimp only
    rw [htake, rs608BeforeBarrier, List.append_assoc]
    simp only [submissions, List.flatMap_append]
    change submissions (stream r 0) (rs608RemoteSteps r (L - 1)) ++ _ = _
    rw [sub_remote]
    simp [submit, stream]
  have hlat_eq : (rs609JoinUse L tma rows cols r).firstLater = some (act r "RS:612") := by
    unfold StreamJoinOrder.Use.firstLater rs609JoinUse
    dsimp only
    rw [hdrop]
    simp [submissions, submit, stream]
  have hnodup :
      ((rs609JoinUse L tma rows cols r).covered ++ (rs609JoinUse L tma rows cols r).firstLater.toList).Nodup := by
    rw [hcov_eq, hlat_eq, Option.toList_some, List.append_assoc]
    refine List.nodup_append.mpr ⟨hnodup_remote (L - 1), ?_, ?_⟩
    · simp [act]
    · intro a ha b hb eq
      subst eq
      obtain ⟨j, hj, hja⟩ := List.mem_flatMap.mp ha
      have hlt : j < L - 1 := List.mem_range.mp hj
      simp only [List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at hja hb
      rcases hja with hja | hja <;> rcases hb with ((hb | hb | hb) | hb) <;>
        (rw [hja] at hb; simp [act, intraPutAction] at hb; try omega)
  have hdist : stream r 0 ≠ stream r 1 := by
    intro h
    have := congrArg StreamId.id h
    simp [stream] at this
  refine ⟨rfl, rfl, hdist, hjoin, hnodup, ?_, ?_⟩
  · intro a ha
    rw [hcov_eq] at ha
    rcases List.mem_append.mp ha with ha | ha
    · obtain ⟨j, _, hja⟩ := List.mem_flatMap.mp ha
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hja
      rcases hja with rfl | rfl <;> rfl
    · simp only [List.mem_cons, List.not_mem_nil, or_false] at ha
      rcases ha with rfl | rfl | rfl <;> rfl
  · intro a ha
    rw [hlat_eq, Option.some.injEq] at ha
    subst ha
    rfl

/-! ### Part 2: Symbolic intra-node order `RS:573–579 → RS:608 → RS:612` -/

/-- Explicit symbolic intra-node happens-before edge `RS:573–579 → RS:608 → RS:612`:
for arbitrary `N`, `L ≥ 2`, nonempty shard `0 < rows * cols`, and either TMA or
non-TMA `ring_reduce`, every peer intra-node NVSHMEM put delivery `d` happens
before every `RS:612` `ring_reduce` reader CTA execution `k` on the destination
rank, under `.ownRank` reach and with zero trust assumptions. -/
theorem intra_delivery_hb_reduce {N L : Nat} {tma : Bool} {rows cols : Nat}
    {w : CellWrites} {init : DistState} {cs f}
    (run : Run (launch L N tma rows cols w) ((launch L N tma rows cols w).initial init) cs f)
    (fresh : ∀ q : Fin (L * N), (init.cell (marker q)).readAs .nat = some 0)
    (pos : 0 < rows * cols) (q : Fin (L * N)) (pid : Nat) {k : Nat}
    (hit : f.history[k]? = some (readerOcc tma rows cols pid q))
    (src : Fin (L * N)) (off : Fin (L - 1)) :
    ∃ d ticket : Nat,
      f.history[d]? = some (.delivered (T06.Nodes.sender src)
        (T06.Nodes.packet src off (rows * cols)) ticket) ∧
      ∀ p : Addr, p.space = .global q.val → HB (launch L N tma rows cols w) f.history p d k :=
  reader_order run fresh pos q pid hit src off

/-! ### Part 3: Indexing & discharging `ComposedIntraNode` across all `N` iterations -/

/-- Destination node reduced in outer loop iteration `step : Fin N` by source
node `m : Fin N`: `cur_node_id = (node_id + n + 1) % nnodes` (`RS:600`). -/
def curNode {N : Nat} (m step : Fin N) : Fin N :=
  ⟨(m.val + step.val + 1) % N, Nat.mod_lt _ (Nat.zero_lt_of_lt m.isLt)⟩

/-- Unique outer loop iteration `step : Fin N` at which source node `m` reduces
destination node `t`. -/
def stepFor {N : Nat} (m t : Fin N) : Fin N :=
  ⟨if m.val + 1 ≤ t.val then t.val - (m.val + 1) else N + t.val - (m.val + 1), by split <;> omega⟩

theorem curNode_stepFor {N : Nat} (m t : Fin N) : curNode m (stepFor m t) = t := by
  apply Fin.ext
  unfold curNode stepFor
  dsimp only
  split_ifs with h
  · rw [show m.val + (t.val - (m.val + 1)) + 1 = t.val by omega]
    exact Nat.mod_eq_of_lt t.isLt
  · rw [show m.val + (N + t.val - (m.val + 1)) + 1 = N + t.val by omega,
        Nat.add_mod_left]
    exact Nat.mod_eq_of_lt t.isLt

theorem stepFor_curNode {N : Nat} (m step : Fin N) : stepFor m (curNode m step) = step := by
  apply Fin.ext
  unfold curNode stepFor
  dsimp only
  by_cases h : m.val + step.val + 1 < N
  · have hm : (m.val + step.val + 1) % N = m.val + step.val + 1 := Nat.mod_eq_of_lt h
    simp only [hm, show m.val + 1 ≤ m.val + step.val + 1 by omega, ↓reduceIte]
    omega
  · have hm : (m.val + step.val + 1) % N = m.val + step.val + 1 - N := by
      rw [Nat.mod_eq_sub_mod (by omega), Nat.mod_eq_of_lt (by omega)]
    simp only [hm, show ¬ (m.val + 1 ≤ m.val + step.val + 1 - N) by omega, ↓reduceIte]
    omega

theorem stepFor_remote {N : Nat} (m : Fin N) (i : Fin (N - 1)) :
    (stepFor m (T06.Nodes.remote m i)).val = i.val := by
  have h : T06.Nodes.remote m i = curNode m ⟨i.val, by omega⟩ := by
    apply Fin.ext
    simp only [T06.Nodes.remote, curNode]
    congr 1
    omega
  rw [h, stepFor_curNode]

theorem stepFor_self {N : Nat} (m : Fin N) :
    (stepFor m m).val = N - 1 := by
  unfold stepFor
  dsimp only
  rw [if_neg (by omega)]
  omega

/-- Row-major coordinate decoding inverse to `ShardReaders.index`. -/
def coordOf {rows cols : Nat} (j : Fin (rows * cols)) : Coordinate rows cols :=
  (@finProdFinEquiv rows cols).symm j

theorem index_eq_finProd {rows cols : Nat} (u : Coordinate rows cols) :
    index u = finProdFinEquiv u := by
  apply Fin.ext
  simp only [index, offset, finProdFinEquiv, Equiv.coe_fn_mk]
  rw [Nat.add_comm, Nat.mul_comm]

theorem coordOf_index {rows cols : Nat} (u : Coordinate rows cols) :
    coordOf (index u) = u := by
  rw [index_eq_finProd, coordOf]
  exact Equiv.symm_apply_apply _ _

theorem index_coordOf {rows cols : Nat} (j : Fin (rows * cols)) :
    index (coordOf j) = j := by
  rw [index_eq_finProd, coordOf]
  exact Equiv.apply_symm_apply _ _

/-- Intra-node input word assignment for outer loop iteration `step : Fin N` on
the rank-transposed `L * N` grid. For transposed rank `q = transposeRank (rankAt n k)`
(node `n`, local rank `k`) and sender local rank `s : Fin L`, the word is the
global input `x (rankAt n s) (rankAt (curNode n step) k) (coordOf j)`. -/
def intraWords {N L rows cols : Nat} (x : GlobalWords N L rows cols) (step : Fin N) :
    Fin (L * N) → Fin L → Fin (rows * cols) → Word :=
  fun q s j =>
    let srcNode : Fin N := T06.Nodes.localRank q
    let dstLocal : Fin L := T06.Nodes.node q
    let dstNode : Fin N := curNode srcNode step
    x (T06.Nodes.rankAt srcNode s) (T06.Nodes.rankAt dstNode dstLocal) (coordOf j)

/-- BF16 words produced by the completed intra-node `RS:612` reductions and
staged into `rs_per_node` / `p2p` for the K20 inter-node suffix. -/
def reducedIntraWords {N L rows cols : Nat} (x : GlobalWords N L rows cols) :
    Fin (N * L) → Fin N → Fin (rows * cols) → Word :=
  fun r n j =>
    addWords ((senders (T06.Nodes.localRank r)).map fun s =>
      x (T06.Nodes.rankAt n s) r (coordOf j))

/-- Initial-state contract for outer iteration `step : Fin N` of the repaired
intra-node scatter-put + `RS:608` + `RS:612` launch. -/
abbrev IntraValidInit {N L : Nat} (rows cols : Nat) (x : GlobalWords N L rows cols)
    (step : Fin N) (init : DistState) : Prop :=
  ValidInit (N := L) (L := N) rows cols init (intraWords x step)

/-- Staging handoff from the `N` completed intra-node `RS:612` runs `fIntra`
into the inter-node K20 suffix initial state `initInter`:
- fresh zero stream markers on all `N * L` ranks;
- each remote `rs_per_node` slice (`i : Fin (N - 1)`) holds the exact BF16 cell
  written by `RS:612` during iteration `stepFor (node r) (remote (node r) i)`;
- each own `p2p` slice holds the exact BF16 cell written by `RS:612` during the
  final iteration `stepFor (node r) (node r)` (copied locally at `RS:620`). -/
structure IntraToInterHandoff (N L rows cols : Nat)
    (fIntra : Fin N → Config Nat) (initInter : DistState) : Prop where
  fresh : ∀ r : Fin (N * L), (initInter.cell (marker r)).readAs .nat = some 0
  remoteSlice : ∀ (r : Fin (N * L)) (i : Fin (N - 1)) (u : Coordinate rows cols),
    readBF16 (initInter.cell (T06.Nodes.source r i (rows * cols) (index u))) =
      readBF16 ((fIntra (stepFor (T06.Nodes.node r) (T06.Nodes.remote (T06.Nodes.node r) i))).mem.cell
        (T06.Nodes.Readers.output (transposeRank r) (offset u)))
  ownSlice : ∀ (r : Fin (N * L)) (u : Coordinate rows cols),
    readBF16 (initInter.cell (T06.Nodes.Readers.slot r (T06.Nodes.node r) (rows * cols) (index u))) =
      readBF16 ((fIntra (stepFor (T06.Nodes.node r) (T06.Nodes.node r))).mem.cell
        (T06.Nodes.Readers.output (transposeRank r) (offset u)))

/-- Every completed intra-node run `fIntra` produces the exact `reducedIntraWords`
at every rank, node, and coordinate. -/
theorem completed_intra_readback {N L rows cols : Nat} {tma : Bool} {w : CellWrites}
    {x : GlobalWords N L rows cols} {initIntra : Fin N → DistState}
    {csIntra : Fin N → Schedule} {fIntra : Fin N → Config Nat}
    (validIntra : ∀ step : Fin N, IntraValidInit rows cols x step (initIntra step))
    (runIntra : ∀ step : Fin N,
      Run (launch L N tma rows cols w) ((launch L N tma rows cols w).initial (initIntra step))
        (csIntra step) (fIntra step))
    (doneIntra : ∀ step : Fin N, Complete (fIntra step))
    (r : Fin (N * L)) (n : Fin N) (u : Coordinate rows cols) :
    readBF16 ((fIntra (stepFor n (T06.Nodes.node r))).mem.cell
      (T06.Nodes.Readers.output (transposeRank (T06.Nodes.rankAt n (T06.Nodes.localRank r))) (offset u))) =
      some (reducedIntraWords x r n (index u)) := by
  let step := stepFor n (T06.Nodes.node r)
  let q := transposeRank (T06.Nodes.rankAt n (T06.Nodes.localRank r))
  have h := (completed_words (runIntra step) (validIntra step) (doneIntra step)).1 q u
  rw [h]
  congr 1
  unfold reducedIntraWords
  have hnode : T06.Nodes.node q = T06.Nodes.localRank r := by
    simp [q, node_transposeRank, T06.Nodes.localRank_rankAt]
  have hloc : T06.Nodes.localRank q = n := by
    simp [q, localRank_transposeRank, T06.Nodes.node_rankAt]
  rw [hnode]
  congr 1
  apply List.map_congr_left
  intro s _
  unfold intraWords
  simp [hloc, hnode, step, curNode_stepFor, T06.Nodes.rankAt_node_localRank]

/-- **Discharging `ComposedIntraNode`:** any family of completed intra-node runs
on the repaired scatter-put + `RS:608` + `RS:612` launch constructs the full
`ComposedIntraNode` certificate required by `K20Suffix.k20_suffix_s7`. -/
theorem discharged_composed_intra_node {N L rows cols : Nat} {tma : Bool} {w : CellWrites}
    (x : GlobalWords N L rows cols) (value : GlobalValues N L rows cols)
    (finite : ∀ s d u, (x s d u).toRat? = some (value s d u))
    (localExact : LocalExact value)
    {initIntra : Fin N → DistState} {csIntra : Fin N → Schedule} {fIntra : Fin N → Config Nat}
    (validIntra : ∀ step : Fin N, IntraValidInit rows cols x step (initIntra step))
    (runIntra : ∀ step : Fin N,
      Run (launch L N tma rows cols w) ((launch L N tma rows cols w).initial (initIntra step))
        (csIntra step) (fIntra step))
    (doneIntra : ∀ step : Fin N, Complete (fIntra step)) :
    Nonempty (ComposedIntraNode rows cols x (reducedIntraWords x)) := by
  let cellVal (n t : Fin N) (p : Addr) : MemCell :=
    match p.space, p.region with
    | .global k, "output" =>
      if hk : k < L then
        let q := transposeRank (T06.Nodes.rankAt n ⟨k, hk⟩)
        match (readBF16 ((fIntra (stepFor n t)).mem.cell (T06.Nodes.Readers.output q p.offset))).bind
            FP.Value.toRat? with
        | some v => finiteCell (v : ℝ)
        | none => .of .nat 0
      else .of .nat 0
    | _, _ => .of .nat 0
  let mkState (n t : Fin N) : DistState :=
    { numRanks := L, context := (DistState.single default).context, cell := cellVal n t }
  refine ⟨{
    intraMem := mkState
    intraPost := ?_
    fromIntra := ?_
  }⟩
  · intro n t k u
    let r : Fin (N * L) := T06.Nodes.rankAt t k
    have hnr : T06.Nodes.node r = t := T06.Nodes.node_rankAt t k
    have hlr : T06.Nodes.localRank r = k := T06.Nodes.localRank_rankAt t k
    have hread := completed_intra_readback validIntra runIntra doneIntra r n u
    rw [hnr, hlr] at hread
    have hslice (s : Fin L) :
        intraNodeSlice x n t s (finProdFinEquiv (k, u.1), u.2) = x (T06.Nodes.rankAt n s) r u := by
      unfold intraNodeSlice
      simp [Equiv.symm_apply_apply, r]
    have hword :
        addWords ((senders k).map fun s => intraNodeSlice x n t s (finProdFinEquiv (k, u.1), u.2)) =
          reducedIntraWords x r n (index u) := by
      unfold reducedIntraWords
      rw [hlr]
      congr 1
      apply List.map_congr_left
      intro s _
      rw [hslice s, coordOf_index]
    have hexact :
        (reducedIntraWords x r n (index u)).toRat? =
          some (T06.FinalOutput.nodeFold (nodes := N) (locals := L) (fun q => value q r u) r n) := by
      unfold reducedIntraWords
      have := words_exact (fun s => x (T06.Nodes.rankAt n s) r u)
        (fun s => value (T06.Nodes.rankAt n s) r u) (senders (T06.Nodes.localRank r))
        (fun s => finite _ _ _) (localExact r u n)
      simpa [coordOf_index, T06.FinalOutput.nodeFold] using this
    rw [hword]
    change ((reducedIntraWords x r n (index u)).toRat?).map (fun v : Rat => finiteCell (v : ℝ)) =
      some (cellVal n t (outputSlot k u.1 u.2))
    simp only [cellVal, outputSlot, k.isLt, ↓reduceDIte]
    change _ = some (match (readBF16 ((fIntra (stepFor n t)).mem.cell
        (T06.Nodes.Readers.output (transposeRank (T06.Nodes.rankAt n k)) (offset u)))).bind
        FP.Value.toRat? with | some v => finiteCell (v : ℝ) | none => .of .nat 0)
    rw [hread, Option.bind_some, hexact]
    rfl
  · intro r n u
    have hread := completed_intra_readback validIntra runIntra doneIntra r n u
    have hexact :
        (reducedIntraWords x r n (index u)).toRat? =
          some (T06.FinalOutput.nodeFold (nodes := N) (locals := L) (fun q => value q r u) r n) := by
      unfold reducedIntraWords
      have := words_exact (fun s => x (T06.Nodes.rankAt n s) r u)
        (fun s => value (T06.Nodes.rankAt n s) r u) (senders (T06.Nodes.localRank r))
        (fun s => finite _ _ _) (localExact r u n)
      simpa [coordOf_index, T06.FinalOutput.nodeFold] using this
    change ((reducedIntraWords x r n (index u)).toRat?).map (fun v : Rat => finiteCell (v : ℝ)) =
      some (cellVal n (T06.Nodes.node r) (outputSlot (T06.Nodes.localRank r) u.1 u.2))
    simp only [cellVal, outputSlot, (T06.Nodes.localRank r).isLt, ↓reduceDIte]
    change _ = some (match (readBF16 ((fIntra (stepFor n (T06.Nodes.node r))).mem.cell
        (T06.Nodes.Readers.output (transposeRank (T06.Nodes.rankAt n (T06.Nodes.localRank r))) (offset u)))).bind
        FP.Value.toRat? with | some v => finiteCell (v : ℝ) | none => .of .nat 0)
    rw [hread, Option.bind_some, hexact]
    rfl

/-- Any inter-node initial state matching `IntraToInterHandoff` against completed
intra-node runs satisfies `ValidInit` for `reducedIntraWords x`. -/
theorem handoff_valid_init {N L rows cols : Nat} {tma : Bool} {w : CellWrites}
    {x : GlobalWords N L rows cols} {initIntra : Fin N → DistState}
    {csIntra : Fin N → Schedule} {fIntra : Fin N → Config Nat} {initInter : DistState}
    (validIntra : ∀ step : Fin N, IntraValidInit rows cols x step (initIntra step))
    (runIntra : ∀ step : Fin N,
      Run (launch L N tma rows cols w) ((launch L N tma rows cols w).initial (initIntra step))
        (csIntra step) (fIntra step))
    (doneIntra : ∀ step : Fin N, Complete (fIntra step))
    (handoff : IntraToInterHandoff N L rows cols fIntra initInter) :
    ValidInit rows cols initInter (reducedIntraWords x) where
  fresh := handoff.fresh
  srcAt r i j := by
    have hu := index_coordOf j
    rw [← hu]
    have hrem := handoff.remoteSlice r i (coordOf j)
    have hread := completed_intra_readback validIntra runIntra doneIntra
      (T06.Nodes.peer r i) (T06.Nodes.node r) (coordOf j)
    rw [T06.Nodes.peer_node, T06.Nodes.peer_localRank, T06.Nodes.rankAt_node_localRank] at hread
    exact hrem.trans hread
  ownAt r j := by
    have hu := index_coordOf j
    rw [← hu]
    have hown := handoff.ownSlice r (coordOf j)
    have hread := completed_intra_readback validIntra runIntra doneIntra
      r (T06.Nodes.node r) (coordOf j)
    rw [T06.Nodes.rankAt_node_localRank] at hread
    exact hown.trans hread

/-- Non-vacuity of the intra-to-inter staging handoff: for any completed
intra-node runs `fIntra`, a physical `DistState` satisfying `IntraToInterHandoff`
exists (built directly by placing each completed `RS:612` output cell into the
corresponding `rs_per_node` / `p2p` slice and zeroing stream markers). -/
theorem exists_handoff_state {N L rows cols : Nat}
    (fIntra : Fin N → Config Nat) :
    ∃ initInter : DistState,
      IntraToInterHandoff N L rows cols fIntra initInter := by
  let size := rows * cols
  let cellAt (p : Addr) : MemCell :=
    match p.space, p.region with
    | .global _, "T06.final.stream" => .of .nat 0
    | .global rk, "rs_per_node" =>
      if hr : rk < N * L then
        let r : Fin (N * L) := ⟨rk, hr⟩
        if hsz : 0 < size then
          let dstIdx := p.offset / size
          let off := p.offset % size
          if hd : dstIdx < N then
            (fIntra (stepFor (T06.Nodes.node r) ⟨dstIdx, hd⟩)).mem.cell
              (T06.Nodes.Readers.output (transposeRank r) off)
          else .of .nat 0
        else .of .nat 0
      else .of .nat 0
    | .global rk, "p2p" =>
      if hr : rk < N * L then
        let r : Fin (N * L) := ⟨rk, hr⟩
        if hsz : 0 < size then
          let off := p.offset % size
          (fIntra (stepFor (T06.Nodes.node r) (T06.Nodes.node r))).mem.cell
            (T06.Nodes.Readers.output (transposeRank r) off)
        else .of .nat 0
      else .of .nat 0
    | _, _ => .of .nat 0
  let initInter : DistState :=
    { numRanks := N * L, context := (DistState.single default).context, cell := cellAt }
  refine ⟨initInter, ?_, ?_, ?_⟩
  · intro r
    rfl
  · intro r i u
    rcases r with ⟨rk, hr⟩
    have hpos : 0 < rows * cols := Nat.zero_lt_of_lt (index u).isLt
    have hdiv : ((T06.Nodes.remote (T06.Nodes.node ⟨rk, hr⟩) i).val * (rows * cols) + (index u).val) / (rows * cols) =
        (T06.Nodes.remote (T06.Nodes.node ⟨rk, hr⟩) i).val := by
      rw [Nat.mul_comm, Nat.mul_add_div hpos, Nat.div_eq_of_lt (index u).isLt, Nat.add_zero]
    have hmod : ((T06.Nodes.remote (T06.Nodes.node ⟨rk, hr⟩) i).val * (rows * cols) + (index u).val) % (rows * cols) =
        offset u := by
      rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt (index u).isLt]; rfl
    simp only [initInter, cellAt, size, T06.Nodes.source, hr, hpos, ↓reduceDIte, hdiv, hmod,
      (T06.Nodes.remote (T06.Nodes.node ⟨rk, hr⟩) i).isLt]
  · intro r u
    rcases r with ⟨rk, hr⟩
    have hpos : 0 < rows * cols := Nat.zero_lt_of_lt (index u).isLt
    have hmod : ((T06.Nodes.node ⟨rk, hr⟩).val * (rows * cols) + (index u).val) % (rows * cols) = offset u := by
      rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt (index u).isLt]; rfl
    simp only [initInter, cellAt, size, T06.Nodes.Readers.slot, hr, hpos, ↓reduceDIte, hmod]

/-! ### Part 4: Main symbolic theorem (`ComposedIntraNode` discharged) -/

/-- Signed (#2621, owner list 81 item 8, 2026-12-25; FrozenStatements data row 463, a tutorial row
outside the main result).
**Main #2621 theorem (option (ii), fully symbolic in `N ≥ 2`, `L ≥ 2`,
`rows × cols`, `tma : Bool`):** on the repaired 3-change T08 full-mesh variant
(`reduce_scatter_mesh_put_fixed.py`), `ComposedIntraNode` is **discharged**
(no longer a premise).

Uses ONLY `same_rank_stream_join_order` (zero new trust assumptions beyond
`K20Suffix.k20_suffix_s7`). -/
theorem k20_repaired_full_s7 {N L : Nat} (hn : 2 ≤ N) (hl : 2 ≤ L)
    {tma : Bool} {rows cols : Nat} {w : CellWrites}
    (x : GlobalWords N L rows cols) (value : GlobalValues N L rows cols)
    (finite : ∀ s d u, (x s d u).toRat? = some (value s d u))
    (localExact : LocalExact value)
    (nodeExact : NodeExact value)
    (initIntra : Fin N → DistState)
    (validIntra : ∀ step : Fin N, IntraValidInit rows cols x step (initIntra step))
    (order : ∀ k ∈ world N L tma rows cols, ∀ u ∈ k.joins, StreamJoinOrder.ordered u) :
    let lIntra := launch L N tma rows cols w
    let lInter := launch N L tma rows cols w
    -- (1) Repaired RS:573 intra-node put quotation emits intraPacket, which relabels to T06.Nodes.packet
    (∀ (r : Fin (N * L)) (i : Fin (L - 1)),
      intraSourceCut r i rows cols = some (some (.initiate (intraPacket r i (rows * cols)))) ∧
      relabelTransfer N L (intraPacket r i (rows * cols)) =
        T06.Nodes.packet (N := L) (L := N) (transposeRank r) i (rows * cols)) ∧
    -- (2) RS:608 barrier admission (zero joins) & RS:609 join admission
    (∀ (step : Fin N) cs f, Run lIntra (lIntra.initial (initIntra step)) cs f →
      ∀ q : Fin (L * N),
        (rs608Call L tma rows cols q.val).RunAdmitted (rs608World N L tma rows cols)
          (rs608Issued L) round lIntra f.history) ∧
    (∀ r : Fin (N * L), (rs609JoinUse L tma rows cols r.val).Admitted) ∧
    -- (3) Explicit intra-node order RS:573–579 → RS:608 → RS:612
    (0 < rows * cols → ∀ (step : Fin N) cs f, Run lIntra (lIntra.initial (initIntra step)) cs f →
      ∀ (q : Fin (L * N)) (pid k : Nat),
        f.history[k]? = some (readerOcc tma rows cols pid q) →
        ∀ (src : Fin (L * N)) (off : Fin (L - 1)),
          ∃ d ticket : Nat,
            f.history[d]? = some (.delivered (T06.Nodes.sender src)
              (T06.Nodes.packet src off (rows * cols)) ticket) ∧
            ∀ p : Addr, p.space = .global q.val → HB lIntra f.history p d k) ∧
    -- (4) Full S4 intra-node judgments for all N iterations
    (∀ step : Fin N,
      ImplementsAll lIntra (initIntra step) (fun f =>
        (∀ (q : Fin (L * N)) (v : Coordinate rows cols),
          readBF16 (f.mem.cell (T06.Nodes.Readers.output q (offset v))) =
            some (addWords ((senders (T06.Nodes.node q)).map fun s =>
              intraWords x step q s (index v)))) ∧
        (∀ p, (∀ q : Fin (L * N), p ≠ marker q) →
          (∀ (q : Fin (L * N)) (i : Fin (L - 1)) (j : Fin (rows * cols)),
            p ≠ T06.Nodes.dest q i (rows * cols) j) →
          (∀ (q : Fin (L * N)) (v : Coordinate rows cols),
            p ≠ T06.Nodes.Readers.output q (offset v)) →
          f.mem.cell p = (initIntra step).cell p)) ∧
      CanCompleteFromEveryPrefix lIntra (initIntra step) ∧
      Completes lIntra (initIntra step)) ∧
    -- (5) Discharged ComposedIntraNode + full K20 → RS:815 → RS:818 S7 suffix
    (∀ (csIntra : Fin N → Schedule) (fIntra : Fin N → Config Nat),
      (∀ step : Fin N, Run lIntra (lIntra.initial (initIntra step)) (csIntra step) (fIntra step)) →
      (∀ step : Fin N, Complete (fIntra step)) →
      ∀ initInter : DistState,
        IntraToInterHandoff N L rows cols fIntra initInter →
        (∀ (r : Fin (N * L)) (i : Fin (N - 1)),
          K20Suffix.sourceCut r i rows cols = some (some (.initiate (T06.Nodes.packet r i (rows * cols))))) ∧
        (∀ cs f, Run lInter (lInter.initial initInter) cs f → ∀ r : Fin (N * L),
          (call N tma rows cols r.val).RunAdmitted (world N L tma rows cols) (issued N) round lInter f.history) ∧
        ImplementsAll lInter initInter (fun f =>
          (∀ (r : Fin (N * L)) (v : Coordinate rows cols), observation f r v = some (reference value r v)) ∧
          (∀ p, (∀ r : Fin (N * L), p ≠ marker r) →
            (∀ (r : Fin (N * L)) (i : Fin (N - 1)) (j : Fin (rows * cols)),
              p ≠ T06.Nodes.dest r i (rows * cols) j) →
            (∀ (r : Fin (N * L)) (v : Coordinate rows cols),
              p ≠ T06.Nodes.Readers.output r (offset v)) →
            f.mem.cell p = initInter.cell p)) ∧
        CanCompleteFromEveryPrefix lInter initInter ∧ Completes lInter initInter) := by
  refine ⟨fun r i => ⟨intra_emitted_general r i rows cols,
            relabelTransfer_intraPacket r i (rows * cols)⟩,
          fun _ _ _ run q => rs608_run_admitted hl q run,
          fun r => rs609_join_admitted L hl tma rows cols r.val,
          fun hpos step _ _ run q pid k hit src off =>
            intra_delivery_hb_reduce run (validIntra step).fresh hpos q pid hit src off,
          fun step => whole_grid_implements_all (validIntra step),
          ?_⟩
  intro csIntra fIntra runIntra doneIntra initInter handoff
  obtain ⟨composed⟩ := discharged_composed_intra_node x value finite localExact validIntra runIntra doneIntra
  have validInter := handoff_valid_init validIntra runIntra doneIntra handoff
  exact K20Suffix.k20_suffix_s7 hn x value finite localExact nodeExact composed validInter order

/-! ### Part 5: Non-vacuity premise witness (`N = 2, L = 2, rows = 1, cols = 1`) -/

private def witnessRat (s d : Fin 4) : Rat := ((s.val + 1 + d.val : Nat) : Rat)

private def witnessWord (s d : Fin 4) : Word :=
  FP.Value.ofBits .bf16 (match s.val + 1 + d.val with
    | 1 => 0x3f80
    | 2 => 0x4000
    | 3 => 0x4040
    | 4 => 0x4080
    | 5 => 0x40a0
    | 6 => 0x40c0
    | _ => 0x40e0)

private theorem witnessWord_toRat (s d : Fin 4) :
    (witnessWord s d).toRat? = some (witnessRat s d) := by
  fin_cases s <;> fin_cases d <;> decide +kernel

private def witnessGlobalWords : GlobalWords 2 2 1 1 :=
  fun s d _ => witnessWord s d

private def witnessGlobalValues : GlobalValues 2 2 1 1 :=
  fun s d _ => witnessRat s d

private theorem witness_finite :
    ∀ s d u, (witnessGlobalWords s d u).toRat? = some (witnessGlobalValues s d u) := by
  intro s d u
  exact witnessWord_toRat s d

private theorem witness_localExact : LocalExact witnessGlobalValues := by
  intro r u n
  obtain ⟨i, j⟩ := u
  fin_cases r <;> fin_cases i <;> fin_cases j <;> fin_cases n <;>
    refine ⟨?_, trivial⟩ <;> intro z <;> cases z <;> decide +kernel

private theorem witness_nodeExact : NodeExact witnessGlobalValues := by
  intro r u
  obtain ⟨i, j⟩ := u
  fin_cases r <;> fin_cases i <;> fin_cases j <;>
    refine ⟨?_, trivial⟩ <;> intro z <;> cases z <;> decide +kernel

private theorem witness_reference (r : Fin 4) :
    reference witnessGlobalValues r (⟨0, by decide⟩, ⟨0, by decide⟩) =
      ((10 + 4 * r.val : Nat) : ℝ) := by
  have h1 : reference witnessGlobalValues r (⟨0, by decide⟩, ⟨0, by decide⟩) =
      (((VeriTile.Tests.T06Order.order (nodes := 2) (locals := 2) r).eval
        (fun s => witnessRat s r) : Rat) : ℝ) := by
    unfold reference reduceScatter
    have hfun : (fun q => tensor witnessGlobalValues q
        (finProdFinEquiv (r, (⟨0, by decide⟩ : Fin 1)), (⟨0, by decide⟩ : Fin 1))) =
        (fun q => (witnessRat q r : ℝ)) := by
      funext q
      simp [tensor, witnessGlobalValues]
    rw [hfun]
    have hcast : ∀ (t : VeriTile.Dist.ReduceOrder (Fin (2 * 2))),
        t.eval (fun q => (witnessRat q r : ℝ)) = ((t.eval (fun s => witnessRat s r) : Rat) : ℝ) := by
      intro t
      induction t with
      | zero => simp [VeriTile.Dist.ReduceOrder.eval]
      | input s => simp [VeriTile.Dist.ReduceOrder.eval]
      | add t1 t2 ih1 ih2 => simp [VeriTile.Dist.ReduceOrder.eval, ih1, ih2]
    exact hcast (VeriTile.Tests.T06Order.order (nodes := 2) (locals := 2) r)
  rw [h1]
  have hq : (VeriTile.Tests.T06Order.order (nodes := 2) (locals := 2) r).eval
      (fun s => witnessRat s r) = ((10 + 4 * r.val : Nat) : Rat) := by
    fin_cases r <;> decide +kernel
  rw [hq]
  norm_cast

private def witnessInitIntra (step : Fin 2) : DistState where
  numRanks := 4
  context := (DistState.single default).context
  cell p :=
    match p.space, p.region with
    | .global _, "T06.final.stream" => .of .nat 0
    | .global rk, "rs_per_node" =>
      if h : rk < 4 then
        let q : Fin (2 * 2) := ⟨rk, h⟩
        let i : Fin (2 - 1) := ⟨0, by decide⟩
        if p.offset = (T06.Nodes.remote (T06.Nodes.node q) i).val * 1 + 0 then
          bf16Payload (intraWords witnessGlobalWords step (T06.Nodes.peer q i) (T06.Nodes.node q) ⟨0, by decide⟩)
        else .of .nat 0
      else .of .nat 0
    | .global rk, "p2p" =>
      if h : rk < 4 then
        let q : Fin (2 * 2) := ⟨rk, h⟩
        if p.offset = (T06.Nodes.node q).val * 1 + 0 then
          bf16Payload (intraWords witnessGlobalWords step q (T06.Nodes.node q) ⟨0, by decide⟩)
        else .of .nat 0
      else .of .nat 0
    | _, _ => .of .nat 0

private theorem witness_validIntra (step : Fin 2) :
    IntraValidInit 1 1 witnessGlobalWords step (witnessInitIntra step) where
  fresh q := rfl
  srcAt q i j := by
    have hq : q.val < 4 := q.isLt
    have hi : i = ⟨0, by decide⟩ := Fin.ext (by omega)
    have hj : j = ⟨0, by decide⟩ := Fin.ext (by omega)
    subst hi; subst hj
    simp only [witnessInitIntra, T06.Nodes.source, hq, ↓reduceDIte, ↓reduceIte]
    exact read_written_word _
  ownAt q j := by
    have hq : q.val < 4 := q.isLt
    have hj : j = ⟨0, by decide⟩ := Fin.ext (by omega)
    subst hj
    simp only [witnessInitIntra, T06.Nodes.Readers.slot, hq, ↓reduceDIte, ↓reduceIte]
    exact read_written_word _

/-- **Non-vacuity premise witness (`N = 2, L = 2, rows = 1, cols = 1, tma = false`):**
constructs concrete nonzero BF16 inputs on all 4 ranks (2 nodes × 2 local ranks),
discharges every non-trust premise of `k20_repaired_full_s7`, builds concrete
completed intra-node runs and a physical `IntraToInterHandoff` state, and
exhibits a race-free completed inter-node run whose observations equal the exact
S7 sums `10, 14, 18, 22` across ranks `0, 1, 2, 3`. -/
theorem k20_repaired_nonvacuity_witness
    (order : ∀ k ∈ world 2 2 Bool.false 1 1, ∀ u ∈ k.joins, StreamJoinOrder.ordered u) :
    ∃ (initInter : DistState) (cs : Schedule) (f : Config Nat),
      let lInter := launch 2 2 Bool.false 1 1 VeriTile.Tests.FetchAddObservation.putCellWrites
      Run lInter (lInter.initial initInter) cs f ∧
      Complete f ∧
      ¬ DataRace lInter f.history ∧
      observation (N := 2) (L := 2) (rows := 1) (cols := 1) f ⟨0, by decide⟩ (⟨0, by decide⟩, ⟨0, by decide⟩) = some (10 : ℝ) ∧
      observation (N := 2) (L := 2) (rows := 1) (cols := 1) f ⟨1, by decide⟩ (⟨0, by decide⟩, ⟨0, by decide⟩) = some (14 : ℝ) ∧
      observation (N := 2) (L := 2) (rows := 1) (cols := 1) f ⟨2, by decide⟩ (⟨0, by decide⟩, ⟨0, by decide⟩) = some (18 : ℝ) ∧
      observation (N := 2) (L := 2) (rows := 1) (cols := 1) f ⟨3, by decide⟩ (⟨0, by decide⟩, ⟨0, by decide⟩) = some (22 : ℝ) := by
  have hfull := k20_repaired_full_s7 (N := 2) (L := 2) (by decide) (by decide)
    (tma := Bool.false) (rows := 1) (cols := 1) (w := VeriTile.Tests.FetchAddObservation.putCellWrites)
    witnessGlobalWords witnessGlobalValues witness_finite witness_localExact witness_nodeExact
    witnessInitIntra witness_validIntra order
  have hcomp0 := (hfull.2.2.2.2.1 ⟨0, by decide⟩).2.2
  have hcomp1 := (hfull.2.2.2.2.1 ⟨1, by decide⟩).2.2
  obtain ⟨cs0, f0, run0, done0, _⟩ := hcomp0
  obtain ⟨cs1, f1, run1, done1, _⟩ := hcomp1
  let csIntra : Fin 2 → Schedule := fun s => if s.val = 0 then cs0 else cs1
  let fIntra : Fin 2 → Config Nat := fun s => if s.val = 0 then f0 else f1
  have hRunIntra : ∀ step : Fin 2,
      Run (launch 2 2 Bool.false 1 1 VeriTile.Tests.FetchAddObservation.putCellWrites)
        ((launch 2 2 Bool.false 1 1 VeriTile.Tests.FetchAddObservation.putCellWrites).initial
          (witnessInitIntra step)) (csIntra step) (fIntra step) := by
    intro step; fin_cases step
    · exact run0
    · exact run1
  have hDoneIntra : ∀ step : Fin 2, Complete (fIntra step) := by
    intro step; fin_cases step
    · exact done0
    · exact done1
  obtain ⟨initInter, handoff⟩ :=
    exists_handoff_state (N := 2) (L := 2) (rows := 1) (cols := 1) fIntra
  have inter := hfull.2.2.2.2.2 csIntra fIntra hRunIntra hDoneIntra initInter handoff
  obtain ⟨cs, f, run, done, drf⟩ := inter.2.2.2.2
  have hobs := (inter.2.2.1.2 cs f run done).1
  refine ⟨initInter, cs, f, run, done, drf, ?_, ?_, ?_, ?_⟩
  · rw [hobs ⟨0, by decide⟩ (⟨0, by decide⟩, ⟨0, by decide⟩), witness_reference ⟨0, by decide⟩]
    norm_num
  · rw [hobs ⟨1, by decide⟩ (⟨0, by decide⟩, ⟨0, by decide⟩), witness_reference ⟨1, by decide⟩]
    norm_num
  · rw [hobs ⟨2, by decide⟩ (⟨0, by decide⟩, ⟨0, by decide⟩), witness_reference ⟨2, by decide⟩]
    norm_num
  · rw [hobs ⟨3, by decide⟩ (⟨0, by decide⟩, ⟨0, by decide⟩), witness_reference ⟨3, by decide⟩]
    norm_num

end

#axiomsClean rs608_joins_empty
/--
info: Trust assumptions used by rs608_joins_empty:
  none
-/
#guard_msgs in
#print_trust_assumptions rs608_joins_empty

#axiomsClean rs608_prefix_issues
/--
info: Trust assumptions used by rs608_prefix_issues:
  none
-/
#guard_msgs in
#print_trust_assumptions rs608_prefix_issues

#axiomsClean rs608_call_plan
/--
info: Trust assumptions used by rs608_call_plan:
  none
-/
#guard_msgs in
#print_trust_assumptions rs608_call_plan

#axiomsClean rs608_run_admitted
/--
info: Trust assumptions used by rs608_run_admitted:
  same_rank_stream_join_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions rs608_run_admitted

#axiomsClean rs609_join_admitted
/--
info: Trust assumptions used by rs609_join_admitted:
  none
-/
#guard_msgs in
#print_trust_assumptions rs609_join_admitted

#axiomsClean intra_delivery_hb_reduce
/--
info: Trust assumptions used by intra_delivery_hb_reduce:
  none
-/
#guard_msgs in
#print_trust_assumptions intra_delivery_hb_reduce

#axiomsClean discharged_composed_intra_node
/--
info: Trust assumptions used by discharged_composed_intra_node:
  none
-/
#guard_msgs in
#print_trust_assumptions discharged_composed_intra_node

#axiomsClean handoff_valid_init
/--
info: Trust assumptions used by handoff_valid_init:
  none
-/
#guard_msgs in
#print_trust_assumptions handoff_valid_init

#axiomsClean exists_handoff_state
/--
info: Trust assumptions used by exists_handoff_state:
  none
-/
#guard_msgs in
#print_trust_assumptions exists_handoff_state

#axiomsClean k20_repaired_full_s7
/--
info: Trust assumptions used by k20_repaired_full_s7:
  same_rank_stream_join_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions k20_repaired_full_s7

#axiomsClean k20_repaired_nonvacuity_witness
/--
info: Trust assumptions used by k20_repaired_nonvacuity_witness:
  same_rank_stream_join_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions k20_repaired_nonvacuity_witness

end VeriTile.Bench.T08.K20Repaired

#stmtSurfaceSubset VeriTile.Bench.T08.K20Repaired.k20_repaired_full_s7 ⊆
  [VeriTile.Bench.T05.BF16.Word, VeriTile.Bench.T05.BF16.addWords,
   VeriTile.Bench.T06.Nodes.Grid.GlobalValues, VeriTile.Bench.T06.Nodes.Grid.GlobalWords,
   VeriTile.Bench.T06.Nodes.Grid.LocalExact, VeriTile.Bench.T06.Nodes.Grid.NodeExact,
   VeriTile.Bench.T06.Nodes.Grid.call, VeriTile.Bench.T06.Nodes.Grid.issued,
   VeriTile.Bench.T06.Nodes.Grid.launch, VeriTile.Bench.T06.Nodes.Grid.marker,
   VeriTile.Bench.T06.Nodes.Grid.observation, VeriTile.Bench.T06.Nodes.Grid.readerOcc,
   VeriTile.Bench.T06.Nodes.Grid.reference, VeriTile.Bench.T06.Nodes.Grid.world,
   VeriTile.Bench.T06.Nodes.Readers.output, VeriTile.Bench.T06.Nodes.dest,
   VeriTile.Bench.T06.Nodes.node, VeriTile.Bench.T06.Nodes.packet, VeriTile.Bench.T06.Nodes.sender,
   VeriTile.Bench.T06.ShardReaders.index, VeriTile.Bench.T06.ShardReaders.offset,
   VeriTile.Bench.T06.WorldBarrier.round, VeriTile.Bench.T06.readBF16,
   VeriTile.Bench.T08.K20Repaired.IntraToInterHandoff,
   VeriTile.Bench.T08.K20Repaired.IntraValidInit, VeriTile.Bench.T08.K20Repaired.intraPacket,
   VeriTile.Bench.T08.K20Repaired.intraSourceCut, VeriTile.Bench.T08.K20Repaired.intraWords,
   VeriTile.Bench.T08.K20Repaired.relabelTransfer, VeriTile.Bench.T08.K20Repaired.rs608Call,
   VeriTile.Bench.T08.K20Repaired.rs608Issued, VeriTile.Bench.T08.K20Repaired.rs608World,
   VeriTile.Bench.T08.K20Repaired.rs609JoinUse, VeriTile.Bench.T08.K20Repaired.transposeRank,
   VeriTile.Bench.T08.K20Suffix.sourceCut, VeriTile.Dist.Addr, VeriTile.Dist.Addr.space,
   VeriTile.Dist.CanCompleteFromEveryPrefix, VeriTile.Dist.CellWrites, VeriTile.Dist.Complete,
   VeriTile.Dist.Completes, VeriTile.Dist.Config, VeriTile.Dist.Config.toMachine,
   VeriTile.Dist.DistState, VeriTile.Dist.DistState.cell, VeriTile.Dist.Event,
   VeriTile.Dist.Event.initiate, VeriTile.Dist.HB, VeriTile.Dist.HostBarrier.Call,
   VeriTile.Dist.HostBarrier.Call.RunAdmitted, VeriTile.Dist.HostBarrier.Call.joins,
   VeriTile.Dist.ImplementsAll, VeriTile.Dist.Launch, VeriTile.Dist.Launch.initial,
   VeriTile.Dist.Machine.history, VeriTile.Dist.Machine.mem, VeriTile.Dist.Occurrence,
   VeriTile.Dist.Occurrence.delivered, VeriTile.Dist.Run, VeriTile.Dist.Schedule,
   VeriTile.Dist.Space, VeriTile.Dist.Space.global, VeriTile.Dist.StreamJoinOrder.Use,
   VeriTile.Dist.StreamJoinOrder.Use.Admitted, VeriTile.Dist.StreamJoinOrder.ordered,
   VeriTile.Dist.Transfer, VeriTile.Tests.T05Pilot.Coordinate, VeriTile.Tests.T05Pilot.senders,
   VeriTile.Triton.FP.Format.bf16, VeriTile.Triton.FP.Value.toRat?, VeriTile.Triton.MemCell]
