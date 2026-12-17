import bench.dist.tutorials.T06.Proofs.Nodes.Barrier

/-! T06:398 on N nodes. Each of the N-1 K12 submissions has a distinct
offset. The T06:376 join brings them into the caller's prefix. Each proxy
waits once on every issuer, then joins the N·L-rank rendezvous. -/
namespace VeriTile.Bench.T06.Nodes.Grid
open VeriTile VeriTile.Dist
open VeriTile.Dist.HostBarrier
open VeriTile.Dist.CurrentStreamOrder (Action StreamId)
open VeriTile.Dist.StreamJoinOrder (HostStep submissions)
open VeriTile.Bench.T06.WorldBarrier (issuer arrive round)
open VeriTile.Bench.T06.WholeGrid (proxy proxyPid proxyPid_ne_zero)
set_option maxHeartbeats 1000000
set_option maxRecDepth 4000
open private act stream submit join from tests.lean.dist.HostBarrier

noncomputable section

private def k12 (r : Rank) (i : Nat) : Action := act r "T06:366" i

/-- Each remote iteration posts one blocking put from CTA 0. The final
iteration copies the local slice instead. -/
private def iteration (r : Rank) (i : Nat) (last : Action) : List HostStep :=
  [submit r 0 (act r "T06:294" i), submit r 0 (act r "T06:344" i),
   join r "T06:346" 0 1 i, submit r 1 (act r "T06:349" i), submit r 1 last]

private def remoteSteps (r : Rank) : Nat → List HostStep
  | 0 => [submit r 0 (act r "caller"), join r "T06:424" 0 1,
          submit r 0 (act r "T06:426"), join r "T06:390" 0 2]
  | i + 1 => remoteSteps r i ++ iteration r i (k12 r i)

private def beforeBarrier (N : Nat) (r : Rank) : List HostStep :=
  remoteSteps r (N-1) ++ iteration r (N-1) (act r "T06:360" (N-1)) ++ [join r "T06:376" 1 0]

def call (N : Nat) (tma : Bool) (rows cols : Nat) (r : Rank) : HostBarrier.Call :=
  ⟨r, stream r 0, "T06:398",
    beforeBarrier N r ++ [submit r 0 (act r "T06:398"), submit r 0 (act r "T06:406")],
    5*N+5, proxy tma rows cols r⟩

def world (N L : Nat) (tma : Bool) (rows cols : Nat) : List HostBarrier.Call :=
  (ranks N L).map (call N tma rows cols)

def issued (N : Nat) : Issued := fun x =>
  if x.site = "T06:366" ∧ x.occurrence < N-1 then [(issuer x.issuer.rankOf, 1)] else []

private theorem length_beforeBarrier (N : Nat) (hn : 2 ≤ N) (r : Rank) :
    (beforeBarrier N r).length = 5*N+5 := by
  have h (i : Nat) : (remoteSteps r i).length = 5*i+4 := by
    induction i with
    | zero => rfl
    | succ i ih => simp only [remoteSteps, List.length_append, ih, iteration, List.length_cons,
        List.length_nil]; omega
  simp only [beforeBarrier, List.length_append, h, iteration, List.length_cons, List.length_nil]
  omega

private theorem covered_extend (xs ys : List HostStep) (s : StreamId) (n : Nat) (h : n ≤ xs.length) :
    coveredAt (xs ++ ys) s n = coveredAt xs s n := by
  induction n generalizing s with
  | zero => rfl
  | succ n ih =>
    have hs (t : StreamId) := ih t (show n ≤ xs.length by omega)
    simp only [coveredAt, List.getElem?_append_left (show n < xs.length from h), hs]

private def isPut (a : Action) : Bool := decide (a.site = "T06:366")
private def puts (xs : List HostStep) (s : StreamId) :=
  (coveredAt xs s xs.length).filter isPut

private theorem puts_snoc (xs : List HostStep) (s : StreamId) (x : HostStep) :
    puts (xs ++ [x]) s = puts xs s ++
      ((submissions s [x]).filter isPut ++
        match x.join with
        | some j => if j.waiting = s then puts xs j.source else []
        | none => []) := by
  unfold puts
  rw [List.length_append, List.length_singleton, coveredAt, List.getElem?_append_right le_rfl,
    Nat.sub_self, List.getElem?_cons_zero, covered_extend xs [x] s _ le_rfl]
  simp only [List.filter_append]
  cases x.join with
  | none => simp
  | some j =>
    by_cases h : j.waiting = s <;> simp [h, covered_extend xs [x] j.source _ le_rfl]

private theorem puts_iteration (xs : List HostStep) (r i : Nat) (last : Action) :
    puts (xs ++ iteration r i last) (stream r 0) = puts xs (stream r 0) ∧
    puts (xs ++ iteration r i last) (stream r 1) =
      puts xs (stream r 1) ++ puts xs (stream r 0) ++ [last].filter isPut := by
  have form : xs ++ iteration r i last =
      xs ++ [submit r 0 (act r "T06:294" i)] ++ [submit r 0 (act r "T06:344" i)] ++
        [join r "T06:346" 0 1 i] ++ [submit r 1 (act r "T06:349" i)] ++ [submit r 1 last] := by
    simp [iteration]
  rw [form]
  simp only [puts_snoc]
  simp [submissions, submit, join, stream, isPut, act]

private theorem puts_prefix (r : Rank) (i : Nat) :
    puts (remoteSteps r i) (stream r 0) = [] ∧
    puts (remoteSteps r i) (stream r 1) = (List.range i).map (k12 r) := by
  induction i with
  | zero =>
    simp [remoteSteps, puts, coveredAt, submissions, submit, join, stream, act, isPut]
  | succ i ih =>
    rw [remoteSteps, (puts_iteration _ _ _ _).1, (puts_iteration _ _ _ _).2, ih.1, ih.2]
    simp [List.range_succ, k12, act, isPut]

private theorem puts_before (N : Nat) (r : Rank) :
    puts (beforeBarrier N r) (stream r 0) = (List.range (N-1)).map (k12 r) := by
  rw [beforeBarrier, puts_snoc]
  simp only [join, ↓reduceIte, (puts_iteration _ _ _ _).1, (puts_iteration _ _ _ _).2,
    (puts_prefix _ _).1, (puts_prefix _ _).2]
  simp [stream, submissions, isPut, act]

private theorem filter_dedup (xs : List Action) (h : (xs.filter isPut).Nodup) :
    xs.dedup.filter isPut = xs.filter isPut := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    by_cases p : isPut x = Bool.true
    · rw [List.filter_cons_of_pos p, List.nodup_cons] at h
      have hn : x ∉ xs := fun hm => h.1 (List.mem_filter.mpr ⟨hm, p⟩)
      rw [List.dedup_cons_of_notMem hn, List.filter_cons_of_pos p, ih h.2,
        List.filter_cons_of_pos p]
    · rw [List.filter_cons_of_neg p] at h
      rw [List.dedup_cons]
      split <;> simp [p, ih h]

private theorem issue_filter (N : Nat) (xs : List Action) :
    xs.flatMap (issued N) = (xs.filter isPut).flatMap (issued N) := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    by_cases p : x.site = "T06:366"
    · rw [List.filter_cons_of_pos (show isPut x = Bool.true by simp [isPut,p])]
      simp only [List.flatMap_cons, ih]
    · have no : issued N x = [] := by simp [issued,p]
      rw [List.filter_cons_of_neg (show ¬ isPut x = Bool.true by simp [isPut,p])]
      rw [List.flatMap_cons, no, List.nil_append, ih]

/-- The T06:376 join covers all distinct K12 submissions from T06:366.
The local copy at T06:360 adds no transfer. -/
theorem prefix_issues (N : Nat) (hn : 2 ≤ N) (tma : Bool) (rows cols : Nat) (r : Rank) :
    (call N tma rows cols r).covered.flatMap (issued N) =
      List.replicate (N-1) (issuer r, 1) := by
  let k := call N tma rows cols r
  let raw := coveredAt k.history k.stream k.callAt
  have puts_raw : raw.filter isPut = (List.range (N-1)).map (k12 r) := by
    dsimp only [raw, k, call]
    rw [← length_beforeBarrier N hn r, covered_extend _ _ _ _ le_rfl]
    exact puts_before N r
  have nodup : (raw.filter isPut).Nodup := by
    rw [puts_raw]
    exact List.nodup_range.map fun _ _ h => congrArg Action.occurrence h
  change raw.dedup.flatMap (issued N) = _
  rw [issue_filter, filter_dedup _ nodup, puts_raw]
  have counted (xs : List Nat) (h : ∀ i ∈ xs, i < N-1) :
      (xs.map (k12 r)).flatMap (issued N) = List.replicate xs.length (issuer r, 1) := by
    induction xs with
    | nil => rfl
    | cons i xs ih =>
      have lt := h i List.mem_cons_self
      rw [List.map_cons, List.flatMap_cons, ih (fun j hj => h j (List.mem_cons_of_mem _ hj))]
      simp [issued, k12, act, Agent.rankOf, lt, List.replicate_succ]
  rw [counted _ (fun _ hi => List.mem_range.mp hi), List.length_range]

private theorem dedup_issuer (a : Agent) (count : Nat) (positive : 0 < count) :
    (List.replicate count a).dedup = [a] := by
  induction count with
  | zero => omega
  | succ count ih =>
    rw [List.replicate_succ]
    by_cases h : count = 0
    · subst h; rfl
    · rw [List.dedup_cons_of_mem (by simp [h]), ih (by omega)]

private theorem wait_issuer (N : Nat) (hn : 2 ≤ N) (tma : Bool) (rows cols : Nat) (r : Rank) :
    (call N tma rows cols r).waits (issued N) = [waitFor N r] := by
  have pos : 0 < N-1 := by omega
  have same (n : Nat) :
      (((List.replicate n (issuer r,1)).filter (fun a => decide (a.1 = issuer r))).map
        (Prod.snd : Agent × Nat → Nat)).sum = n := by
    induction n with
    | zero => rfl
    | succ n _ => simp [List.replicate_succ, Nat.add_comm]
  simp only [Call.waits, Call.issuers, Call.count, prefix_issues N hn, List.map_replicate,
    dedup_issuer _ _ pos, List.filterMap_cons, same, if_pos pos, List.filterMap_nil]
  rfl

theorem call_plan (N L : Nat) (hn : 2 ≤ N) (tma : Bool) (rows cols : Nat) (r : Fin (N*L)) :
    (call N tma rows cols r.val).plan (world N L tma rows cols) (issued N) round =
      (ranks N L).map (waitFor N) ++ [arrive, waitAll N L] := by
  unfold HostBarrier.Call.plan world
  rw [List.length_map, show (ranks N L).length = N * L from List.length_range]
  have mapWait (xs : List Rank) : xs.flatMap (fun q => [waitFor N q]) = xs.map (waitFor N) := by
    induction xs with
    | nil => rfl
    | cons x xs ih => simp only [List.flatMap_cons, List.singleton_append, List.map_cons, ih]
  simp only [List.flatMap_map, wait_issuer N hn, mapWait]
  simp [Frontend.TritonDist.Shmem.Barrier.events, Frontend.TritonDist.Shmem.Barrier.counter,
    WorldBarrier.round, arrive, waitAll]

theorem team_admitted (N L : Nat) (hn : 2 ≤ N) (tma : Bool) (rows cols : Nat) (r : Fin (N*L))
    (joins : ∀ k ∈ world N L tma rows cols, ∀ u ∈ k.joins, Assumption.same_rank_stream_join_order u) :
    (call N tma rows cols r.val).TeamAdmitted (world N L tma rows cols) (issued N) := by
  refine ⟨List.mem_map.mpr ⟨r.val, List.mem_range.mpr r.isLt, rfl⟩, ?_, ?_⟩
  · unfold world
    rw [List.map_map]
    change ((ranks N L).map id).Nodup
    rw [List.map_id]
    exact List.nodup_range
  · intro k hk
    obtain ⟨q, hq, rfl⟩ := List.mem_map.mp hk
    have only (x : Action) (hx : x ∈ (call N tma rows cols q).covered)
        (e : Agent × Nat) (he : e ∈ issued N x) : e = (issuer q, 1) := by
      have he' : e ∈ (call N tma rows cols q).covered.flatMap (issued N) :=
        List.mem_flatMap.mpr ⟨x, hx, he⟩
      rw [prefix_issues N hn, List.mem_replicate] at he'
      exact he'.2
    refine ⟨rfl, ⟨[proxyPid tma rows cols], rfl⟩, ⟨act q "T06:398", ?_⟩, joins _ hk, ?_, ?_⟩
    · dsimp only [call]
      rw [← length_beforeBarrier N hn q, List.getElem?_append_right le_rfl, Nat.sub_self]
      exact List.mem_cons_self
    · intro x hx e he
      rw [only x hx e he]
      rfl
    · intro x hx e he
      rw [only x hx e he]
      change issuer q ≠ proxy tma rows cols q
      simp [issuer, proxy, Ne.symm (proxyPid_ne_zero tma rows cols)]

end

#axiomsClean length_beforeBarrier
/--
info: Trust assumptions used by length_beforeBarrier:
  none
-/
#guard_msgs in
#print_trust_assumptions length_beforeBarrier

#axiomsClean covered_extend
/--
info: Trust assumptions used by covered_extend:
  none
-/
#guard_msgs in
#print_trust_assumptions covered_extend

#axiomsClean puts_snoc
/--
info: Trust assumptions used by puts_snoc:
  none
-/
#guard_msgs in
#print_trust_assumptions puts_snoc

#axiomsClean puts_iteration
/--
info: Trust assumptions used by puts_iteration:
  none
-/
#guard_msgs in
#print_trust_assumptions puts_iteration

#axiomsClean puts_prefix
/--
info: Trust assumptions used by puts_prefix:
  none
-/
#guard_msgs in
#print_trust_assumptions puts_prefix

#axiomsClean puts_before
/--
info: Trust assumptions used by puts_before:
  none
-/
#guard_msgs in
#print_trust_assumptions puts_before

#axiomsClean filter_dedup
/--
info: Trust assumptions used by filter_dedup:
  none
-/
#guard_msgs in
#print_trust_assumptions filter_dedup

#axiomsClean issue_filter
/--
info: Trust assumptions used by issue_filter:
  none
-/
#guard_msgs in
#print_trust_assumptions issue_filter

#axiomsClean prefix_issues
/--
info: Trust assumptions used by prefix_issues:
  none
-/
#guard_msgs in
#print_trust_assumptions prefix_issues

#axiomsClean dedup_issuer
/--
info: Trust assumptions used by dedup_issuer:
  none
-/
#guard_msgs in
#print_trust_assumptions dedup_issuer

#axiomsClean wait_issuer
/--
info: Trust assumptions used by wait_issuer:
  none
-/
#guard_msgs in
#print_trust_assumptions wait_issuer

#axiomsClean call_plan
/--
info: Trust assumptions used by call_plan:
  none
-/
#guard_msgs in
#print_trust_assumptions call_plan

#axiomsClean team_admitted
/--
info: Trust assumptions used by team_admitted:
  same_rank_stream_join_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions team_admitted

end VeriTile.Bench.T06.Nodes.Grid
