import VeriTile.TileLang.Scale.LoopLocalAlloc
import bench.tilelang.deepep_v1.intranode.References.CombinePatched
import VeriTile.Meta.StatementAudit

/-! # K28 local scratch reads (unsigned, #2804, option (c))

A projection of a single reduction token in `CombinePatched.programP1`, DC:292–339.
The inputs to the projection are the shuffle results in rank order, the number of hidden
tiles for this lane, and whether the lane reduces weights. All are arbitrary. A vectorized
group is enumerated in lane order. Stores may depend on *all* earlier reads. The claim is
about the four scratch buffers only. It does not establish the communication steps, the
value supplied by a load, or a simulation of the whole generated launch.

**Per-read store list (owner list 86).** Each scratch read in DC:292–339 and the store that
recovers it, through the invariants `pairs`, `cleared` and `filled` used by `k28_local_reads`:

| Read | Recovering store |
|---|---|
| `topk_ranks[j]`, `slot_indices[j]` at DC:313 and DC:334 | DC:300 and DC:299, for `j < num_topk_ranks` (`pairs`) |
| `recv_value[j, k]` at DC:323 | the `T.ld` destination at DC:312–316 of the same tile, for `j < num_topk_ranks`, `k < 8` (`filled`) |
| `values[k]` at DC:323 and DC:325 | `T.clear(values)` at DC:309 or the previous DC:323 update (`cleared`) |

**Reads not recovered here.** These are external inputs of the projection. The K28 row stays
unsigned for them:
- `channel_x_buffers` (DC:313) and `channel_topk_weights_buffers` (DC:334), which are loaded
  from the channel buffers;
- `expected_head`, read through the shuffle at DC:297, from the DC:281 load of `send_head`;
- the scalars `num_ranks`, `num_recv_buffer_tokens`, `hidden`, `lane_id`, `num_topk` and
  `responsible_channel`.
-/

namespace VeriTile.Bench.K28Local
open VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Scale.LoopLocalAlloc

/-- Coordinates in the four disjoint local buffers allocated for one token. -/
inductive Slot
  | rank (j : Nat)
  | slot (j : Nat)
  | recv (j k : Nat)
  | acc (k : Nat)
  deriving DecidableEq

inductive Access
  | rd (s : Slot)
  | wr (s : Slot)
  deriving DecidableEq

open Access

/-- A store is the only way to add a coordinate to the initialized set. A read
requires prior membership. A proof may forget cells, e.g. at the next hidden tile. -/
inductive Covers : (Slot → Prop) → List Access → (Slot → Prop) → Prop
  | empty {p q} (h : ∀ s, q s → p s) : Covers p [] q
  | read {p s} (h : p s) : Covers p [.rd s] p
  | write {p q s} (h : ∀ t, q t → t = s ∨ p t) : Covers p [.wr s] q
  | seq {p q r a b} (left : Covers p a q) (right : Covers q b r) : Covers p (a ++ b) r

private theorem serial (n : Nat) (body : Nat → List Access) (inv : Nat → Slot → Prop)
    (step : ∀ i, i < n → Covers (inv i) (body i) (inv (i+1))) :
    Covers (inv 0) ((List.range n).flatMap body) (inv n) := by
  induction n with
  | zero => exact .empty fun _ h => h
  | succ n ih =>
    rw [List.range_succ, List.flatMap_append, List.flatMap_singleton]
    exact .seq (ih fun i hi => step i (by omega)) (step n (by omega))

/-- DC:296–301. Only a taken branch writes a pair *and* advances the cursor. -/
private def scanWith (step : Nat → List Access) : List Int → Nat → List Access
  | [], _ => []
  | h :: hs, j => if h ≥ 0 then
      step j ++ scanWith step hs (j+1)
    else scanWith step hs j

def scan := scanWith fun j => [wr (.slot j), wr (.rank j)]

def count (hs : List Int) : Nat := (hs.filter (· ≥ 0)).length

private def pairs (n : Nat) : Slot → Prop
  | .rank j | .slot j => j < n
  | _ => False

private theorem scan_covers (hs : List Int) (j : Nat) :
    Covers (pairs j) (scan hs j) (pairs (j + count hs)) := by
  induction hs generalizing j with
  | nil => exact .empty fun _ h => h
  | cons h hs ih =>
    by_cases hg : h ≥ 0
    · have hc : j + count (h :: hs) = j + 1 + count hs := by
        simp [count, hg, Nat.add_assoc, Nat.add_comm 1]
      rw [scan, scanWith, if_pos hg, hc]
      have a : Covers (pairs j) [wr (.slot j)] (fun s => s = .slot j ∨ pairs j s) :=
        .write fun _ hx => hx
      have b : Covers (fun s => s = .slot j ∨ pairs j s) [wr (.rank j)] (pairs (j+1)) := by
        apply Covers.write
        intro s hx
        cases s <;> simp [pairs] at hx ⊢ <;> omega
      exact .seq (a.seq b) (ih _)
    · have hc : count (h :: hs) = count hs := by simp [count, hg]
      rw [scan, scanWith, if_neg hg, hc]
      exact ih j

/-- DC:309–325. Clear all eight accumulators, fill only the compacted rows,
then consume precisely those rows. Even a zero-trip reduction reads the clear. -/
def tile (n : Nat) : List Access :=
  (List.range 8).flatMap (fun k => [wr (.acc k)]) ++
  (List.range n).flatMap (fun j => (List.range 8).flatMap fun k =>
    [rd (.rank j), rd (.slot j), wr (.recv j k)]) ++
  (List.range n).flatMap (fun j => (List.range 8).flatMap fun k =>
    [rd (.acc k), rd (.recv j k), wr (.acc k)]) ++
  (List.range 8).flatMap (fun k => [rd (.acc k)])

private def cleared (n k : Nat) : Slot → Prop
  | .acc i => i < k
  | s => pairs n s

private def filled (n limit : Nat) : Slot → Prop
  | .recv j k => k < 8 ∧ j * 8 + k < limit
  | s => cleared n 8 s

private theorem tile_covers (n : Nat) : Covers (pairs n) (tile n) (pairs n) := by
  have clear : Covers (cleared n 0) ((List.range 8).flatMap fun k => [wr (.acc k)])
      (cleared n 8) := by
    apply serial
    intro k _
    apply Covers.write
    intro s h
    cases s <;> simp [cleared] at h ⊢ <;> first | exact h | omega
  have init : Covers (pairs n) [] (cleared n 0) := by
    apply Covers.empty
    intro s h
    cases s <;> simp [pairs, cleared] at h ⊢ <;> exact h
  have fill : Covers (fun s => filled n (0*8) s)
      ((List.range n).flatMap fun j => (List.range 8).flatMap fun k =>
        [rd (.rank j), rd (.slot j), wr (.recv j k)]) (filled n (n*8)) := by
    apply serial n _ (fun j => filled n (j*8))
    intro j hj
    rw [Nat.add_mul, Nat.one_mul]
    apply serial 8 _ (fun k => filled n (j*8+k))
    intro k hk
    refine Covers.seq (Covers.read (s := .rank j) hj) ?_
    refine Covers.seq (Covers.read (s := .slot j) hj) ?_
    apply Covers.write
    intro s h
    cases s <;> simp [filled] at h ⊢ <;> first | exact h | omega
  have prep : Covers (cleared n 8) [] (filled n 0) := by
    apply Covers.empty
    intro s h
    cases s <;> simp [filled] at h ⊢ <;> exact h
  have reduce : Covers (filled n (n*8))
      ((List.range n).flatMap fun j => (List.range 8).flatMap fun k =>
        [rd (.acc k), rd (.recv j k), wr (.acc k)]) (filled n (n*8)) := by
    apply serial n _ (fun _ => filled n (n*8))
    intro j hj
    apply serial 8 _ (fun _ => filled n (n*8))
    intro k hk
    have hv : filled n (n*8) (.recv j k) := ⟨hk, by omega⟩
    exact .seq (.read (s := .acc k) hk) (.seq (.read hv) (.write fun _ h => Or.inr h))
  have out : Covers (filled n (n*8)) ((List.range 8).flatMap fun k => [rd (.acc k)])
      (filled n (n*8)) := by
    apply serial 8 _ (fun _ => filled n (n*8))
    exact fun k hk => .read hk
  have done_ : Covers (filled n (n*8)) [] (pairs n) := by
    apply Covers.empty
    intro s h
    cases s <;> simp [pairs, filled, cleared] at h ⊢ <;> exact h
  unfold tile
  simpa only [List.append_nil, List.nil_append] using
    ((((init.seq clear).seq (prep.seq fill)).seq reduce).seq out).seq done_

private def consume (n tiles : Nat) (weights : Bool) : List Access :=
  (List.range tiles).flatMap (fun _ => tile n) ++
    if weights then (List.range n).flatMap (fun i => [rd (.rank i), rd (.slot i)]) else []

def accesses (heads : List Int) (tiles : Nat) (weights : Bool) : List Access :=
  scan heads 0 ++ consume (count heads) tiles weights

private theorem consume_covers (n tiles : Nat) (weights : Bool) :
    Covers (pairs n) (consume n tiles weights) (pairs n) := by
  refine .seq (serial tiles (fun _ => tile n) (fun _ => pairs n) (fun _ _ => tile_covers n)) ?_
  cases weights
  · exact .empty fun _ h => h
  · apply serial n _ (fun _ => pairs n)
    intro i hi
    exact .seq (.read (s := .rank i) hi) (.read (s := .slot i) hi)

private theorem all_covers (heads : List Int) (tiles : Nat) (weights : Bool) :
    Covers (fun _ => False) (accesses heads tiles weights) (pairs (count heads)) := by
  have a := scan_covers heads 0
  rw [Nat.zero_add] at a
  have start : Covers (fun _ => False) [] (pairs 0) := by
    apply Covers.empty
    intro s h
    cases s <;> simp [pairs] at h
  exact .seq (start.seq a) (consume_covers _ _ _)

/-- A postcondition cannot manufacture a new initialized cell without a store. -/
private theorem Covers.written {p q a} (ok : Covers p a q) (s : Slot) (h : q s) :
    p s ∨ wr s ∈ a := by
  induction ok with
  | empty weaken => exact .inl (weaken _ h)
  | read => exact .inl h
  | write put =>
    rcases put s h with rfl | hold
    · exact .inr (by simp)
    · exact .inl hold
  | seq _ _ l r =>
    simp only [List.mem_append]
    rcases r h with hm | hm
    · exact (l hm).imp_right Or.inl
    · exact .inr (.inr hm)

private theorem Covers.cut {p q a} (ok : Covers p a q)
    (u v : List Access) (s : Slot) (h : a = u ++ rd s :: v) :
    ∃ mid, Covers p u mid ∧ mid s := by
  induction ok generalizing u v with
  | empty => simp at h
  | @read p t ht =>
    cases u with
    | nil =>
      simp at h
      exact ⟨p, .empty fun _ hx => hx, h.1 ▸ ht⟩
    | cons x u => simp at h
  | write => cases u <;> simp at h
  | seq a b l r =>
    rcases List.append_eq_append_iff.mp h with ⟨z, hz, hv⟩ | ⟨z, hz, hv⟩
    · obtain ⟨mid, c, hc⟩ := r z v (by simpa using hv)
      exact ⟨mid, by rw [hz]; exact a.seq c, hc⟩
    · cases z with
      | nil =>
        obtain ⟨mid, c, hc⟩ := r [] v (by simpa using hv.symm)
        exact ⟨mid, by simpa [hz] using a.seq c, hc⟩
      | cons x z =>
        simp at hv
        exact l u _ (by rw [hz, hv.1])

abbrev Cell := VeriTile.Triton.MemCell

/-- Replay only the local-buffer events. Each write is a function of its slot and the
entire local read history, newest first. E.g. it may implement a reduction or copy in
a fixed sequence of external inputs. -/
def replay (addr : Slot → Addr) (produce : Slot → List Cell → Cell) (a : List Access)
    (st : DistState × List Cell) : DistState × List Cell :=
  a.foldl (fun (σ, hist) e => match e with
    | .rd s => (σ, σ.cell (addr s) :: hist)
    | .wr s => (σ.putCell (addr s) (produce s hist), hist)) st

private def Agree (addr : Slot → Addr) (p : Slot → Prop) (x y : DistState × List Cell) :=
  x.2 = y.2 ∧ ∀ s, p s → x.1.cell (addr s) = y.1.cell (addr s)

private theorem Covers.replay {p q a} (ok : Covers p a q)
    (addr : Slot → Addr) (produce : Slot → List Cell → Cell) (x y : DistState × List Cell)
    (h : Agree addr p x y) :
    Agree addr q (replay addr produce a x) (replay addr produce a y) := by
  induction ok generalizing x y with
  | empty weaken => exact ⟨h.1, fun s hs => h.2 s (weaken s hs)⟩
  | @read _ s hs =>
    refine ⟨?_, h.2⟩
    simpa only [replay, List.foldl_cons, List.foldl_nil] using
      congrArg₂ List.cons (h.2 s hs) h.1
  | @write _ _ s put =>
    refine ⟨h.1, ?_⟩
    intro t ht
    simp only [K28Local.replay, List.foldl_cons, List.foldl_nil, h.1]
    by_cases he : addr t = addr s
    · simp [he]
    · rw [DistState.cell_putCell_ne _ he, DistState.cell_putCell_ne _ he]
      exact h.2 t ((put t ht).resolve_left fun e => he (congrArg addr e))
  | seq _ _ l r =>
    simp only [K28Local.replay, List.foldl_append]
    exact r _ _ (l _ _ h)

/-- Both the order obligation and the option (c) observation at *every* local read,
including intermediate `values[k] += …` reads. The address map can select the concrete
thread's storage. The result does not require equal contents outside the allocated region. -/
theorem every_read (heads : List Int) (tiles : Nat) (weights : Bool)
    (u v : List Access) (s : Slot)
    (h : accesses heads tiles weights = u ++ rd s :: v)
    (addr : Slot → Addr) (produce : Slot → List Cell → Cell) (r : Expr.Region) :
    wr s ∈ u ∧ StoreBeforeRead r
      (fun σ => .ok (replay addr produce u (σ, [])).1)
      (fun σ => σ.cell (addr s)) := by
  obtain ⟨mid, ok, hs⟩ := (all_covers heads tiles weights).cut u v s h
  refine ⟨(ok.written s hs).resolve_left id, ?_⟩
  intro σ o₁ o₂
  have he := ok.replay addr produce (havocRegion σ r o₁, []) (havocRegion σ r o₂, [])
    ⟨rfl, fun _ hf => False.elim hf⟩
  exact congrArg Except.ok (he.2 s hs)


/-! ## Connection to the reference

Decode the quoted loop, rejecting unknown shapes. The scalar and communication operands are
outside the projection. The dynamic index, branch, iteration domains, and the order of all
accesses to the four scratch arrays are checked here. -/

private def tokenBody (p : Program) : List Statement :=
  match Alloc.parts p with
  | .ok pts =>
    match pts.body.drop 4 with
    | .branch _ _ receive :: _ =>
      match receive.drop 7 with
      | .branch _ _ workers :: _ =>
        match workers.drop 3 with
        | .loop [`token_idx] `T.serial _ body :: _ => body
        | _ => []
      | _ => []
    | _ => []
  | _ => []

private def compactStore : Statement → Option (Nat → Access)
  | .assign (.index `slot_indices [.atIndex (.ident `num_topk_ranks)])
      (.binary .mod (.ident `expected_head_i) (.ident `num_recv_buffer_tokens)) =>
    some fun j => wr (.slot j)
  | .assign (.index `topk_ranks [.atIndex (.ident `num_topk_ranks)]) (.ident `i) =>
    some fun j => wr (.rank j)
  | _ => none

private def projectScan : Statement → Option (List Int → Nat → List Access)
  | .loop [`i] `T.serial [.pos (.ident `num_ranks)]
      [.assign (.variable `expected_head_i) (.call `T.tvm_warp_shuffle
        [.pos (.neg (.integer 1)), .pos (.ident `expected_head), .pos (.ident `i),
         .pos (.integer 32), .pos (.integer 32)]),
       .branch (.binary .ge (.ident `expected_head_i) (.integer 0))
         [first, second, .update (.variable `num_topk_ranks) .add (.integer 1)] []] => do
    let a ← compactStore first
    let b ← compactStore second
    return scanWith fun j => [a j, b j]
  | _ => none

private def readPair (id : Lean.Name) : Index → Option (Nat → Access)
  | .atIndex (.index `topk_ranks [.atIndex (.ident i)]) =>
    if i == id then some fun j => rd (.rank j) else none
  | .atIndex (.index `slot_indices [.atIndex (.ident i)]) =>
    if i == id then some fun j => rd (.slot j) else none
  | _ => none

private def projectLoad : Statement → Option (Nat → Nat → List Access)
  | .invoke `T.ld [.pos (.index `channel_x_buffers
      [.atIndex (.ident `responsible_channel), a, b,
       .atIndex (.binary .add (.binary .mul (.ident `i) (.integer 8)) (.ident `k))]),
      .pos (.index `recv_value [.atIndex (.ident `j), .atIndex (.ident `k)]),
      .keyword `nc (.boolean Bool.true)] => do
    let x ← readPair `j a
    let y ← readPair `j b
    return fun j k => [x j, y j, wr (.recv j k)]
  | _ => none

private def projectTile : Statement → Option (Nat → List Access)
  | .loop [`i] `T.serial [.pos (.ident `lane_id), .pos (.binary .floorDiv
      (.ident `hidden) (.integer 8)), .pos (.integer 32)]
      [.invoke `T.clear [.pos (.ident `values)],
       .loop [`j] `T.serial [.pos (.ident `num_topk_ranks)]
         [.loop [`k] `T.vectorized [.pos (.integer 8)] [ld]],
       .loop [`j] `T.serial [.pos (.ident `num_topk_ranks)]
         [.loop [`k] `T.vectorized [.pos (.integer 8)]
           [.update (.index `values [.atIndex (.ident `k)]) .add
             (.index `recv_value [.atIndex (.ident `j), .atIndex (.ident `k)])]],
       .loop [`j] `T.vectorized [.pos (.integer 8)]
         [.assign (.index `recv_x [.atIndex (.ident `token_idx),
           .atIndex (.binary .add (.binary .mul (.ident `i) (.integer 8)) (.ident `j))])
            (.index `values [.atIndex (.ident `j)])]] => do
    let load ← projectLoad ld
    return fun n =>
      (List.range 8).flatMap (fun k => [wr (.acc k)]) ++
      (List.range n).flatMap (fun j => (List.range 8).flatMap (load j)) ++
      (List.range n).flatMap (fun j => (List.range 8).flatMap fun k =>
        [rd (.acc k), rd (.recv j k), wr (.acc k)]) ++
      (List.range 8).flatMap (fun k => [rd (.acc k)])
  | _ => none

private def projectWeights : Statement → Option (Nat → List Access)
  | .branch (.binary .lt (.ident `lane_id) (.ident `num_topk))
      [.assign (.variable `weight_sum) (.call `T.alloc_var [.pos (.string "float32")]),
       .assign (.variable `weight_sum) (.integer 0),
       .loop [`i] `T.serial [.pos (.ident `num_topk_ranks)]
         [.assign (.variable `weight) (.call `T.alloc_var [.pos (.string "float32")]),
          .invoke `T.ld [.pos (.index `channel_topk_weights_buffers
            [.atIndex (.ident `responsible_channel), a, b, .atIndex (.ident `lane_id)]),
            .pos (.ident `weight), .keyword `nc (.boolean Bool.true)],
          .update (.variable `weight_sum) .add (.ident `weight)],
       .assign (.index `recv_topk_weights
         [.atIndex (.ident `token_idx), .atIndex (.ident `lane_id)]) (.ident `weight_sum)] [] => do
    let x ← readPair `i a
    let y ← readPair `i b
    return fun i => [x i, y i]
  | _ => none

/-- The site's ordered read/write projection, parameterized by the runtime controls. -/
def project (p : Program) : Option (List Int → Nat → Bool → List Access) :=
  match (tokenBody p).drop 7 with
  | [.assign (.variable `num_topk_ranks) (.call `T.alloc_var [.pos (.string "int32")]),
     .assign (.variable `num_topk_ranks) (.integer 0),
     .assign (.variable `topk_ranks) (.call `T.alloc_local
       [.pos (.list [.ident `num_ranks]), .pos (.string "int32")]),
     .assign (.variable `slot_indices) (.call `T.alloc_local
       [.pos (.list [.ident `num_ranks]), .pos (.string "int32")]),
     compaction,
     .assign (.variable `recv_value) (.call `T.alloc_local
       [.pos (.list [.ident `num_ranks, .integer 8]), .pos (.ident `dtype)]),
     .assign (.variable `values) (.call `T.alloc_local
       [.pos (.list [.integer 8]), .pos (.string "float32")]),
     reduction, weight, _] => do
    let a ← projectScan compaction
    let b ← projectTile reduction
    let c ← projectWeights weight
    return fun heads tiles weights =>
      let n := count heads
      a heads 0 ++ ((List.range tiles).flatMap (fun _ => b n) ++
        if weights then (List.range n).flatMap c else [])
  | _ => none

/-- Kernel-checked equality against the actual K28 quotation. -/
theorem projected : project References.CombinePatched.programP1 = some accesses := by rfl

/-- Limits of the local scratch allocations, with one row per shuffled head. -/
def Slot.valid (n : Nat) : Slot → Prop
  | .rank j | .slot j => j < n
  | .recv j k => j < n ∧ k < 8
  | .acc k => k < 8

def Access.valid (n : Nat) : Access → Prop
  | .rd s | .wr s => Slot.valid n s

private theorem scan_valid (hs : List Int) (j n : Nat) (hn : j + hs.length ≤ n) :
    ∀ e ∈ scan hs j, Access.valid n e := by
  induction hs generalizing j with
  | nil => simp [scan, scanWith]
  | cons h hs ih =>
    simp only [List.length_cons] at hn
    rw [scan, scanWith]
    split
    · simp only [List.forall_mem_append, List.forall_mem_cons, List.not_mem_nil,
        IsEmpty.forall_iff, implies_true, and_true]
      exact ⟨⟨show j < n by omega, show j < n by omega⟩, ih (j+1) (by omega)⟩
    · exact ih j (by omega)

private theorem tile_valid (n r : Nat) (hr : n ≤ r) :
    ∀ e ∈ tile n, Access.valid r e := by
  simp only [tile, List.forall_mem_append, List.forall_mem_flatMap,
    List.mem_range, List.forall_mem_cons, List.not_mem_nil, IsEmpty.forall_iff, implies_true,
    and_true, Access.valid, Slot.valid]
  grind

theorem accesses_valid (heads : List Int) (tiles : Nat) (weights : Bool) :
    ∀ e ∈ accesses heads tiles weights, Access.valid heads.length e := by
  have hc : count heads ≤ heads.length := List.length_filter_le _ _
  simp only [accesses, consume, List.forall_mem_append, List.forall_mem_flatMap]
  refine ⟨scan_valid _ _ _ (by omega), fun _ _ => tile_valid _ _ hc, ?_⟩
  cases weights <;> simp [Access.valid, Slot.valid]
  grind

/-- For every dynamic scratch load in the quoted loop projection there is a prior store
at the same valid coordinate. Its value on replay is independent of *all* four allocation
oracles, even allowing wholly different post-allocation memories. The store for each read
is the one in the module's per-read store list. The reads of `channel_x_buffers`,
`channel_topk_weights_buffers`, `expected_head` and the scalars are not covered. -/
theorem k28_local_reads :
    ∃ trace, project References.CombinePatched.programP1 = some trace ∧
      ∀ heads tiles weights u v s, trace heads tiles weights = u ++ rd s :: v →
        Slot.valid heads.length s ∧ wr s ∈ u ∧
          ∀ (addr : Slot → Addr) (produce : Slot → List Cell → Cell) (σ τ : DistState),
            (replay addr produce u (σ, [])).1.cell (addr s) =
              (replay addr produce u (τ, [])).1.cell (addr s) := by
  refine ⟨accesses, projected, ?_⟩
  intro heads tiles weights u v s h
  obtain ⟨mid, ok, hs⟩ := (all_covers heads tiles weights).cut u v s h
  exact ⟨accesses_valid heads tiles weights (rd s) (by simp [h]),
    (ok.written s hs).resolve_left id,
    fun addr produce σ τ => (ok.replay addr produce (σ, []) (τ, [])
      ⟨rfl, fun _ hf => False.elim hf⟩).2 s hs⟩

/-! ## Interleaved allocation havoc in the projection -/

-- Dense storage labels used below agree with the default spelling of the source names.
#guard [`topk_ranks, `slot_indices, `recv_value, `values].map Lean.Name.toString ==
  ["topk_ranks", "slot_indices", "recv_value", "values"]

private def location (c : Cta) (t : Nat) : Slot → Addr
  | .rank j => ⟨.local c t, ⟨"topk_ranks"⟩, j⟩
  | .slot j => ⟨.local c t, ⟨"slot_indices"⟩, j⟩
  | .recv j k => ⟨.local c t, ⟨"recv_value"⟩, j * 8 + k⟩
  | .acc k => ⟨.local c t, ⟨"values"⟩, k⟩

private def recvRegion (c : Cta) (t n : Nat) (d : VeriTile.Triton.TileDType) : Expr.Region :=
  ⟨location c t (.recv 0 0), Expr.denseAxes [n, 8], d, Bool.false⟩

private def accRegion (c : Cta) (t : Nat) : Expr.Region :=
  ⟨location c t (.acc 0), Expr.denseAxes [8], .fp32, Bool.false⟩

/-- Each `Exec.havocLocalRegion` uses an independent oracle at its own allocation point. -/
def localHistory (c : Cta) (t : Nat) (d : VeriTile.Triton.TileDType)
    (heads : List Int) (tiles : Nat) (weights : Bool) (produce : Slot → List Cell → Cell)
    (σ : DistState) (oracle : Lean.Name → Addr → Cell) : List Cell :=
  let rank : Expr.Region := ⟨location c t (.rank 0), Expr.denseAxes [heads.length], .int, Bool.false⟩
  let slots : Expr.Region := ⟨location c t (.slot 0), Expr.denseAxes [heads.length], .int, Bool.false⟩
  let mem := Exec.havocLocalRegion slots (oracle `slot_indices)
    (Exec.havocLocalRegion rank (oracle `topk_ranks) σ)
  let pre := replay (location c t) produce (scan heads 0) (mem, [])
  let after := Exec.havocLocalRegion (accRegion c t) (oracle `values)
    (Exec.havocLocalRegion (recvRegion c t heads.length d) (oracle `recv_value) pre.1)
  (replay (location c t) produce (consume (count heads) tiles weights) (after, pre.2)).2

/-- DC:294–295 can start from unrelated states. The two later allocations at DC:305–306
cannot overwrite either populated prefix, and all later local reads agree. This is a local
projection result for dense named regions. The two replays share the same write function
and external inputs. -/
theorem k28_havoc_independent (c : Cta) (t : Nat) (d : VeriTile.Triton.TileDType)
    (heads : List Int) (tiles : Nat) (weights : Bool) (produce : Slot → List Cell → Cell)
    (σ τ : DistState) (a b : Lean.Name → Addr → Cell) :
    localHistory c t d heads tiles weights produce σ a =
      localHistory c t d heads tiles weights produce τ b := by
  have scanOk := scan_covers heads 0
  rw [Nat.zero_add] at scanOk
  have hscan (x y : DistState) :=
    scanOk.replay (location c t) produce (x, []) (y, []) (by
      refine ⟨rfl, ?_⟩
      intro s hs
      cases s <;> simp [pairs] at hs)
  have disj (s : Slot) (h : pairs (count heads) s) :
      location c t s ∉ Exec.regionCells (accRegion c t) ∧
      location c t s ∉ Exec.regionCells (recvRegion c t heads.length d) := by
    have sep : (location c t s).region ≠ (accRegion c t).base.region ∧
        (location c t s).region ≠ (recvRegion c t heads.length d).base.region := by
      cases s <;> simp only [pairs] at h <;>
        first | contradiction | simp only [accRegion, recvRegion, location]; decide
    exact ⟨fun hx => sep.1 hx.2.1, fun hx => sep.2 hx.2.1⟩
  unfold localHistory
  refine ((consume_covers _ _ _).replay _ _ _ _ ?_).1
  refine ⟨(hscan _ _).1, ?_⟩
  intro s hs
  simp only [Exec.havocLocalRegion_cell_out _ _ _ (disj s hs).1,
    Exec.havocLocalRegion_cell_out _ _ _ (disj s hs).2]
  exact (hscan _ _).2 s hs

/-- A taken rank, a skipped rank, one tile and weights. All four scratch regions are read. -/
example :
    [rd (.rank 0), rd (.slot 0), rd (.recv 0 7), rd (.acc 7)].all
      (accesses [-1, 6] 1 Bool.true).contains = Bool.true := by decide

/-- Omitting the last store in a tile (or reading the first unused compacted row)
cannot satisfy the same write-before-read check. -/
private theorem missing (s : Slot) (u v : List Access) (h : wr s ∉ u) :
    ¬ ∃ q, Covers (fun _ => False) (u ++ rd s :: v) q := by
  rintro ⟨_, ok⟩
  obtain ⟨_, a, b⟩ := ok.cut u v s rfl
  exact h ((a.written s b).resolve_left id)

example : ¬ ∃ q, Covers (fun _ => False) (scan [-1, 6] 0 ++ [rd (.rank 1)]) q :=
  missing _ (scan [-1, 6] 0) [] (by decide)

example : ¬ ∃ q, Covers (fun _ => False) (scan [-1, 6] 0 ++ [rd (.slot 1)]) q :=
  missing _ (scan [-1, 6] 0) [] (by decide)

example : ¬ ∃ q, Covers (fun _ => False)
    ((List.range 7).map (fun k => wr (.recv 0 k)) ++ [rd (.recv 0 7)]) q :=
  missing _ ((List.range 7).map (fun k => wr (.recv 0 k))) [] (by decide)

example : ¬ ∃ q, Covers (fun _ => False) [rd (.acc 0)] q :=
  missing _ [] [] (by decide)

#axiomsClean every_read
#axiomsClean projected
#axiomsClean accesses_valid
#axiomsClean k28_local_reads
#axiomsClean k28_havoc_independent

end VeriTile.Bench.K28Local
