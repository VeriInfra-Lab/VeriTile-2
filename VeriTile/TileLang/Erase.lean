import VeriTile.TileLang.DSL.TileOps

/-! A5.8 (#102): scheduling-annotation erasure. The owner answered its four questions on
2026-12-12: `T.Pipelined` with only `num_stages` is read as the serial loop
(`LoopForm.erasePipelining`); hand-written `order`/`stage` lists carry the obligation of
`pipelineSteps_eq_serial` (still refused by admission); `T.Persistent` is #1552 and
`T.use_swizzle` is #1551.

* `runSteps_eq_of_perm`: two orderings of the same steps give the same result when every
  pair of steps that the two orderings run in opposite order commutes.
* `pipelineSteps`: the schedule that hand-written `order` and `stage` lists give, with
  step `(i, j)` (statement `j` of iteration `i`) placed by the key `(i + stage j, order j)`;
  `pipelineSteps_perm` says it runs exactly the serial steps.
* `writeRead_pipelined_ne_serial`: a write-then-read pair with `stage = [1, 0]` gives a
  different result from the serial loop, so a dependency obligation is needed.
* `eraseAnnotateLayout`: `T.annotate_layout` erased as a skip.

Steps and their meaning (`run`) are parameters: no TileLang statement semantics exists yet,
and nothing here extends admission. -/
namespace VeriTile.TileLang.Erase

variable {α σ : Type}

/-- Run the steps of `l` in list order from state `s`. -/
def runSteps (run : α → σ → σ) (l : List α) (s : σ) : σ :=
  l.foldl (fun s a => run a s) s

/-- Running `a` and `b` in either order gives the same state. -/
def Commutes (run : α → σ → σ) (a b : α) : Prop :=
  ∀ s, run a (run b s) = run b (run a s)

@[simp] theorem runSteps_nil (run : α → σ → σ) (s : σ) : runSteps run [] s = s := rfl

@[simp] theorem runSteps_cons (run : α → σ → σ) (a : α) (l : List α) (s : σ) :
    runSteps run (a :: l) s = runSteps run l (run a s) := rfl

/-- A step that commutes with every step of `p` can move in front of `p`. -/
theorem runSteps_move_front (run : α → σ → σ) (a : α) (q : List α) :
    ∀ (p : List α), (∀ b ∈ p, Commutes run a b) → ∀ s,
      runSteps run (p ++ a :: q) s = runSteps run (a :: (p ++ q)) s
  | [], _, _ => rfl
  | b :: p, h, s => by
    simp only [List.cons_append, runSteps_cons]
    rw [runSteps_move_front run a q p (fun c hc => h c (List.mem_cons_of_mem b hc)),
      runSteps_cons, h b List.mem_cons_self s]

/-- Two orderings of the same steps give the same result when every pair of steps that they
run in opposite order commutes. `[a, b] <+ l` says that some `a` runs before some `b` in `l`. -/
theorem runSteps_eq_of_perm (run : α → σ → σ) :
    ∀ {l₁ l₂ : List α}, l₁.Perm l₂ →
      (∀ a b, [a, b].Sublist l₁ → [b, a].Sublist l₂ → Commutes run a b) →
      ∀ s, runSteps run l₁ s = runSteps run l₂ s
  | [], l₂, hp, _, s => by rw [List.Perm.nil_eq hp]
  | a :: t, l₂, hp, hc, s => by
    obtain ⟨p, q, rfl⟩ := List.append_of_mem (hp.subset List.mem_cons_self)
    have front : ∀ b ∈ p, Commutes run a b := fun b hb => by
      rcases List.mem_cons.mp (hp.symm.subset (List.mem_append_left _ hb)) with rfl | hbt
      · exact fun _ => rfl
      · exact hc a b (List.cons_sublist_cons.mpr (List.singleton_sublist.mpr hbt))
          ((List.singleton_sublist.mpr hb).append (List.singleton_sublist.mpr List.mem_cons_self))
    rw [runSteps_move_front run a q p front, runSteps_cons, runSteps_cons]
    exact runSteps_eq_of_perm run (hp.trans List.perm_middle).cons_inv
      (fun x y h₁ h₂ => hc x y (h₁.cons a) (h₂.trans ((List.sublist_cons_self a q).append_left p)))
      (run a s)

/-! ### Pipeline schedules from hand-written `order` and `stage` lists -/

/-- The serial steps of a loop of `n` iterations over a body of `k` statements: step `(i, j)`
is statement `j` of iteration `i`. -/
def serialSteps (n k : Nat) : List (Nat × Nat) :=
  (List.range n).flatMap fun i => (List.range k).map (i, ·)

/-- The key `(i + stage j, order j)` of step `(i, j)` under hand-written `order` and `stage`
lists; a statement missing from a list reads 0. -/
def pipelineKey (order stage : List Nat) (x : Nat × Nat) : Nat × Nat :=
  (x.1 + stage.getD x.2 0, order.getD x.2 0)

/-- Lexicographic `≤` on keys. -/
def keyLe (a b : Nat × Nat) : Bool :=
  a.1 < b.1 || (a.1 == b.1 && a.2 ≤ b.2)

/-- The pipelined schedule: the serial steps sorted by key. `mergeSort` is stable, so steps
with equal keys keep their serial order. -/
def pipelineSteps (n k : Nat) (order stage : List Nat) : List (Nat × Nat) :=
  (serialSteps n k).mergeSort fun x y => keyLe (pipelineKey order stage x) (pipelineKey order stage y)

/-- The pipelined schedule runs exactly the serial steps. -/
theorem pipelineSteps_perm (n k : Nat) (order stage : List Nat) :
    (pipelineSteps n k order stage).Perm (serialSteps n k) :=
  List.mergeSort_perm _ _

/-- The pipelined schedule is in key order. -/
theorem pipelineSteps_sorted (n k : Nat) (order stage : List Nat) :
    (pipelineSteps n k order stage).Pairwise fun x y =>
      keyLe (pipelineKey order stage x) (pipelineKey order stage y) := by
  apply List.pairwise_mergeSort
  · intro a b c; simp only [keyLe, Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq,
      beq_iff_eq]; omega
  · intro a b; simp only [keyLe, Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq,
      beq_iff_eq]; omega

/-- With `order = [0, …, k-1]` and every stage 0, the pipelined schedule is the serial loop. -/
theorem pipelineSteps_identity (n k : Nat) :
    pipelineSteps n k (List.range k) (List.replicate k 0) = serialSteps n k := by
  apply List.mergeSort_of_pairwise
  simp only [serialSteps, List.pairwise_flatMap, List.pairwise_map, List.mem_map, List.mem_range]
  refine ⟨fun i _ => List.pairwise_lt_range.imp_of_mem fun {a b} ha hb hab => ?_,
    List.pairwise_lt_range.imp fun {a b} hab => ?_⟩
  · rw [List.mem_range] at ha hb
    simp [pipelineKey, keyLe, List.getD_eq_getElem?_getD, ha, hb, Nat.le_of_lt hab]
  · rintro x ⟨j, hj, rfl⟩ y ⟨j', hj', rfl⟩
    simp [pipelineKey, keyLe, List.getD_eq_getElem?_getD, hj, hj', hab]

/-- The pipelined loop gives the serial loop's result when every pair of steps that it runs
in the opposite order to the serial loop commutes. This is the obligation that hand-written
`order`/`stage` lists carry (#102 Q2 (a)); with one buffer per name the standard
`order = [0, 1]`, `stage = [0, 1]` schedule fails it (`tests/lean/TileLangErase.lean`). -/
theorem pipelineSteps_eq_serial (run : Nat × Nat → σ → σ) (n k : Nat) (order stage : List Nat)
    (h : ∀ x y, [x, y].Sublist (pipelineSteps n k order stage) → [y, x].Sublist (serialSteps n k) →
      Commutes run x y) (s : σ) :
    runSteps run (pipelineSteps n k order stage) s = runSteps run (serialSteps n k) s :=
  runSteps_eq_of_perm run (pipelineSteps_perm n k order stage) h s

/-! ### A dependent pair that a `stage` list reorders -/

/-- A toy body over a buffer and an output log: statement 0 of iteration `i` writes `i + 1` to
the buffer, statement 1 appends the buffer to the log. -/
def writeRead : Nat × Nat → Nat × List Nat → Nat × List Nat
  | (i, 0), (_, out) => (i + 1, out)
  | _, (buf, out) => (buf, out ++ [buf])

/-- The schedule of the example: each read runs one key before the write of its iteration. -/
theorem pipelineSteps_writeRead :
    pipelineSteps 2 2 [0, 1] [1, 0] = [(0, 1), (0, 0), (1, 1), (1, 0)] := by
  have hs : serialSteps 2 2 = [(0, 0), (0, 1), (1, 0), (1, 1)] := by decide
  have hp := pipelineSteps_perm 2 2 [0, 1] [1, 0]
  rw [hs] at hp
  have keys : ∀ a ∈ [(0, 0), (0, 1), (1, 0), (1, 1)], ∀ b ∈ [(0, 1), (0, 0), (1, 1), (1, 0)],
      keyLe (pipelineKey [0, 1] [1, 0] a) (pipelineKey [0, 1] [1, 0] b) = true →
      keyLe (pipelineKey [0, 1] [1, 0] b) (pipelineKey [0, 1] [1, 0] a) = true → a = b := by
    decide
  refine List.Perm.eq_of_pairwise ?_ (pipelineSteps_sorted 2 2 [0, 1] [1, 0]) (by decide)
    (hp.trans (by decide))
  intro a b ha hb
  exact keys a (hp.mem_iff.mp ha) b hb

/-- `stage = [1, 0]` delays the write by one iteration, so each read runs before the write it
depends on, and two iterations log `[0, 1]` instead of `[1, 2]`. -/
theorem writeRead_pipelined_ne_serial :
    runSteps writeRead (pipelineSteps 2 2 [0, 1] [1, 0]) (0, []) = (2, [0, 1]) ∧
    runSteps writeRead (serialSteps 2 2) (0, []) = (2, [1, 2]) := by
  rw [pipelineSteps_writeRead]
  decide

/-! ### `T.annotate_layout` -/

/-- Steps whose meaning is the identity can be dropped. -/
theorem runSteps_filter_of_skip (run : α → σ → σ) (keep : α → Bool)
    (h : ∀ a, keep a = false → run a = id) :
    ∀ (l : List α) (s : σ), runSteps run (l.filter keep) s = runSteps run l s
  | [], _ => rfl
  | a :: l, s => by
    by_cases ha : keep a
    · simp [ha, runSteps_filter_of_skip run keep h l]
    · simp [ha, h a (by simpa using ha), runSteps_filter_of_skip run keep h l]

/-- `T.annotate_layout` erased as a skip: its calls leave the contract call list. -/
def eraseAnnotateLayout (calls : List TileOpCall) : List TileOpCall :=
  calls.filter (·.contract != `T.annotate_layout)

/-- Under any meaning of the contract calls in which `T.annotate_layout` is a skip, erasing it
preserves the result. -/
theorem eraseAnnotateLayout_runSteps (run : TileOpCall → σ → σ)
    (skip : ∀ c : TileOpCall, c.contract = `T.annotate_layout → run c = id)
    (calls : List TileOpCall) (s : σ) :
    runSteps run (eraseAnnotateLayout calls) s = runSteps run calls s :=
  runSteps_filter_of_skip run _ (fun c hc => skip c (by simpa using hc)) calls s

/-! ### Source-accepted `order` narrowing (#102 Q5c (i′), unsigned)

Owner decision (2026-12-13, list 19 item 11, Q5c option (i′)): narrow `order` to the values the
pinned TileLang source (`tile-ai/tilelang@35850c06875bcc84751417982bf7b4d662bafdbc`) accepts,
without altering the frozen definitions (`pipelineKey`, `pipelineSteps`) or signed rows
(`pipelineSteps_eq_serial`, `runSteps_eq_of_perm`) above.

Pinned source validation (after filtering replayable scalar `Bind` statements in
`src/transform/pipeline_planning.cc:338-361, 1079-1114`):
* `src/transform/inject_pipeline.cc:3615-3637` and `pipeline_planning.cc:359, 933-934`:
  `pipeline_orders.size() == k` and `pipeline_stages.size() == k`, matching the `k` scheduled
  statements of the loop body.
* `src/transform/inject_pipeline.cc:3236-3247` (`ValidatePipelineBody`):
  `ICHECK(!used_orders.count(order))` ("Two statements in the software pipeline cannot have the
  same order"), requiring every scheduled statement's `order` entry to be distinct (`order.Nodup`).
* `src/transform/inject_pipeline.cc:1234-1243` (`BuildPipeline`): sorts `(anno.order, block)` from
  the unordered map `pipeline_info_` with `std::sort(..., lhs.first < rhs.first)`; distinctness
  of `order` makes the emitted schedule uniquely determined without depending on sort stability.

Every definition and theorem in this section is unsigned and sits beside the frozen R2/R3 rows. -/

/-- Unsigned (#102 Q5c (i′)). Source-accepted `order` list for a `k`-statement pipeline body:
exactly `k` entries (`inject_pipeline.cc:3619, 3626`) with no duplicate order value
(`ValidatePipelineBody`, `inject_pipeline.cc:3238-3247`). -/
def ValidOrder (k : Nat) (order : List Nat) : Prop :=
  order.length = k ∧ order.Nodup

instance (k : Nat) (order : List Nat) : Decidable (ValidOrder k order) :=
  inferInstanceAs (Decidable (order.length = k ∧ order.Nodup))

/-- Unsigned (#102 Q5c (i′)). Source-accepted `(order, stage)` pair for a `k`-statement body:
`order` satisfies `ValidOrder k` and `stage` has length `k` (`inject_pipeline.cc:3619, 3626`). -/
def ValidStageOrder (k : Nat) (order stage : List Nat) : Prop :=
  ValidOrder k order ∧ stage.length = k

instance (k : Nat) (order stage : List Nat) : Decidable (ValidStageOrder k order stage) :=
  inferInstanceAs (Decidable (ValidOrder k order ∧ stage.length = k))

/-- Unsigned (#102 Q5c (i′)). Checked pipeline schedule: returns `some (pipelineSteps n k order stage)`
when `(order, stage)` is accepted by the pinned source (`ValidStageOrder k order stage`), and
`none` when `order` has duplicate entries or `order`/`stage` has the wrong length. -/
def pipelineStepsChecked (n k : Nat) (order stage : List Nat) : Option (List (Nat × Nat)) :=
  if ValidStageOrder k order stage then some (pipelineSteps n k order stage) else none

/-- Unsigned (#102 Q5c (i′)). The identity order `[0, …, k - 1]` is source-accepted. -/
theorem validOrder_range (k : Nat) : ValidOrder k (List.range k) :=
  ⟨List.length_range, List.nodup_range⟩

/-- Unsigned (#102 Q5c (i′)). The identity schedule `(List.range k, List.replicate k 0)` is
source-accepted. -/
theorem validStageOrder_identity (k : Nat) :
    ValidStageOrder k (List.range k) (List.replicate k 0) :=
  ⟨validOrder_range k, List.length_replicate⟩

private theorem nodup_getElem_inj {α : Type} :
    ∀ {l : List α}, l.Nodup → ∀ {i j : Nat} (hi : i < l.length) (hj : j < l.length),
      l[i] = l[j] → i = j
  | [], _, _, _, hi, _, _ => absurd hi (Nat.not_lt_zero _)
  | a :: t, hnd, i, j, hi, hj, heq => by
    obtain ⟨ha, ht⟩ := List.nodup_cons.mp hnd
    cases i with
    | zero =>
      cases j with
      | zero => rfl
      | succ j' =>
        simp only [List.getElem_cons_zero, List.getElem_cons_succ] at heq
        exact absurd (heq ▸ List.getElem_mem (Nat.lt_of_succ_lt_succ hj)) ha
    | succ i' =>
      cases j with
      | zero =>
        simp only [List.getElem_cons_zero, List.getElem_cons_succ] at heq
        exact absurd (heq.symm ▸ List.getElem_mem (Nat.lt_of_succ_lt_succ hi)) ha
      | succ j' =>
        simp only [List.getElem_cons_succ] at heq
        exact congrArg Nat.succ (nodup_getElem_inj ht (Nat.lt_of_succ_lt_succ hi)
          (Nat.lt_of_succ_lt_succ hj) heq)

/-- Unsigned (#102 Q5c (i′)). Under `ValidOrder k order`, no two distinct steps in a `k`-statement
loop body share a `pipelineKey` (so tie-breaking never fires). -/
theorem pipelineKey_inj_of_validOrder {k : Nat} {order stage : List Nat}
    (ho : ValidOrder k order) {x y : Nat × Nat} (hx : x.2 < k) (hy : y.2 < k)
    (h : pipelineKey order stage x = pipelineKey order stage y) : x = y := by
  obtain ⟨hlen, hnd⟩ := ho
  have hx' : x.2 < order.length := by omega
  have hy' : y.2 < order.length := by omega
  have h1 : x.1 + stage.getD x.2 0 = y.1 + stage.getD y.2 0 := congrArg Prod.fst h
  have h2 : order.getD x.2 0 = order.getD y.2 0 := congrArg Prod.snd h
  rw [List.getD_eq_getElem?_getD, List.getD_eq_getElem?_getD,
    List.getElem?_eq_getElem hx', List.getElem?_eq_getElem hy'] at h2
  simp only [Option.getD_some] at h2
  have hj : x.2 = y.2 := nodup_getElem_inj hnd hx' hy' h2
  have hi : x.1 = y.1 := by rw [hj] at h1; omega
  exact Prod.ext hi hj

/-- Unsigned (#102 Q5c (i′)). Under `ValidOrder k order`, every `keyLe`-sorted permutation of
`serialSteps n k` equals `pipelineSteps n k order stage`: the schedule is uniquely determined
without relying on sort stability (matching `inject_pipeline.cc:1238` `std::sort`). -/
theorem pipelineSteps_unique_of_validOrder {n k : Nat} {order stage : List Nat}
    (ho : ValidOrder k order) {l : List (Nat × Nat)}
    (hp : l.Perm (serialSteps n k))
    (hs : l.Pairwise fun x y => keyLe (pipelineKey order stage x) (pipelineKey order stage y)) :
    l = pipelineSteps n k order stage := by
  have hmem_lt : ∀ a ∈ serialSteps n k, a.2 < k := by
    intro a ha
    unfold serialSteps at ha
    simp only [List.mem_flatMap, List.mem_map, List.mem_range] at ha
    rcases ha with ⟨_, _, _, hj, rfl⟩
    exact hj
  refine List.Perm.eq_of_pairwise ?_ hs (pipelineSteps_sorted n k order stage)
    (hp.trans (pipelineSteps_perm n k order stage).symm)
  intro a b ha hb hab hba
  have ha_ser : a ∈ serialSteps n k := hp.subset ha
  have hb_ser : b ∈ serialSteps n k := (pipelineSteps_perm n k order stage).subset hb
  have hkey : pipelineKey order stage a = pipelineKey order stage b := by
    simp only [keyLe, Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hab hba
    exact Prod.ext (by omega) (by omega)
  exact pipelineKey_inj_of_validOrder ho (hmem_lt a ha_ser) (hmem_lt b hb_ser) hkey

/-- Unsigned (#102 Q5c (i′)). Characterization of `pipelineStepsChecked = some l`. -/
theorem pipelineStepsChecked_eq_some_iff (n k : Nat) (order stage : List Nat)
    (l : List (Nat × Nat)) :
    pipelineStepsChecked n k order stage = some l ↔
      ValidStageOrder k order stage ∧ l = pipelineSteps n k order stage := by
  unfold pipelineStepsChecked
  by_cases h : ValidStageOrder k order stage
  · simp [h, eq_comm]
  · simp [h]

/-- Unsigned (#102 Q5c (i′)). Characterization of `pipelineStepsChecked = none`. -/
theorem pipelineStepsChecked_eq_none_iff (n k : Nat) (order stage : List Nat) :
    pipelineStepsChecked n k order stage = none ↔ ¬ ValidStageOrder k order stage := by
  unfold pipelineStepsChecked
  by_cases h : ValidStageOrder k order stage <;> simp [h]

/-- Unsigned (#102 Q5c (i′)). Checked identity schedule equals `some (serialSteps n k)`. -/
theorem pipelineStepsChecked_identity (n k : Nat) :
    pipelineStepsChecked n k (List.range k) (List.replicate k 0) = some (serialSteps n k) := by
  rw [pipelineStepsChecked_eq_some_iff]
  exact ⟨validStageOrder_identity k, (pipelineSteps_identity n k).symm⟩

/-- Unsigned (#102 Q5c (i′)). Checked obligation theorem: for any source-accepted `(order, stage)`
schedule, if every pair run in opposite order to the serial loop commutes, the pipelined loop
gives the serial loop's result. -/
theorem pipelineStepsChecked_eq_serial (run : Nat × Nat → σ → σ) (n k : Nat)
    (order stage : List Nat) {sched : List (Nat × Nat)}
    (hchk : pipelineStepsChecked n k order stage = some sched)
    (h : ∀ x y, [x, y].Sublist sched → [y, x].Sublist (serialSteps n k) → Commutes run x y)
    (s : σ) :
    runSteps run sched s = runSteps run (serialSteps n k) s := by
  obtain ⟨_, rfl⟩ := (pipelineStepsChecked_eq_some_iff n k order stage sched).mp hchk
  exact pipelineSteps_eq_serial run n k order stage h s

/-- Unsigned (#102). Under `stage = [1, 0]` (reordering a dependent write-then-read pair within
each iteration), the `writeRead` body fails the commutation obligation of `pipelineSteps_eq_serial`
(even though `(order, stage) = ([0, 1], [1, 0])` satisfies `ValidStageOrder 2`). -/
theorem writeRead_stage10_fails_obligation :
    ValidStageOrder 2 [0, 1] [1, 0] ∧
    ¬ ∀ x y, [x, y].Sublist (pipelineSteps 2 2 [0, 1] [1, 0]) →
      [y, x].Sublist (serialSteps 2 2) → Commutes writeRead x y := by
  refine ⟨by decide, fun h => ?_⟩
  have hc := h (0, 1) (0, 0) (by rw [pipelineSteps_writeRead]; decide) (by decide) (0, [])
  revert hc; decide

end VeriTile.TileLang.Erase
