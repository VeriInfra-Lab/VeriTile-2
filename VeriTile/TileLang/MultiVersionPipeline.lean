import VeriTile.TileLang.Erase

/-! Unsigned (#1550, #102 Q2 (b)): multi-version buffer reading of hand-written `order`/`stage`
schedules. All definitions and theorems in this module are unsigned and await owner signature.

Under the single-buffer source reading of `VeriTile.TileLang.Erase.pipelineSteps_eq_serial`
(#1403, Q2 (a)), the standard GEMM copy/compute schedule `order = [0, 1]`, `stage = [0, 1]`
fails the commutation obligation because iteration `i + 1`'s write overwrites the sole buffer
before iteration `i`'s read consumes it (`[2, 2]` instead of `[1, 2]`).

Pinned TileLang sources at `tile-ai/tilelang@35850c06875bcc84751417982bf7b4d662bafdbc`
(`src/transform/inject_pipeline.cc`):
* `L67-72`: `PipelineAnnotation` (`stage`, `order`).
* `L77-80`, `L1431-1461`: `BufferAccessInfo` and `GetBufferAccessInfo()` compute `def` (the
  minimum stage among blocks writing a buffer, `-1` if none) and `use` (the maximum stage among
  blocks reading it, `-1` if none).
* `L1478-1533`: `ComputeBufferVersions()` returns `1` when `def == -1`; otherwise sets the
  upper bound `num_versions = use - def + 1` (`L1489`), and when `num_versions >= 2` decrements
  it by `1` unless some writer block and reader block on the buffer satisfy
  `writer.order < reader.order && writer.stage < reader.stage` with potentially conflicting
  regions (`L1490-1531`).
* `L1221-1233`: `BuildPipeline()` remaps every pipeline buffer with `num_versions > 1` via
  `RewriteAllocBuffer(buffer, num_versions)` (`L1541-1550`), prepending an outer dimension of
  extent `num_versions`.
* `L1018-1149` (specifically `L1056`, `L1094`, `L1130-1132`, `L1145-1147`):
  `PipelineBodyRewriter` prepends `floormod(loop_var - min, num_versions)` to every load,
  store, buffer region, and access pointer of a remapped buffer.
* `L1234-1256`, `L2885-2919`: `EmitImpl` emits statements in ascending `order` across prologue,
  body, and epilogue using `skewed_loop_var = new_loop_var - stage`, placing step `(i, j)` at
  key `(i + stage j, order j)` (matching `VeriTile.TileLang.Erase.pipelineKey`).

Model and premises:
* **Buffer multi-versioning (`mvStep`):** a single-version step function
  `body : Nat × Nat → SVState BufId β σ → SVState BufId β σ` is lifted to a multi-version state
  `MVState BufId β σ` in which each pipelined buffer `b` is indexed at `versionSlot versions b i`
  (`0` when `versions b ≤ 1`, else `i % versions b`), while non-pipelined state `ext : σ`
  (global memory, accumulators, output logs) is shared across iterations.
* **Pipelined-vs-serial obligation (`MultiVersionObligation`):** the commutation obligation of
  `Erase.pipelineSteps_eq_serial` restated over `mvStep versions body`. It yields full-state
  equivalence with the multi-version serial loop (`mvPipeline_eq_mvSerial`).
* **Single-version correspondence premise (`IterBufferIndependent`):** relating the observable
  external state `.ext` of the multi-version serial loop back to the original single-version
  serial loop (`mvPipeline_ext_eq_svSerial`) requires each iteration's `.ext` update not to
  depend on stale pipelined-buffer values from prior iterations (e.g. each pipelined buffer is
  overwritten before read within an iteration). Multi-versioning a loop-carried buffer violates
  this premise and can diverge from the single-version serial loop even when pipelined and
  serial multi-version runs agree.
* **Version-count analysis premise and limit:** `tilelangComputeBufferVersions` transcribes
  `ComputeBufferVersions` (`L1478-1533`) under conservative conflict (assuming every ordered
  cross-stage writer/reader pair may conflict). It equals the pinned count when no ordered
  cross-stage pair exists or at least one such pair may conflict; otherwise (when every ordered
  cross-stage pair has regions that `PipelineRegionsMayConflict` proves disjoint), the pinned
  pass allocates one fewer version, and this result does not apply (over-approximating versions
  is the unsound direction for a claim about the compiled kernel). Because
  `GetBufferAccessInfo` updates `def` on writes (`min`) and `use` on reads (`max`), the
  formula guarantees `pairRequiredVersions` for every writer/reader pair (`stage w < stage r`),
  and covers all conflicts on buffer `b` when all writes to `b` occur in stage `def` and no read
  precedes `def` (`tilelangComputeBufferVersions_sufficient`).
* Nothing in this module changes admission (`order` and `stage` still fail admission) or any
  signed row of `VeriTile.TileLang.Erase`. -/
namespace VeriTile.TileLang.MultiVersionPipeline

open VeriTile.TileLang.Erase

/-! ### Multi-version and single-version state -/

/-- Unsigned (#1550, #102 Q2 (b)). Multi-version pipeline state: `bufs b v` is version `v` of
pipelined buffer `b`, and `ext` holds all non-pipelined state (global memory, accumulators,
output logs). -/
structure MVState (BufId β σ : Type) where
  bufs : BufId → Nat → β
  ext : σ

/-- Unsigned (#1550, #102 Q2 (b)). Single-version (source) state: one value per pipelined buffer
name, plus non-pipelined external state `ext`. -/
structure SVState (BufId β σ : Type) where
  buf : BufId → β
  ext : σ

/-- Unsigned (#1550, #102 Q2 (b)). Initial multi-version state replicating each buffer's initial
value across all version slots. -/
def initMVState {BufId β σ : Type} (initBuf : BufId → β) (ext₀ : σ) : MVState BufId β σ where
  bufs b _ := initBuf b
  ext := ext₀

/-- Unsigned (#1550, #102 Q2 (b)). Version slot accessed by 0-based iteration `i` for buffer `b`.
When `versions b ≤ 1`, buffer `b` is not remapped (`inject_pipeline.cc:1230`) and uses slot `0`;
otherwise it is indexed by `i % versions b` (`inject_pipeline.cc:1130-1131, 1145-1146`). -/
def versionSlot {BufId : Type} (versions : BufId → Nat) (b : BufId) (i : Nat) : Nat :=
  if versions b ≤ 1 then 0 else i % versions b

theorem versionSlot_le_one {BufId : Type} (versions : BufId → Nat) {b : BufId}
    (h : versions b ≤ 1) (i : Nat) :
    versionSlot versions b i = 0 := by
  simp [versionSlot, h]

theorem versionSlot_eq_mod {BufId : Type} (versions : BufId → Nat) {b : BufId}
    (h : 0 < versions b) (i : Nat) :
    versionSlot versions b i = i % versions b := by
  unfold versionSlot
  split
  · rename_i hle
    have h1 : versions b = 1 := by omega
    rw [h1, Nat.mod_one]
  · rfl

theorem versionSlot_lt {BufId : Type} (versions : BufId → Nat) {b : BufId}
    (h : 0 < versions b) (i : Nat) :
    versionSlot versions b i < versions b := by
  rw [versionSlot_eq_mod versions h]
  exact Nat.mod_lt i h

/-- Unsigned (#1550, #102 Q2 (b)). Two iterations strictly closer than `versions b` map to
distinct version slots of buffer `b`. -/
theorem versionSlot_ne_of_sub_lt {BufId : Type} (versions : BufId → Nat) {b : BufId}
    {i₁ i₂ : Nat} (hlt : i₂ < i₁) (hdiff : i₁ - i₂ < versions b) :
    versionSlot versions b i₁ ≠ versionSlot versions b i₂ := by
  have hpos : 0 < versions b := by omega
  rw [versionSlot_eq_mod versions hpos, versionSlot_eq_mod versions hpos]
  intro hmod
  have h1 := Nat.div_add_mod i₁ (versions b)
  have h2 := Nat.div_add_mod i₂ (versions b)
  have hq : i₂ / versions b < i₁ / versions b := by
    match Nat.lt_or_ge (i₂ / versions b) (i₁ / versions b) with
    | Or.inl h => exact h
    | Or.inr hge =>
      have hmul : versions b * (i₁ / versions b) ≤ versions b * (i₂ / versions b) :=
        Nat.mul_le_mul_left (versions b) hge
      omega
  have hmul : versions b * (i₂ / versions b + 1) ≤ versions b * (i₁ / versions b) :=
    Nat.mul_le_mul_left (versions b) hq
  rw [Nat.mul_add, Nat.mul_one] at hmul
  omega

/-- Extract the single-version view seen by iteration `i` from a multi-version state. -/
def sliceAt {BufId β σ : Type} (versions : BufId → Nat) (i : Nat)
    (s : MVState BufId β σ) : SVState BufId β σ where
  buf b := s.bufs b (versionSlot versions b i)
  ext := s.ext

/-- Write a single-version result back into iteration `i`'s version slots. -/
def writeSlice {BufId β σ : Type} (versions : BufId → Nat) (i : Nat)
    (s : MVState BufId β σ) (sv : SVState BufId β σ) : MVState BufId β σ where
  bufs b v := if v = versionSlot versions b i then sv.buf b else s.bufs b v
  ext := sv.ext

@[simp] theorem sliceAt_writeSlice {BufId β σ : Type} (versions : BufId → Nat) (i : Nat)
    (s : MVState BufId β σ) (sv : SVState BufId β σ) :
    sliceAt versions i (writeSlice versions i s sv) = sv := by
  cases sv
  simp [sliceAt, writeSlice]

@[simp] theorem writeSlice_sliceAt {BufId β σ : Type} (versions : BufId → Nat) (i : Nat)
    (s : MVState BufId β σ) :
    writeSlice versions i s (sliceAt versions i s) = s := by
  cases s
  simp only [writeSlice, sliceAt, MVState.mk.injEq, and_true]
  funext b v
  split
  · rename_i hv; rw [hv]
  · rfl

@[simp] theorem writeSlice_writeSlice {BufId β σ : Type} (versions : BufId → Nat) (i : Nat)
    (s : MVState BufId β σ) (sv₁ sv₂ : SVState BufId β σ) :
    writeSlice versions i (writeSlice versions i s sv₁) sv₂ = writeSlice versions i s sv₂ := by
  simp only [writeSlice, MVState.mk.injEq, and_true]
  funext b v
  split <;> simp_all

/-- Unsigned (#1550, #102 Q2 (b)). Multi-version lifting of a single-version step function
`body`: step `(i, j)` reads and writes every pipelined buffer `b` at slot
`versionSlot versions b i` and updates external state `ext`. -/
def mvStep {BufId β σ : Type} (versions : BufId → Nat)
    (body : Nat × Nat → SVState BufId β σ → SVState BufId β σ)
    (step : Nat × Nat) (s : MVState BufId β σ) : MVState BufId β σ :=
  writeSlice versions step.1 s (body step (sliceAt versions step.1 s))

/-! ### Multi-version obligation and single-version correspondence -/

/-- Unsigned (#1550, #102 Q2 (b)). The pipelined-vs-serial commutation obligation of
`Erase.pipelineSteps_eq_serial` restated over the multi-version step semantics
`mvStep versions body`. -/
def MultiVersionObligation {BufId β σ : Type} (versions : BufId → Nat)
    (body : Nat × Nat → SVState BufId β σ → SVState BufId β σ)
    (n k : Nat) (order stage : List Nat) : Prop :=
  ∀ x y, [x, y].Sublist (pipelineSteps n k order stage) →
    [y, x].Sublist (serialSteps n k) →
    Commutes (mvStep versions body) x y

/-- Unsigned (#1550, #102 Q2 (b)). Under `MultiVersionObligation`, running the pipelined
schedule over the multi-version state equals running the serial loop over the multi-version
state. -/
theorem mvPipeline_eq_mvSerial {BufId β σ : Type} (versions : BufId → Nat)
    (body : Nat × Nat → SVState BufId β σ → SVState BufId β σ)
    (n k : Nat) (order stage : List Nat)
    (h : MultiVersionObligation versions body n k order stage)
    (s : MVState BufId β σ) :
    runSteps (mvStep versions body) (pipelineSteps n k order stage) s =
      runSteps (mvStep versions body) (serialSteps n k) s :=
  pipelineSteps_eq_serial (mvStep versions body) n k order stage h s

/-- Running any sequence of statements belonging to the same iteration `i` under `mvStep`
executes `body` on `sliceAt versions i s` and writes the result back to iteration `i`'s slots. -/
theorem runSteps_mv_sameIter {BufId β σ : Type} (versions : BufId → Nat)
    (body : Nat × Nat → SVState BufId β σ → SVState BufId β σ)
    (i : Nat) :
    ∀ (js : List Nat) (s : MVState BufId β σ),
      runSteps (mvStep versions body) (js.map (i, ·)) s =
        writeSlice versions i s (runSteps body (js.map (i, ·)) (sliceAt versions i s))
  | [], s => by simp
  | j :: js, s => by
    simp only [List.map_cons, runSteps_cons, mvStep]
    rw [runSteps_mv_sameIter versions body i js, sliceAt_writeSlice, writeSlice_writeSlice]

private theorem runSteps_append {α σ : Type} (run : α → σ → σ) :
    ∀ (l₁ l₂ : List α) (s : σ),
      runSteps run (l₁ ++ l₂) s = runSteps run l₂ (runSteps run l₁ s)
  | [], _, _ => rfl
  | a :: l₁, l₂, s => by
    simp only [List.cons_append, runSteps_cons]
    exact runSteps_append run l₁ l₂ (run a s)

/-- Unsigned (#1550, #102 Q2 (b)). Iteration-local buffer independence: each iteration's
external-state update over the `k` body statements depends only on the incoming external state
`.ext`, not on stale values left in the pipelined buffers by earlier iterations. -/
def IterBufferIndependent {BufId β σ : Type}
    (body : Nat × Nat → SVState BufId β σ → SVState BufId β σ) (k : Nat) : Prop :=
  ∀ (i : Nat) (sv₁ sv₂ : SVState BufId β σ), sv₁.ext = sv₂.ext →
    (runSteps body ((List.range k).map (i, ·)) sv₁).ext =
      (runSteps body ((List.range k).map (i, ·)) sv₂).ext

/-- Unsigned (#1550, #102 Q2 (b)). For an iteration-local body, the serial multi-version loop
produces the exact same external state `.ext` as the original single-version serial loop. -/
theorem runSteps_mv_serial_ext_eq_sv {BufId β σ : Type} (versions : BufId → Nat)
    (body : Nat × Nat → SVState BufId β σ → SVState BufId β σ)
    (n k : Nat) (hlocal : IterBufferIndependent body k)
    (s : MVState BufId β σ) (sv : SVState BufId β σ) (hext : s.ext = sv.ext) :
    (runSteps (mvStep versions body) (serialSteps n k) s).ext =
      (runSteps body (serialSteps n k) sv).ext := by
  unfold serialSteps
  suffices ∀ (iters : List Nat) (s : MVState BufId β σ) (sv : SVState BufId β σ),
      s.ext = sv.ext →
      (runSteps (mvStep versions body) (iters.flatMap fun i => (List.range k).map (i, ·)) s).ext =
        (runSteps body (iters.flatMap fun i => (List.range k).map (i, ·)) sv).ext from
    this (List.range n) s sv hext
  intro iters
  induction iters with
  | nil => intro s sv h; simpa using h
  | cons i rest ih =>
    intro s sv h
    simp only [List.flatMap_cons]
    rw [runSteps_append, runSteps_append, runSteps_mv_sameIter]
    apply ih
    simp only [writeSlice]
    exact hlocal i (sliceAt versions i s) sv h

/-- Unsigned (#1550, #102 Q2 (b)). End-to-end equivalence: under `IterBufferIndependent` and
`MultiVersionObligation`, the multi-version pipelined schedule produces the exact same external
state `.ext` as the original single-version serial loop. -/
theorem mvPipeline_ext_eq_svSerial {BufId β σ : Type} (versions : BufId → Nat)
    (body : Nat × Nat → SVState BufId β σ → SVState BufId β σ)
    (n k : Nat) (order stage : List Nat)
    (hlocal : IterBufferIndependent body k)
    (hcomm : MultiVersionObligation versions body n k order stage)
    (s : MVState BufId β σ) (sv : SVState BufId β σ) (hext : s.ext = sv.ext) :
    (runSteps (mvStep versions body) (pipelineSteps n k order stage) s).ext =
      (runSteps body (serialSteps n k) sv).ext := by
  rw [mvPipeline_eq_mvSerial versions body n k order stage hcomm s]
  exact runSteps_mv_serial_ext_eq_sv versions body n k hlocal s sv hext

/-! ### Reversed-pair characterization for `Erase.pipelineSteps` -/

private theorem keyLe_trans (order stage : List Nat) :
    ∀ a b c : Nat × Nat,
      keyLe (pipelineKey order stage a) (pipelineKey order stage b) = true →
      keyLe (pipelineKey order stage b) (pipelineKey order stage c) = true →
      keyLe (pipelineKey order stage a) (pipelineKey order stage c) = true := by
  intro a b c
  simp only [keyLe, Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq]
  omega

private theorem keyLe_total (order stage : List Nat) :
    ∀ a b : Nat × Nat,
      (keyLe (pipelineKey order stage a) (pipelineKey order stage b) ||
        keyLe (pipelineKey order stage b) (pipelineKey order stage a)) = true := by
  intro a b
  simp only [keyLe, Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq]
  omega

private theorem nodup_map_of_inj {α β : Type} {f : α → β} {l : List α}
    (hnd : l.Nodup) (hinj : ∀ a₁ a₂, f a₁ = f a₂ → a₁ = a₂) : (l.map f).Nodup := by
  rw [List.Nodup, List.pairwise_map]
  exact hnd.imp fun hne heq => hne (hinj _ _ heq)

private theorem nodup_flatMap_of {α β : Type} {l : List α} {f : α → List β}
    (hl : l.Nodup) (hf : ∀ a ∈ l, (f a).Nodup)
    (hdisj : ∀ a₁ ∈ l, ∀ a₂ ∈ l, a₁ ≠ a₂ → ∀ b ∈ f a₁, b ∉ f a₂) :
    (l.flatMap f).Nodup := by
  induction l with
  | nil => exact List.nodup_nil
  | cons a rest ih =>
    obtain ⟨ha, hrest⟩ := List.nodup_cons.mp hl
    simp only [List.flatMap_cons, List.nodup_append]
    refine ⟨hf a List.mem_cons_self,
      ih hrest (fun x hx => hf x (List.mem_cons_of_mem a hx))
        (fun x hx y hy => hdisj x (List.mem_cons_of_mem a hx) y (List.mem_cons_of_mem a hy)), ?_⟩
    intro b hb c hc heq
    subst heq
    rcases List.mem_flatMap.mp hc with ⟨y, hy, hby⟩
    exact hdisj a List.mem_cons_self y (List.mem_cons_of_mem a hy) (fun h => ha (h ▸ hy)) b hb hby

theorem mem_serialSteps {n k : Nat} {x : Nat × Nat} :
    x ∈ serialSteps n k ↔ x.1 < n ∧ x.2 < k := by
  unfold serialSteps
  simp only [List.mem_flatMap, List.mem_map, List.mem_range]
  constructor
  · rintro ⟨i, hi, j, hj, rfl⟩; exact ⟨hi, hj⟩
  · rintro ⟨hi, hj⟩; exact ⟨x.1, hi, x.2, hj, rfl⟩

theorem serialSteps_nodup (n k : Nat) : (serialSteps n k).Nodup := by
  unfold serialSteps
  apply nodup_flatMap_of List.nodup_range
  · intro i _
    exact nodup_map_of_inj List.nodup_range (fun _ _ h => (Prod.mk.inj h).2)
  · intro i₁ _ i₂ _ hne p hp₁ hp₂
    rcases List.mem_map.mp hp₁ with ⟨_, _, rfl⟩
    rcases List.mem_map.mp hp₂ with ⟨_, _, heq⟩
    exact hne (Prod.mk.inj heq).1.symm

theorem pipelineSteps_nodup (n k : Nat) (order stage : List Nat) :
    (pipelineSteps n k order stage).Nodup :=
  (pipelineSteps_perm n k order stage).nodup_iff.mpr (serialSteps_nodup n k)

private theorem pairwise_sublist_pair {α : Type} {R : α → α → Prop} {l : List α} {a b : α}
    (hpw : l.Pairwise R) (hsub : [a, b].Sublist l) : R a b := by
  have h := hpw.sublist hsub
  cases h with
  | cons ha _ => exact ha b List.mem_cons_self

private theorem nodup_not_both_sublist {α : Type} {l : List α} {a b : α}
    (hnd : l.Nodup) (hab : [a, b].Sublist l) (hba : [b, a].Sublist l) : a = b := by
  induction l with
  | nil => cases hab
  | cons x xs ih =>
    obtain ⟨hx, hxs⟩ := List.nodup_cons.mp hnd
    cases hab with
    | cons _ hab' =>
      cases hba with
      | cons _ hba' => exact ih hxs hab' hba'
      | cons₂ _ hba' =>
        have ha_mem : a ∈ xs := hab'.subset List.mem_cons_self
        have hb_mem : b ∈ xs := hab'.subset (List.mem_cons_of_mem a List.mem_cons_self)
        exact absurd hb_mem hx
    | cons₂ _ hab' =>
      cases hba with
      | cons _ hba' =>
        have ha_mem : a ∈ xs := hba'.subset (List.mem_cons_of_mem b List.mem_cons_self)
        exact absurd ha_mem hx
      | cons₂ _ _ => rfl

/-- In `serialSteps n k`, any ordered pair `[a, b]` is strictly increasing in lexicographic
`(iteration, statement)` order and both components are in bounds. -/
theorem serialSteps_sublist_lt {n k : Nat} {a b : Nat × Nat}
    (h : [a, b].Sublist (serialSteps n k)) :
    (a.1 < b.1 ∨ (a.1 = b.1 ∧ a.2 < b.2)) ∧ a.1 < n ∧ a.2 < k ∧ b.1 < n ∧ b.2 < k := by
  have ha := mem_serialSteps.mp (h.subset List.mem_cons_self)
  have hb := mem_serialSteps.mp (h.subset (List.mem_cons_of_mem a List.mem_cons_self))
  have hpw : (serialSteps n k).Pairwise (fun x y => x.1 < y.1 ∨ (x.1 = y.1 ∧ x.2 < y.2)) := by
    unfold serialSteps
    simp only [List.pairwise_flatMap, List.pairwise_map, List.mem_map, List.mem_range]
    refine ⟨fun i _ => List.pairwise_lt_range.imp fun hlt => Or.inr ⟨trivial, hlt⟩,
      List.pairwise_lt_range.imp fun hlt => ?_⟩
    rintro _ ⟨_, _, rfl⟩ _ ⟨_, _, rfl⟩
    exact Or.inl hlt
  exact ⟨pairwise_sublist_pair (R := fun x y => x.1 < y.1 ∨ (x.1 = y.1 ∧ x.2 < y.2)) hpw h,
    ha.1, ha.2, hb.1, hb.2⟩

/-- Unsigned (#1550, #102 Q2 (b)). Strict key ordering on reversed pairs: because
`Erase.pipelineSteps` is a stable `mergeSort` of the duplicate-free list `serialSteps n k`,
any pair `(x, y)` that `pipelineSteps` runs in the opposite order to `serialSteps` must have
`pipelineKey order stage x < pipelineKey order stage y` strictly. -/
theorem pipelineSteps_reversed_key_lt {n k : Nat} {order stage : List Nat} {x y : Nat × Nat}
    (hp : [x, y].Sublist (pipelineSteps n k order stage))
    (hs : [y, x].Sublist (serialSteps n k)) :
    let kx := pipelineKey order stage x
    let ky := pipelineKey order stage y
    kx.1 < ky.1 ∨ (kx.1 = ky.1 ∧ kx.2 < ky.2) := by
  have hne : x ≠ y := by
    intro heq
    subst heq
    have hlt := (serialSteps_sublist_lt hs).1
    omega
  have hfalse : keyLe (pipelineKey order stage y) (pipelineKey order stage x) = false := by
    cases hle : keyLe (pipelineKey order stage y) (pipelineKey order stage x) with
    | false => rfl
    | true =>
      have hpw_yx : [y, x].Pairwise (fun a b =>
          keyLe (pipelineKey order stage a) (pipelineKey order stage b) = true) := by
        simp [hle]
      have hsub_yx : [y, x].Sublist (pipelineSteps n k order stage) :=
        List.sublist_mergeSort (keyLe_trans order stage) (keyLe_total order stage) hpw_yx hs
      exact absurd (nodup_not_both_sublist (pipelineSteps_nodup n k order stage) hp hsub_yx) hne
  simp only [keyLe, Bool.or_eq_false_iff, Bool.and_eq_false_iff, decide_eq_false_iff_not,
    beq_eq_false_iff_ne] at hfalse
  rcases hfalse with ⟨h1, h2⟩
  rcases h2 with h2 | h2
  · exact Or.inl (by omega)
  · by_cases heq : (pipelineKey order stage x).1 = (pipelineKey order stage y).1
    · exact Or.inr ⟨heq, by omega⟩
    · exact Or.inl (by omega)

/-- Unsigned (#1550, #102 Q2 (b)). Exact case split on any pair `(x, y)` reversed by
`pipelineSteps`: either an intra-iteration reordering (`x.1 = y.1 ∧ y.2 < x.2`) where `x` has a
strictly smaller `(stage, order)` key than `y`, or a cross-iteration reordering (`y.1 < x.1`)
where `stage x.2 < stage y.2` and `x.1 - y.1` is bounded by `stage y.2 - stage x.2` (strictly so
when `order y.2 ≤ order x.2`). -/
theorem pipelineSteps_reversed_cases {n k : Nat} {order stage : List Nat} {x y : Nat × Nat}
    (hp : [x, y].Sublist (pipelineSteps n k order stage))
    (hs : [y, x].Sublist (serialSteps n k)) :
    (x.1 < n ∧ x.2 < k ∧ y.1 < n ∧ y.2 < k) ∧
      ((x.1 = y.1 ∧ y.2 < x.2 ∧
          (stage.getD x.2 0 < stage.getD y.2 0 ∨
            (stage.getD x.2 0 = stage.getD y.2 0 ∧ order.getD x.2 0 < order.getD y.2 0))) ∨
       (y.1 < x.1 ∧ stage.getD x.2 0 < stage.getD y.2 0 ∧
          ((order.getD x.2 0 < order.getD y.2 0 ∧
              x.1 - y.1 ≤ stage.getD y.2 0 - stage.getD x.2 0) ∨
           (order.getD y.2 0 ≤ order.getD x.2 0 ∧
              x.1 - y.1 < stage.getD y.2 0 - stage.getD x.2 0)))) := by
  obtain ⟨hser, hy1, hy2, hx1, hx2⟩ := serialSteps_sublist_lt hs
  have hkey := pipelineSteps_reversed_key_lt hp hs
  simp only [pipelineKey] at hkey
  refine ⟨⟨hx1, hx2, hy1, hy2⟩, ?_⟩
  rcases hser with hiter | ⟨heq, hstmt⟩
  · right
    refine ⟨hiter, by omega, ?_⟩
    by_cases hord : order.getD x.2 0 < order.getD y.2 0
    · left; exact ⟨hord, by omega⟩
    · right; exact ⟨by omega, by omega⟩
  · left
    refine ⟨heq.symm, hstmt, ?_⟩
    omega

/-! ### Footprints, version-count requirement, and obligation discharge -/

/-- Unsigned (#1550, #102 Q2 (b)). Per-statement read/write footprint of a single-version loop
body `body` over pipelined buffers `BufId` and non-pipelined external state `σ`. -/
structure BodyFootprint {BufId β σ : Type}
    (body : Nat × Nat → SVState BufId β σ → SVState BufId β σ) where
  readsBuf : Nat → BufId → Prop
  writesBuf : Nat → BufId → Prop
  readsExt : Nat → Prop
  writesExt : Nat → Prop
  buf_frame : ∀ i j sv b, ¬ writesBuf j b → (body (i, j) sv).buf b = sv.buf b
  ext_frame : ∀ i j sv, ¬ writesExt j → (body (i, j) sv).ext = sv.ext
  buf_reads_determine : ∀ i j sv₁ sv₂ b, writesBuf j b →
    (∀ b', readsBuf j b' → sv₁.buf b' = sv₂.buf b') →
    (readsExt j → sv₁.ext = sv₂.ext) →
    (body (i, j) sv₁).buf b = (body (i, j) sv₂).buf b
  ext_reads_determine : ∀ i j sv₁ sv₂, writesExt j →
    (∀ b', readsBuf j b' → sv₁.buf b' = sv₂.buf b') →
    (readsExt j → sv₁.ext = sv₂.ext) →
    (body (i, j) sv₁).ext = (body (i, j) sv₂).ext

/-- Two statements conflict on pipelined buffer `b` (RAW, WAR, or WAW). -/
def BodyFootprint.bufConflict {BufId β σ : Type}
    {body : Nat × Nat → SVState BufId β σ → SVState BufId β σ}
    (fp : BodyFootprint body) (b : BufId) (j₁ j₂ : Nat) : Prop :=
  (fp.writesBuf j₁ b ∧ fp.readsBuf j₂ b) ∨
  (fp.writesBuf j₂ b ∧ fp.readsBuf j₁ b) ∨
  (fp.writesBuf j₁ b ∧ fp.writesBuf j₂ b)

/-- Two statements conflict on non-pipelined external state `ext` (RAW, WAR, or WAW). -/
def BodyFootprint.extConflict {BufId β σ : Type}
    {body : Nat × Nat → SVState BufId β σ → SVState BufId β σ}
    (fp : BodyFootprint body) (j₁ j₂ : Nat) : Prop :=
  (fp.writesExt j₁ ∧ fp.readsExt j₂) ∨
  (fp.writesExt j₂ ∧ fp.readsExt j₁) ∨
  (fp.writesExt j₁ ∧ fp.writesExt j₂)

/-- Two statements conflict on external state or on some pipelined buffer. -/
def BodyFootprint.stepConflict {BufId β σ : Type}
    {body : Nat × Nat → SVState BufId β σ → SVState BufId β σ}
    (fp : BodyFootprint body) (j₁ j₂ : Nat) : Prop :=
  fp.extConflict j₁ j₂ ∨ ∃ b, fp.bufConflict b j₁ j₂

/-- Unsigned (#1550, #102 Q2 (b)). Two multi-version steps `(i₁, j₁)` and `(i₂, j₂)` commute
whenever they have no external-state conflict and every pipelined buffer on which they conflict
is accessed at distinct version slots (`versionSlot versions b i₁ ≠ versionSlot versions b i₂`). -/
theorem mvStep_commutes_of_footprint {BufId β σ : Type}
    {body : Nat × Nat → SVState BufId β σ → SVState BufId β σ}
    (fp : BodyFootprint body) (versions : BufId → Nat)
    {i₁ j₁ i₂ j₂ : Nat}
    (hext : ¬ fp.extConflict j₁ j₂)
    (hbuf : ∀ b, fp.bufConflict b j₁ j₂ →
      versionSlot versions b i₁ ≠ versionSlot versions b i₂) :
    Commutes (mvStep versions body) (i₁, j₁) (i₂, j₂) := by
  intro s
  let sv₁ := sliceAt versions i₁ s
  let sv₂ := sliceAt versions i₂ s
  let s₁ := writeSlice versions i₁ s (body (i₁, j₁) sv₁)
  let s₂ := writeSlice versions i₂ s (body (i₂, j₂) sv₂)
  have hslice₂_buf : ∀ b', fp.readsBuf j₂ b' →
      (sliceAt versions i₂ s₁).buf b' = sv₂.buf b' := by
    intro b' hr₂
    change (if versionSlot versions b' i₂ = versionSlot versions b' i₁
      then (body (i₁, j₁) sv₁).buf b' else s.bufs b' (versionSlot versions b' i₂)) =
      s.bufs b' (versionSlot versions b' i₂)
    split
    · rename_i hv
      have hnw₁ : ¬ fp.writesBuf j₁ b' := fun hw₁ => hbuf b' (Or.inl ⟨hw₁, hr₂⟩) hv.symm
      rw [fp.buf_frame i₁ j₁ sv₁ b' hnw₁]
      exact congrArg (s.bufs b') hv.symm
    · rfl
  have hslice₂_ext : fp.readsExt j₂ → (sliceAt versions i₂ s₁).ext = sv₂.ext := by
    intro hr₂
    have hnw₁ : ¬ fp.writesExt j₁ := fun hw₁ => hext (Or.inl ⟨hw₁, hr₂⟩)
    exact fp.ext_frame i₁ j₁ sv₁ hnw₁
  have hslice₁_buf : ∀ b', fp.readsBuf j₁ b' →
      (sliceAt versions i₁ s₂).buf b' = sv₁.buf b' := by
    intro b' hr₁
    change (if versionSlot versions b' i₁ = versionSlot versions b' i₂
      then (body (i₂, j₂) sv₂).buf b' else s.bufs b' (versionSlot versions b' i₁)) =
      s.bufs b' (versionSlot versions b' i₁)
    split
    · rename_i hv
      have hnw₂ : ¬ fp.writesBuf j₂ b' := fun hw₂ => hbuf b' (Or.inr (Or.inl ⟨hw₂, hr₁⟩)) hv
      rw [fp.buf_frame i₂ j₂ sv₂ b' hnw₂]
      exact congrArg (s.bufs b') hv.symm
    · rfl
  have hslice₁_ext : fp.readsExt j₁ → (sliceAt versions i₁ s₂).ext = sv₁.ext := by
    intro hr₁
    have hnw₂ : ¬ fp.writesExt j₂ := fun hw₂ => hext (Or.inr (Or.inl ⟨hw₂, hr₁⟩))
    exact fp.ext_frame i₂ j₂ sv₂ hnw₂
  change writeSlice versions i₁ s₂ (body (i₁, j₁) (sliceAt versions i₁ s₂)) =
    writeSlice versions i₂ s₁ (body (i₂, j₂) (sliceAt versions i₂ s₁))
  simp only [writeSlice, MVState.mk.injEq]
  constructor
  · funext b v
    split
    · rename_i hv₁
      split
      · rename_i hv₂
        have hslot : versionSlot versions b i₁ = versionSlot versions b i₂ := hv₁.symm.trans hv₂
        by_cases hw₁ : fp.writesBuf j₁ b
        · have hnw₂ : ¬ fp.writesBuf j₂ b := fun hw₂ =>
            hbuf b (Or.inr (Or.inr ⟨hw₁, hw₂⟩)) hslot
          rw [fp.buf_reads_determine i₁ j₁ _ sv₁ b hw₁ hslice₁_buf hslice₁_ext]
          rw [fp.buf_frame i₂ j₂ (sliceAt versions i₂ s₁) b hnw₂]
          change (body (i₁, j₁) sv₁).buf b =
            if versionSlot versions b i₂ = versionSlot versions b i₁
            then (body (i₁, j₁) sv₁).buf b else s.bufs b (versionSlot versions b i₂)
          simp [hslot]
        · rw [fp.buf_frame i₁ j₁ (sliceAt versions i₁ s₂) b hw₁]
          by_cases hw₂ : fp.writesBuf j₂ b
          · rw [fp.buf_reads_determine i₂ j₂ _ sv₂ b hw₂ hslice₂_buf hslice₂_ext]
            change (if versionSlot versions b i₁ = versionSlot versions b i₂
              then (body (i₂, j₂) sv₂).buf b else s.bufs b (versionSlot versions b i₁)) =
              (body (i₂, j₂) sv₂).buf b
            simp [hslot]
          · rw [fp.buf_frame i₂ j₂ (sliceAt versions i₂ s₁) b hw₂]
            change (if versionSlot versions b i₁ = versionSlot versions b i₂
              then (body (i₂, j₂) sv₂).buf b else s.bufs b (versionSlot versions b i₁)) =
              (if versionSlot versions b i₂ = versionSlot versions b i₁
              then (body (i₁, j₁) sv₁).buf b else s.bufs b (versionSlot versions b i₂))
            simp only [hslot, ↓reduceIte]
            rw [fp.buf_frame i₂ j₂ sv₂ b hw₂, fp.buf_frame i₁ j₁ sv₁ b hw₁]
            change s.bufs b (versionSlot versions b i₂) = s.bufs b (versionSlot versions b i₁)
            rw [hslot]
      · rename_i hv₂
        change (body (i₁, j₁) (sliceAt versions i₁ s₂)).buf b =
          if v = versionSlot versions b i₁ then (body (i₁, j₁) sv₁).buf b else s.bufs b v
        simp only [hv₁, ↓reduceIte]
        by_cases hw₁ : fp.writesBuf j₁ b
        · exact fp.buf_reads_determine i₁ j₁ _ sv₁ b hw₁ hslice₁_buf hslice₁_ext
        · rw [fp.buf_frame i₁ j₁ (sliceAt versions i₁ s₂) b hw₁, fp.buf_frame i₁ j₁ sv₁ b hw₁]
          have hne : versionSlot versions b i₁ ≠ versionSlot versions b i₂ := fun e =>
            hv₂ (hv₁.trans e)
          change (if versionSlot versions b i₁ = versionSlot versions b i₂
            then (body (i₂, j₂) sv₂).buf b else s.bufs b (versionSlot versions b i₁)) =
            s.bufs b (versionSlot versions b i₁)
          simp [hne]
    · rename_i hv₁
      split
      · rename_i hv₂
        change (if v = versionSlot versions b i₂ then (body (i₂, j₂) sv₂).buf b else s.bufs b v) =
          (body (i₂, j₂) (sliceAt versions i₂ s₁)).buf b
        simp only [hv₂, ↓reduceIte]
        by_cases hw₂ : fp.writesBuf j₂ b
        · exact (fp.buf_reads_determine i₂ j₂ _ sv₂ b hw₂ hslice₂_buf hslice₂_ext).symm
        · rw [fp.buf_frame i₂ j₂ (sliceAt versions i₂ s₁) b hw₂, fp.buf_frame i₂ j₂ sv₂ b hw₂]
          have hne : versionSlot versions b i₂ ≠ versionSlot versions b i₁ := fun e =>
            hv₁ (hv₂.trans e)
          change s.bufs b (versionSlot versions b i₂) =
            (if versionSlot versions b i₂ = versionSlot versions b i₁
            then (body (i₁, j₁) sv₁).buf b else s.bufs b (versionSlot versions b i₂))
          simp [hne]
      · rename_i hv₂
        change (if v = versionSlot versions b i₂ then (body (i₂, j₂) sv₂).buf b else s.bufs b v) =
          (if v = versionSlot versions b i₁ then (body (i₁, j₁) sv₁).buf b else s.bufs b v)
        simp [hv₁, hv₂]
  · by_cases hw₁ : fp.writesExt j₁
    · have hnw₂ : ¬ fp.writesExt j₂ := fun hw₂ => hext (Or.inr (Or.inr ⟨hw₁, hw₂⟩))
      rw [fp.ext_reads_determine i₁ j₁ _ sv₁ hw₁ hslice₁_buf hslice₁_ext]
      rw [fp.ext_frame i₂ j₂ (sliceAt versions i₂ s₁) hnw₂]
      rfl
    · rw [fp.ext_frame i₁ j₁ (sliceAt versions i₁ s₂) hw₁]
      by_cases hw₂ : fp.writesExt j₂
      · rw [fp.ext_reads_determine i₂ j₂ _ sv₂ hw₂ hslice₂_buf hslice₂_ext]
        rfl
      · rw [fp.ext_frame i₂ j₂ (sliceAt versions i₂ s₁) hw₂]
        change (body (i₂, j₂) sv₂).ext = (body (i₁, j₁) sv₁).ext
        rw [fp.ext_frame i₂ j₂ sv₂ hw₂, fp.ext_frame i₁ j₁ sv₁ hw₁]
        rfl

/-- Unsigned (#1550, #102 Q2 (b)). Minimum version count required to separate cross-iteration
reversed executions of an earlier-stage statement `j₁` and a later-stage statement `j₂` that
conflict on a pipelined buffer:
* `stage j₂ - stage j₁ + 1` when `order j₁ < order j₂` (same-clock tie runs `j₁` before `j₂`,
  so `i₁ - i₂` reaches `stage j₂ - stage j₁`),
* `stage j₂ - stage j₁` when `order j₁ ≥ order j₂` (same-clock tie runs `j₂` before `j₁`,
  so `i₁ - i₂` is strictly below `stage j₂ - stage j₁`). -/
def pairRequiredVersions (order stage : List Nat) (j₁ j₂ : Nat) : Nat :=
  let s₁ := stage.getD j₁ 0
  let s₂ := stage.getD j₂ 0
  if s₁ < s₂ then
    if order.getD j₁ 0 < order.getD j₂ 0 then s₂ - s₁ + 1 else s₂ - s₁
  else 1

/-- Unsigned (#1550, #102 Q2 (b)). Structural validity of `(order, stage, versions)` for a
`k`-statement body with footprint `fp`:
1. Conflicting statements within an iteration keep their serial order (`stage` monotone, with
   `order` monotone on ties).
2. Statements in distinct stages do not conflict on non-pipelined external state `ext`.
3. Every pair of statements in distinct stages (`stage j₁ < stage j₂`) that conflict on
   pipelined buffer `b` has at least `pairRequiredVersions order stage j₁ j₂` versions of `b`. -/
structure ScheduleValidFor {BufId β σ : Type}
    {body : Nat × Nat → SVState BufId β σ → SVState BufId β σ}
    (fp : BodyFootprint body) (versions : BufId → Nat)
    (k : Nat) (order stage : List Nat) : Prop where
  intra_order : ∀ j₁ j₂, j₁ < k → j₂ < k → j₂ < j₁ → fp.stepConflict j₁ j₂ →
    stage.getD j₂ 0 < stage.getD j₁ 0 ∨
      (stage.getD j₂ 0 = stage.getD j₁ 0 ∧ order.getD j₂ 0 ≤ order.getD j₁ 0)
  cross_ext : ∀ j₁ j₂, j₁ < k → j₂ < k → stage.getD j₁ 0 < stage.getD j₂ 0 →
    ¬ fp.extConflict j₁ j₂
  cross_versions : ∀ j₁ j₂ b, j₁ < k → j₂ < k → stage.getD j₁ 0 < stage.getD j₂ 0 →
    fp.bufConflict b j₁ j₂ → pairRequiredVersions order stage j₁ j₂ ≤ versions b

/-- Unsigned (#1550, #102 Q2 (b)). Structural soundness theorem: `ScheduleValidFor` discharges
`MultiVersionObligation` for every trip count `n : Nat`. -/
theorem multiVersionObligation_of_scheduleValid {BufId β σ : Type}
    {body : Nat × Nat → SVState BufId β σ → SVState BufId β σ}
    {fp : BodyFootprint body} {versions : BufId → Nat}
    {k : Nat} {order stage : List Nat}
    (hv : ScheduleValidFor fp versions k order stage) (n : Nat) :
    MultiVersionObligation versions body n k order stage := by
  intro x y hp hs
  obtain ⟨⟨_, hx2, _, hy2⟩, hcases⟩ := pipelineSteps_reversed_cases hp hs
  rcases hcases with ⟨_, hstmt, hkey⟩ | ⟨hiter, hstg, hdiff⟩
  · -- Intra-iteration reversal: `y.2 < x.2`, so by `intra_order` they cannot conflict.
    have hnc : ¬ fp.stepConflict x.2 y.2 := by
      intro hc
      have hord := hv.intra_order x.2 y.2 hx2 hy2 hstmt hc
      omega
    exact mvStep_commutes_of_footprint fp versions
      (fun he => hnc (Or.inl he))
      (fun b hb => False.elim (hnc (Or.inr ⟨b, hb⟩)))
  · -- Cross-iteration reversal: `y.1 < x.1` and `stage x.2 < stage y.2`.
    apply mvStep_commutes_of_footprint fp versions (hv.cross_ext x.2 y.2 hx2 hy2 hstg)
    intro b hb
    have hreq := hv.cross_versions x.2 y.2 b hx2 hy2 hstg hb
    unfold pairRequiredVersions at hreq
    simp only [hstg, ↓reduceIte] at hreq
    rcases hdiff with ⟨hord, hle⟩ | ⟨hord, hlt⟩
    · simp only [hord, ↓reduceIte] at hreq
      exact versionSlot_ne_of_sub_lt versions hiter (by omega)
    · have hnord : ¬ (order.getD x.2 0 < order.getD y.2 0) := by omega
      simp only [hnord, ↓reduceIte] at hreq
      exact versionSlot_ne_of_sub_lt versions hiter (by omega)

/-- Unsigned (#1550, #102 Q2 (b)). End-to-end structural equivalence: an iteration-local body
with a valid multi-version schedule produces the exact same external state `.ext` under
`pipelineSteps` as the single-version serial loop, for every trip count `n : Nat`. -/
theorem mvPipeline_ext_eq_svSerial_of_scheduleValid {BufId β σ : Type}
    {body : Nat × Nat → SVState BufId β σ → SVState BufId β σ}
    {fp : BodyFootprint body} {versions : BufId → Nat}
    {k : Nat} {order stage : List Nat}
    (hlocal : IterBufferIndependent body k)
    (hv : ScheduleValidFor fp versions k order stage)
    (n : Nat) (s : MVState BufId β σ) (sv : SVState BufId β σ) (hext : s.ext = sv.ext) :
    (runSteps (mvStep versions body) (pipelineSteps n k order stage) s).ext =
      (runSteps body (serialSteps n k) sv).ext :=
  mvPipeline_ext_eq_svSerial versions body n k order stage hlocal
    (multiVersionObligation_of_scheduleValid hv n) s sv hext

/-! ### Transcription of pinned TileLang `ComputeBufferVersions` (`inject_pipeline.cc:1431-1533`) -/

/-- Unsigned (#1550, #102 Q2 (b)). Defining stage `def = min_{w ∈ writers} stage(w)`
(`src/transform/inject_pipeline.cc:1440-1450`), or `none` when `writers = []` (`def == -1`). -/
def defStage (stage : List Nat) : List Nat → Option Nat
  | [] => none
  | w :: ws =>
    match defStage stage ws with
    | none => some (stage.getD w 0)
    | some m => some (min (stage.getD w 0) m)

/-- Unsigned (#1550, #102 Q2 (b)). Last using stage `use = max_{r ∈ readers} stage(r)`
(`src/transform/inject_pipeline.cc:1452-1458`), or `none` when `readers = []` (`use == -1`). -/
def useStage (stage : List Nat) : List Nat → Option Nat
  | [] => none
  | r :: rs =>
    match useStage stage rs with
    | none => some (stage.getD r 0)
    | some m => some (max (stage.getD r 0) m)

/-- Unsigned (#1550, #102 Q2 (b)). The `need_multi_version` check of
`ComputeBufferVersions` (`src/transform/inject_pipeline.cc:1495-1527`) under conservative region
overlap: whether some writer `w` and reader `r` satisfy `order w < order r ∧ stage w < stage r`. -/
def hasOrderedCrossStagePair (order stage : List Nat) (writers readers : List Nat) : Bool :=
  writers.any fun w =>
    readers.any fun r =>
      decide (order.getD w 0 < order.getD r 0) && decide (stage.getD w 0 < stage.getD r 0)

/-- Unsigned (#1550, #102 Q2 (b)). Conservative-overlap transcription of `ComputeBufferVersions`
(`src/transform/inject_pipeline.cc:1478-1533`, no `double_buffer_scope` override):
* `1` when the buffer has no writer (`def == -1`), no reader, or `use < def` (`num_versions ≤ 1`);
* `use - def + 1` when `def < use` and some writer/reader pair has
  `order w < order r ∧ stage w < stage r`;
* `use - def` (`(use - def + 1) - 1`) otherwise when `def < use`.

**Limit (disjoint regions):** Equals the pinned count when no ordered cross-stage pair exists or at
least one such pair may conflict (`PipelineRegionsMayConflict`); otherwise (when every ordered
cross-stage pair has regions that `PipelineRegionsMayConflict` proves disjoint), the pinned pass
allocates one fewer version, and this result does not apply. -/
def tilelangComputeBufferVersions (order stage : List Nat) (writers readers : List Nat) : Nat :=
  match defStage stage writers, useStage stage readers with
  | none, _ => 1
  | some _, none => 1
  | some d, some u =>
    if u < d then 1
    else
      let base := u - d + 1
      if base ≥ 2 then
        if hasOrderedCrossStagePair order stage writers readers then base else base - 1
      else base

theorem defStage_le_of_mem {stage : List Nat} :
    ∀ {writers : List Nat} {w : Nat}, w ∈ writers →
      ∃ d, defStage stage writers = some d ∧ d ≤ stage.getD w 0
  | [], _, h => absurd h (List.not_mem_nil)
  | w₀ :: ws, w, hw => by
    simp only [List.mem_cons] at hw
    cases hws : defStage stage ws with
    | none =>
      rcases hw with rfl | hw'
      · exact ⟨stage.getD w 0, by simp [defStage, hws], Nat.le_refl _⟩
      · cases ws with
        | nil => cases hw'
        | cons x xs =>
          have ⟨d, hd, _⟩ := defStage_le_of_mem (stage := stage) (writers := x :: xs) List.mem_cons_self
          rw [hws] at hd; cases hd
    | some m =>
      rcases hw with rfl | hw'
      · exact ⟨min (stage.getD w 0) m, by simp [defStage, hws], Nat.min_le_left _ _⟩
      · obtain ⟨d, hd, hle⟩ := defStage_le_of_mem (stage := stage) hw'
        rw [hws] at hd; injection hd with hd; subst hd
        exact ⟨min (stage.getD w₀ 0) m, by simp [defStage, hws],
          Nat.le_trans (Nat.min_le_right _ _) hle⟩

theorem le_useStage_of_mem {stage : List Nat} :
    ∀ {readers : List Nat} {r : Nat}, r ∈ readers →
      ∃ u, useStage stage readers = some u ∧ stage.getD r 0 ≤ u
  | [], _, h => absurd h (List.not_mem_nil)
  | r₀ :: rs, r, hr => by
    simp only [List.mem_cons] at hr
    cases hrs : useStage stage rs with
    | none =>
      rcases hr with rfl | hr'
      · exact ⟨stage.getD r 0, by simp [useStage, hrs], Nat.le_refl _⟩
      · cases rs with
        | nil => cases hr'
        | cons x xs =>
          have ⟨u, hu, _⟩ := le_useStage_of_mem (stage := stage) (readers := x :: xs) List.mem_cons_self
          rw [hrs] at hu; cases hu
    | some m =>
      rcases hr with rfl | hr'
      · exact ⟨max (stage.getD r 0) m, by simp [useStage, hrs], Nat.le_max_left _ _⟩
      · obtain ⟨u, hu, hle⟩ := le_useStage_of_mem (stage := stage) hr'
        rw [hrs] at hu; injection hu with hu; subst hu
        exact ⟨max (stage.getD r₀ 0) m, by simp [useStage, hrs],
          Nat.le_trans hle (Nat.le_max_right _ _)⟩

/-- Unsigned (#1550, #102 Q2 (b)). For every writer `w ∈ writers` and reader `r ∈ readers` with
`stage w < stage r`, `tilelangComputeBufferVersions` allocates at least
`pairRequiredVersions order stage w r` versions. -/
theorem pairRequiredVersions_le_tilelangComputeBufferVersions
    (order stage writers readers : List Nat) {w r : Nat}
    (hw : w ∈ writers) (hr : r ∈ readers)
    (hstg : stage.getD w 0 < stage.getD r 0) :
    pairRequiredVersions order stage w r ≤
      tilelangComputeBufferVersions order stage writers readers := by
  obtain ⟨d, hd, hdw⟩ := defStage_le_of_mem (stage := stage) hw
  obtain ⟨u, hu, hru⟩ := le_useStage_of_mem (stage := stage) hr
  unfold tilelangComputeBufferVersions pairRequiredVersions
  rw [hd, hu]
  have hdu : d < u := by omega
  have hnot : ¬ (u < d) := by omega
  have hge2 : u - d + 1 ≥ 2 := by omega
  simp only [hstg, hnot, hge2, ↓reduceIte]
  by_cases hord : order.getD w 0 < order.getD r 0
  · have hpair : hasOrderedCrossStagePair order stage writers readers = true := by
      unfold hasOrderedCrossStagePair
      rw [List.any_eq_true]
      refine ⟨w, hw, ?_⟩
      rw [List.any_eq_true]
      exact ⟨r, hr, by simp only [Bool.and_eq_true, decide_eq_true_eq]; exact ⟨hord, hstg⟩⟩
    simp only [hord, hpair, ↓reduceIte]
    omega
  · simp only [hord, ↓reduceIte]
    split <;> omega

/-- Unsigned (#1550, #102 Q2 (b)). Sufficiency of `tilelangComputeBufferVersions` for all
conflicts on buffer `b` among the `k` body statements: when every writer `j < k` of `b`
belongs to `writers` and shares the defining stage `d`, and every reader `j < k` of `b`
belongs to `readers` at a stage `≥ d`, then `tilelangComputeBufferVersions` satisfies
`pairRequiredVersions` for every conflicting pair `(j₁, j₂)` with `j₁ < k`, `j₂ < k`, and
`stage j₁ < stage j₂` (eliminating cross-iteration WAR and WAW hazards as well as covering all
cross-iteration RAW pairs). -/
theorem tilelangComputeBufferVersions_sufficient {BufId β σ : Type}
    {body : Nat × Nat → SVState BufId β σ → SVState BufId β σ}
    (fp : BodyFootprint body) (b : BufId) (k : Nat) (order stage writers readers : List Nat)
    (d : Nat)
    (hw_mem : ∀ j < k, fp.writesBuf j b → j ∈ writers ∧ stage.getD j 0 = d)
    (hr_mem : ∀ j < k, fp.readsBuf j b → j ∈ readers ∧ d ≤ stage.getD j 0) :
    ∀ j₁ j₂, j₁ < k → j₂ < k → stage.getD j₁ 0 < stage.getD j₂ 0 → fp.bufConflict b j₁ j₂ →
      pairRequiredVersions order stage j₁ j₂ ≤
        tilelangComputeBufferVersions order stage writers readers := by
  intro j₁ j₂ hj₁ hj₂ hstg hc
  rcases hc with ⟨hw₁, hr₂⟩ | ⟨hw₂, hr₁⟩ | ⟨hw₁, hw₂⟩
  · exact pairRequiredVersions_le_tilelangComputeBufferVersions order stage writers readers
      (hw_mem j₁ hj₁ hw₁).1 (hr_mem j₂ hj₂ hr₂).1 hstg
  · have h1 := (hr_mem j₁ hj₁ hr₁).2
    have h2 := (hw_mem j₂ hj₂ hw₂).2
    omega
  · have h1 := (hw_mem j₁ hj₁ hw₁).2
    have h2 := (hw_mem j₂ hj₂ hw₂).2
    omega

/-! ### Canonical `writeRead` body in single-version and multi-version form -/

/-- Unsigned (#1550, #102 Q2 (b)). Single-version form of `Erase.writeRead`: statement `0` of
iteration `i` writes `i + 1` to the single pipelined buffer `()`, and statement `1` appends
that buffer's value to the external output log. -/
def writeReadSV : Nat × Nat → SVState Unit Nat (List Nat) → SVState Unit Nat (List Nat)
  | (i, 0), sv => { buf := fun _ => i + 1, ext := sv.ext }
  | (_, _), sv => { buf := sv.buf, ext := sv.ext ++ [sv.buf ()] }

/-- `writeReadSV` matches `Erase.writeRead` step-for-step. -/
theorem writeReadSV_eq_erase_writeRead (step : Nat × Nat) (sv : SVState Unit Nat (List Nat)) :
    let res := writeReadSV step sv
    (res.buf (), res.ext) = Erase.writeRead step (sv.buf (), sv.ext) := by
  rcases step with ⟨i, j⟩
  cases j <;> rfl

/-- Over any step list, `writeReadSV` agrees with `Erase.writeRead`. -/
theorem runSteps_writeReadSV_eq_erase :
    ∀ (l : List (Nat × Nat)) (sv : SVState Unit Nat (List Nat)),
      let res := runSteps writeReadSV l sv
      (res.buf (), res.ext) = runSteps Erase.writeRead l (sv.buf (), sv.ext)
  | [], _ => rfl
  | step :: l, sv => by
    simp only [runSteps_cons]
    have hstep := writeReadSV_eq_erase_writeRead step sv
    rw [← hstep]
    exact runSteps_writeReadSV_eq_erase l (writeReadSV step sv)

/-- `writeReadSV` overwrites the buffer in statement `0` before reading it in statement `1`,
so each iteration's log update is independent of the incoming buffer value. -/
theorem writeReadSV_iterBufferIndependent : IterBufferIndependent writeReadSV 2 := by
  intro i sv₁ sv₂ hext
  change (writeReadSV (i, 1) (writeReadSV (i, 0) sv₁)).ext =
    (writeReadSV (i, 1) (writeReadSV (i, 0) sv₂)).ext
  simp [writeReadSV, hext]

/-- Exact footprint of `writeReadSV`. -/
def writeReadSV_footprint : BodyFootprint writeReadSV where
  readsBuf j _ := j ≠ 0
  writesBuf j _ := j = 0
  readsExt j := j ≠ 0
  writesExt j := j ≠ 0
  buf_frame i j sv b hnw := by
    cases j with
    | zero => exact absurd rfl hnw
    | succ _ => rfl
  ext_frame i j sv hnw := by
    cases j with
    | zero => rfl
    | succ _ => exact absurd (Nat.succ_ne_zero _) hnw
  buf_reads_determine i j sv₁ sv₂ b hw _ _ := by
    cases j with
    | zero => rfl
    | succ _ => exact absurd hw (Nat.succ_ne_zero _)
  ext_reads_determine i j sv₁ sv₂ hw hbuf hext := by
    cases j with
    | zero => exact absurd rfl hw
    | succ m =>
      simp only [writeReadSV]
      rw [hext (Nat.succ_ne_zero m), hbuf () (Nat.succ_ne_zero m)]

/-- Unsigned (#1550, #102 Q2 (b)). Headline positive theorem (Acceptance 1): with at least `2`
versions (`tilelangComputeBufferVersions [0, 1] [0, 1] [0] [1] = 2`), the standard copy/compute
schedule `order = [0, 1]`, `stage = [0, 1]` satisfies `MultiVersionObligation` for every trip
count `n`, and its multi-version pipelined result agrees with both the multi-version serial loop
and the original single-version serial loop `Erase.writeRead`. -/
theorem writeRead_stage01_multiversion_eq_serial (n V : Nat) (hV : 2 ≤ V)
    (s : MVState Unit Nat (List Nat)) (sv : SVState Unit Nat (List Nat)) (hext : s.ext = sv.ext) :
    MultiVersionObligation (fun _ => V) writeReadSV n 2 [0, 1] [0, 1] ∧
    runSteps (mvStep (fun _ => V) writeReadSV) (pipelineSteps n 2 [0, 1] [0, 1]) s =
      runSteps (mvStep (fun _ => V) writeReadSV) (serialSteps n 2) s ∧
    (runSteps (mvStep (fun _ => V) writeReadSV) (pipelineSteps n 2 [0, 1] [0, 1]) s).ext =
      (runSteps Erase.writeRead (serialSteps n 2) (sv.buf (), sv.ext)).2 := by
  have hvalid : ScheduleValidFor writeReadSV_footprint (fun _ => V) 2 [0, 1] [0, 1] := by
    refine ⟨?_, ?_, ?_⟩
    · intro j₁ j₂ hj₁ hj₂ hlt _
      have : j₁ = 1 ∧ j₂ = 0 := by omega
      rcases this with ⟨rfl, rfl⟩
      exact Or.inl (by decide)
    · intro j₁ j₂ hj₁ hj₂ hstg he
      have : j₁ = 0 ∧ j₂ = 1 := by
        have hcases : (j₁ = 0 ∨ j₁ = 1) ∧ (j₂ = 0 ∨ j₂ = 1) := by omega
        rcases hcases with ⟨rfl | rfl, rfl | rfl⟩ <;> simp at hstg <;> trivial
      rcases this with ⟨rfl, rfl⟩
      rcases he with ⟨h, _⟩ | ⟨_, h⟩ | ⟨h, _⟩ <;> exact h rfl
    · intro j₁ j₂ _ hj₁ hj₂ hstg _
      have : j₁ = 0 ∧ j₂ = 1 := by
        have hcases : (j₁ = 0 ∨ j₁ = 1) ∧ (j₂ = 0 ∨ j₂ = 1) := by omega
        rcases hcases with ⟨rfl | rfl, rfl | rfl⟩ <;> simp at hstg <;> trivial
      rcases this with ⟨rfl, rfl⟩
      simpa [pairRequiredVersions] using hV
  have hob := multiVersionObligation_of_scheduleValid hvalid n
  have hmv := mvPipeline_eq_mvSerial (fun _ => V) writeReadSV n 2 [0, 1] [0, 1] hob s
  have hsv := mvPipeline_ext_eq_svSerial (fun _ => V) writeReadSV n 2 [0, 1] [0, 1]
    writeReadSV_iterBufferIndependent hob s sv hext
  have herase := congrArg Prod.snd (runSteps_writeReadSV_eq_erase (serialSteps n 2) sv)
  exact ⟨hob, hmv, hsv.trans herase⟩

/-- Unsigned (#1550, #102 Q2 (b)). Headline negative theorem (Acceptance 2): the `#1403`
`writeRead` negative (`order = [0, 1]`, `stage = [1, 0]`) still fails `MultiVersionObligation`
for EVERY version count `V : Nat` because `(0, 1)` and `(0, 0)` belong to the same iteration
`0` and therefore access the same version slot `0`. Moreover, on initial buffer `0`, the
pipelined log is `[0, 1]` (for `V ≤ 1`) or `[0, 0]` (for `2 ≤ V`), never the serial log
`[1, 2]`. -/
theorem writeRead_stage10_fails_all_versions (V : Nat) :
    ¬ MultiVersionObligation (fun _ => V) writeReadSV 2 2 [0, 1] [1, 0] ∧
    (runSteps (mvStep (fun _ => V) writeReadSV) (pipelineSteps 2 2 [0, 1] [1, 0])
        (initMVState (fun _ => 0) [])).ext = (if V ≤ 1 then [0, 1] else [0, 0]) ∧
    (runSteps (mvStep (fun _ => V) writeReadSV) (pipelineSteps 2 2 [0, 1] [1, 0])
        (initMVState (fun _ => 0) [])).ext ≠
      (runSteps Erase.writeRead (serialSteps 2 2) (0, [])).2 := by
  have hslot0 : versionSlot (fun _ => V) () 0 = 0 := by
    unfold versionSlot; split <;> simp
  have hout : (runSteps (mvStep (fun _ => V) writeReadSV) (pipelineSteps 2 2 [0, 1] [1, 0])
        (initMVState (fun _ => 0) [])).ext = (if V ≤ 1 then [0, 1] else [0, 0]) := by
    rw [pipelineSteps_writeRead]
    by_cases hV : V ≤ 1
    · have hs1 : versionSlot (fun _ => V) () 1 = 0 := versionSlot_le_one _ hV 1
      simp [runSteps, mvStep, writeSlice, sliceAt, writeReadSV, initMVState, hslot0, hs1, hV]
    · have hlt : 1 < V := by omega
      have hs1 : versionSlot (fun _ => V) () 1 = 1 := by
        rw [versionSlot_eq_mod _ (by omega), Nat.mod_eq_of_lt hlt]
      simp [runSteps, mvStep, writeSlice, sliceAt, writeReadSV, initMVState, hslot0, hs1, hV]
  refine ⟨?_, hout, ?_⟩
  · intro hob
    have hcomm := hob (0, 1) (0, 0) (by rw [pipelineSteps_writeRead]; decide) (by decide)
      (initMVState (fun _ => 0) [])
    have hext := congrArg MVState.ext hcomm
    simp [mvStep, writeSlice, sliceAt, writeReadSV, initMVState, hslot0] at hext
  · rw [hout, congrArg Prod.snd writeRead_pipelined_ne_serial.2]
    split <;> decide

end VeriTile.TileLang.MultiVersionPipeline
