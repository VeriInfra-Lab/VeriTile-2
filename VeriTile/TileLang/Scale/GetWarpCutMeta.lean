import VeriTile.TileLang.Scale.GetWarpCut
import VeriTile.TileLang.Scale.PutCutMeta
import VeriTile.TileLang.Scale.PutBlockCutMeta
import VeriTile.Dist.Event.Access
import VeriTile.Meta.StatementAudit

/-! UNSIGNED (#2596). Partition lemmas, transfer-direction and W1 no-`SyncEdge` lemmas,
cursor / nested / unroll metatheorems, and agreement theorems with frozen `Cursor.program`,
`Nested.program`, and `Unroll.program` (when no `T.get_warp` occurs) for
`GetWarpCut`, `Cursor.resolveCutWithGetWarp`, `Cursor.resolveGetWarp`,
`Cursor.programWithGetWarp`, `Nested.programWithGetWarp`, `Nested.threadLaunchWithGetWarp`,
`Nested.threadLaunchAtWithGetWarp`, `Unroll.programWithGetWarp`,
`Unroll.threadLaunchWithGetWarp`, and `Unroll.threadLaunchLibWithGetWarp`, leaving
`Cursor.lean`, `CursorNested.lean`, `CursorLoop.lean`, `ResolverProgram.lean`, `PutCut.lean`,
`PutCutMeta.lean`, `GetBlockCut.lean`, `GetBlockCutMeta.lean`, and every frozen definition
untouched.

Every theorem is kernel-checked and audited with `#axiomsClean`. -/

namespace VeriTile.TileLang.Scale
open Lean VeriTile.Dist VeriTile.TileLang.Exec
open VeriTile.Triton (MemCell)

/-! ## Part 1: 32-Lane Partition, Step, and W1 No-SyncEdge Lemmas -/

namespace GetWarpCut

/-- Distinct lanes own disjoint sets of elements. -/
theorem elems_disjoint {c n l₁ l₂ i : Nat} (hne : l₁ ≠ l₂)
    (h₁ : i ∈ elems c n l₁) : i ∉ elems c n l₂ := by
  intro h₂
  rw [mem_elems] at h₁ h₂
  exact hne (h₁.2.symm.trans h₂.2)

/-- Every element `i < n` belongs to a unique lane `l < 32`. -/
theorem elems_complete {c n i : Nat} (hi : i < n) :
    ∃! l, l < 32 ∧ i ∈ elems c n l := by
  refine ⟨owner c i, ⟨owner_lt c i, mem_elems.mpr ⟨hi, rfl⟩⟩, ?_⟩
  rintro l ⟨-, hl⟩
  exact (mem_elems.mp hl).2.symm

/-- Every element in `elems c n lane` is below `n`. -/
theorem elems_lt {c n lane i : Nat} (hi : i ∈ elems c n lane) : i < n :=
  (mem_elems.mp hi).1

/-- Any lane at or above the whole-chunk count `n / c` owns no element of an `n`-element
whole-chunk copy (`n % c = 0`). -/
theorem elems_empty_of_ge_chunks {c n lane : Nat} (hmod : n % c = 0)
    (hle : n / c ≤ lane) : elems c n lane = [] := by
  rw [List.eq_nil_iff_forall_not_mem]
  intro i hi
  obtain ⟨hlt, heq⟩ := mem_elems.mp hi
  have hnc : n / c * c = n := by
    have := Nat.div_add_mod n c
    rw [hmod, Nat.add_zero, Nat.mul_comm] at this
    exact this
  have hdiv : i / c < n / c := Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm, hnc]; exact hlt)
  have hle_mod : owner c i ≤ i / c := Nat.mod_le (i / c) 32
  omega

/-- On a whole-chunk transfer (`n % c = 0`), `GetWarpCut.elems c n lane` agrees identically
with `PutBlockCut.elems 32 c n lane`. -/
theorem elems_eq_putBlockCut {c n lane : Nat} (hmod : n % c = 0) :
    elems c n lane = PutBlockCut.elems 32 c n lane := by
  have hnc : n / c * c = n := by
    have := Nat.div_add_mod n c
    rw [hmod, Nat.add_zero, Nat.mul_comm] at this
    exact this
  unfold elems PutBlockCut.elems
  apply List.filter_congr
  intro i hi
  have hlt : i < n := List.mem_range.mp hi
  simp [owner, PutBlockCut.owner, hnc, hlt]

/-- Lane 0 always owns element `0` whenever `0 < n`. -/
theorem elems_nonempty_zero {c n : Nat} (hn : 0 < n) : elems c n 0 ≠ [] := by
  intro h
  have hmem : (0 : Nat) ∈ elems c n 0 := mem_elems.mpr ⟨hn, by simp [owner]⟩
  rw [h] at hmem
  cases hmem

/-- Each lane's element list has no duplicates. -/
theorem elems_nodup (c n lane : Nat) : (elems c n lane).Nodup :=
  (List.nodup_range (n := n)).filter _

/-- Each lane's elements are strictly increasing. -/
theorem elems_pairwise_lt (c n lane : Nat) : (elems c n lane).Pairwise (· < ·) :=
  List.pairwise_lt_range.filter _

private theorem putVec_elem_strictMono {c lane m₁ m₂ : Nat} (hc : 0 < c) (h : m₁ < m₂) :
    PutVec.elem c lane m₁ < PutVec.elem c lane m₂ := by
  unfold PutVec.elem
  have h1 := Nat.div_add_mod m₁ c
  have h2 := Nat.div_add_mod m₂ c
  have hr1 : m₁ % c < c := Nat.mod_lt m₁ hc
  have hr2 : m₂ % c < c := Nat.mod_lt m₂ hc
  by_cases hq : m₁ / c = m₂ / c
  · rw [hq] at h1 ⊢
    omega
  · have hqle : m₁ / c + 1 ≤ m₂ / c := by
      have : ¬ (m₂ / c ≤ m₁ / c) := by
        intro hge
        have hmul : c * (m₂ / c) ≤ c * (m₁ / c) := Nat.mul_le_mul_left c hge
        have hne : m₂ / c < m₁ / c := Nat.lt_of_le_of_ne hge (Ne.symm hq)
        have hstep : c * (m₂ / c + 1) ≤ c * (m₁ / c) := Nat.mul_le_mul_left c hne
        rw [Nat.mul_add, Nat.mul_one] at hstep
        omega
      omega
    have hmul : (lane + 32 * (m₁ / c) + 1) * c ≤ (lane + 32 * (m₂ / c)) * c :=
      Nat.mul_le_mul_right c (by omega)
    rw [Nat.add_mul, Nat.one_mul] at hmul
    omega

/-- Closed form for `elems c n lane` when `0 < c` and `lane < 32`: the first
`(elems c n lane).length` values of `PutVec.elem c lane`. -/
private theorem elems_eq_map_length (c n lane : Nat) (hc : 0 < c) (hl : lane < 32) :
    elems c n lane = (List.range (elems c n lane).length).map (PutVec.elem c lane) := by
  induction n with
  | zero => simp [elems]
  | succ k ih =>
    have hstep : elems c (k + 1) lane =
        elems c k lane ++ if owner c k = lane then [k] else [] := by
      simp only [elems, List.range_succ, List.filter_append, List.filter_cons, List.filter_nil]
      by_cases hown : owner c k = lane
      · simp [hown]
      · simp [hown]
    by_cases hown : owner c k = lane
    · have hk_in : k ∈ elems c (k + 1) lane := mem_elems.mpr ⟨Nat.lt_succ_self k, hown⟩
      obtain ⟨⟨m, hkm⟩, -⟩ := (mem_elems_iff_lane_elem hc hl).mp hk_in
      set L := (elems c k lane).length
      have hmL : m = L := by
        by_cases hlt : m < L
        · have hmem : PutVec.elem c lane m ∈ elems c k lane := by
            rw [ih]
            exact List.mem_map.mpr ⟨m, List.mem_range.mpr hlt, rfl⟩
          have := elems_lt hmem
          omega
        · by_cases hgt : L < m
          · have hlt_k : PutVec.elem c lane L < k := by
              rw [hkm]; exact putVec_elem_strictMono (lane := lane) hc hgt
            have hmem : PutVec.elem c lane L ∈ elems c k lane :=
              (mem_elems_iff_lane_elem hc hl).mpr ⟨⟨L, rfl⟩, hlt_k⟩
            rw [ih] at hmem
            obtain ⟨j, hj, hjeq⟩ := List.mem_map.mp hmem
            have hjlt : j < L := List.mem_range.mp hj
            have := putVec_elem_strictMono (lane := lane) hc hjlt
            omega
          · omega
      rw [hstep, if_pos hown]
      have hlen : (elems c k lane ++ [k]).length = L + 1 := by simp [L]
      rw [hlen, List.range_succ, List.map_append, List.map_cons, List.map_nil]
      conv_lhs => rw [ih]
      rw [hkm, hmL]
    · rw [hstep, if_neg hown]
      simpa using ih

/-- **Index correspondence.** For `0 < c` and `lane < 32`, element `j` of `elems c n lane` is
`PutVec.elem c lane j` whenever `PutVec.elem c lane j < n`, and `none` otherwise. -/
theorem elems_getElem?_eq {c n lane j : Nat} (hc : 0 < c) (hl : lane < 32) :
    (elems c n lane)[j]? =
      if PutVec.elem c lane j < n then some (PutVec.elem c lane j) else none := by
  have hmap := elems_eq_map_length c n lane hc hl
  set L := (elems c n lane).length
  by_cases hlt : PutVec.elem c lane j < n
  · have hmem : PutVec.elem c lane j ∈ elems c n lane :=
      (mem_elems_iff_lane_elem hc hl).mpr ⟨⟨j, rfl⟩, hlt⟩
    rw [hmap] at hmem
    obtain ⟨m, hm, hmeq⟩ := List.mem_map.mp hmem
    have hmL : m < L := List.mem_range.mp hm
    have hjm : j = m := by
      by_cases h1 : j < m
      · have := putVec_elem_strictMono (lane := lane) hc h1; omega
      · by_cases h2 : m < j
        · have := putVec_elem_strictMono (lane := lane) hc h2; omega
        · omega
    subst hjm
    rw [if_pos hlt]
    conv_lhs => rw [hmap]
    rw [List.getElem?_map, List.getElem?_range hmL]
    rfl
  · have hge : L ≤ j := by
      by_cases hj : j < L
      · have hmem : PutVec.elem c lane j ∈ elems c n lane := by
          rw [hmap]
          exact List.mem_map.mpr ⟨j, List.mem_range.mpr hj, rfl⟩
        exact absurd (elems_lt hmem) hlt
      · omega
    rw [if_neg hlt, List.getElem?_eq_none hge]

/-- An empty element list is always refused by `GetWarpCut.step`. -/
theorem step_nil {α : Type} (a : Agent) (P : PutCut.Plan) (k : Nat)
    (value : Option Expr.Scalar) (again : Nat → Option Expr.Scalar → α) (done : α) :
    step a P [] k value again done = .error "get_warp lane has no element" := rfl

/-- Out-of-range lane/step is always refused by `GetWarpCut.step`. -/
theorem step_out_of_range {α : Type} {a : Agent} {P : PutCut.Plan} {es : List Nat} {k : Nat}
    {value : Option Expr.Scalar} {again : Nat → Option Expr.Scalar → α} {done : α}
    (hge : es.length ≤ k / 2) :
    step a P es k value again done = .error "get_warp lane has no element" := by
  unfold step
  rw [List.getElem?_eq_none hge]
  rfl

/-- Even event `2 * j`: plain load of (possibly remote) source element `es[j]`. -/
theorem step_load {α : Type} {a : Agent} {P : PutCut.Plan} {es : List Nat} {j i : Nat}
    {value : Option Expr.Scalar} {again : Nat → Option Expr.Scalar → α} {done : α}
    (hi : es[j]? = some i) :
    step a P es (2 * j) value again done =
      .ok (.emitGroup ⟨a, .access .load (PutCut.shift P.src i) .plain, .noValue⟩ []
        (PutCut.loadResult (again (2 * j + 1)))) := by
  have h2 : 2 * j / 2 = j := by omega
  simp [step, h2, hi, row_args]; rfl

/-- Odd event `2 * j + 1`: plain store of the loaded cell to local destination element `es[j]`. -/
theorem step_store {α : Type} {a : Agent} {P : PutCut.Plan} {es : List Nat} {j i : Nat}
    {v : Expr.Scalar} {x : MemCell} {again : Nat → Option Expr.Scalar → α} {done : α}
    (hi : es[j]? = some i) (hx : PutCut.ofScalar v = some x) :
    step a P es (2 * j + 1) (some v) again done =
      .ok (.emitGroup ⟨a, .access .store (PutCut.shift P.dst i) .plain, .store x⟩ []
        fun _ => .ok (if j + 1 < es.length then again (2 * j + 2) none else done)) := by
  have h2 : (2 * j + 1) / 2 = j := by omega
  have h3 : (2 * j + 1) % 2 = 1 := by omega
  simp [step, h2, hi, row_args, hx, h3]; rfl

/-- One event of `GetWarpCut.step`. -/
theorem step_spec {α : Type} {a : Agent} {P : PutCut.Plan} {es : List Nat} {k : Nat}
    {value : Option Expr.Scalar} {again : Nat → Option Expr.Scalar → α} {done : α}
    {n : Next (Except String α)} (h : step a P es k value again done = .ok n) :
    ∃ i, es[k / 2]? = some i ∧
      ((k % 2 = 0 ∧ n = .emitGroup ⟨a, .access .load (PutCut.shift P.src i) .plain,
          .noValue⟩ [] (PutCut.loadResult (again (k + 1)))) ∨
       (k % 2 = 1 ∧ ∃ v x, value = some v ∧ PutCut.ofScalar v = some x ∧
          n = .emitGroup ⟨a, .access .store (PutCut.shift P.dst i) .plain,
            .store x⟩ []
            fun _ => .ok (if k / 2 + 1 < es.length then again (k + 1) none else done))) := by
  unfold step at h
  cases hi : es[k / 2]? with
  | none => simp [hi] at h
  | some i =>
    refine ⟨i, rfl, ?_⟩
    by_cases hk : k % 2 = 0
    · simp [hi, hk, row_args] at h
      exact .inl ⟨hk, by cases h; rfl⟩
    · refine .inr ⟨by omega, ?_⟩
      cases hv : value with
      | none => simp [hi, hk, hv, row_args] at h
      | some v =>
        cases hx : PutCut.ofScalar v with
        | none => simp [hi, hk, hv, hx, row_args] at h
        | some x =>
          simp [hi, hk, hv, hx, row_args] at h
          exact ⟨v, x, rfl, hx, by cases h; rfl⟩

private theorem plain_load_no_syncEdge_gw (reach : ShmemReach) (p q : Addr) (a : Agent)
    (x : Agent × Event) :
    ¬ SyncEdge reach p (a, .access .load q .plain) x ∧
    ¬ SyncEdge reach p x (a, .access .load q .plain) := by
  constructor
  · intro ⟨_, _, _, hr, _, _⟩
    simp [Event.releaseOf?, AccessKind.writes] at hr
  · exact not_syncEdge_of_plain (c := .word q) (.inr (by simp [Event.acquireOf?, AccessKind.reads]))

private theorem plain_store_no_syncEdge_gw (reach : ShmemReach) (p q : Addr) (a : Agent)
    (x : Agent × Event) :
    ¬ SyncEdge reach p (a, .access .store q .plain) x ∧
    ¬ SyncEdge reach p x (a, .access .store q .plain) := by
  constructor
  · exact not_syncEdge_of_plain (c := .word q) (.inl (by simp [Event.releaseOf?, AccessKind.writes]))
  · intro ⟨_, _, _, _, ha, _⟩
    simp [Event.acquireOf?, AccessKind.reads] at ha

/-- **W1 No-SyncEdge.** Every event emitted by `GetWarpCut.step` is a plain load or plain store
and can never be the source or target of any `SyncEdge`. -/
theorem step_no_syncEdge {α : Type} {a a' : Agent} {P : PutCut.Plan} {es : List Nat} {k : Nat}
    {value : Option Expr.Scalar} {again : Nat → Option Expr.Scalar → α} {done : α}
    {e : Event} {d : AccessValue} {ms : List Emission}
    {cont : List (Option MemCell) → Except String α}
    (h : step a P es k value again done = .ok (.emitGroup ⟨a', e, d⟩ ms cont)) :
    ms = [] ∧ a' = a ∧
      ∀ reach p x, ¬ SyncEdge reach p (a', e) x ∧
        ¬ SyncEdge reach p x (a', e) := by
  obtain ⟨_, -, ⟨-, heq⟩ | ⟨-, _, _, -, -, heq⟩⟩ := step_spec h
  · cases heq
    exact ⟨rfl, rfl, fun reach p x => plain_load_no_syncEdge_gw reach p _ a x⟩
  · cases heq
    exact ⟨rfl, rfl, fun reach p x => plain_store_no_syncEdge_gw reach p _ a x⟩

end GetWarpCut

/-! ## Part 2: `Cursor` Metatheorems for `T.get_warp` -/

namespace Cursor

/-- **Admission.** `resolveCutWithGetWarp` dispatches `T.get_warp` directly to `resolveGetWarp`. -/
theorem resolveCutWithGetWarp_getWarp (q : Cursor) (a : Agent)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (args : List Argument) :
    q.resolveCutWithGetWarp (.invoke `T.get_warp args) a layout =
      q.resolveGetWarp (.invoke `T.get_warp args) a args :=
  rfl

/-- `getWarpSize` depends only on `q.names`, `q.fixed`, and `q.floats`. -/
theorem getWarpSize_congr {q q' : Cursor} (ov : Option Value)
    (hn : q.names = q'.names) (hf : q.fixed = q'.fixed) (hl : q.floats = q'.floats) :
    q.getWarpSize ov = q'.getWarpSize ov := by
  obtain ⟨_, _, _, _, _, _, _⟩ := q
  obtain ⟨_, _, _, _, _, _, _⟩ := q'
  simp only at hn hf hl
  subst hn hf hl
  rfl

/-- `getWarpPlan` depends only on `q.names`, `q.fixed`, and `q.floats`. -/
theorem getWarpPlan_congr {q q' : Cursor} (a : Agent) (args : List Argument)
    (hn : q.names = q'.names) (hf : q.fixed = q'.fixed) (hl : q.floats = q'.floats) :
    q.getWarpPlan a args = q'.getWarpPlan a args := by
  obtain ⟨_, _, _, _, _, _, _⟩ := q
  obtain ⟨_, _, _, _, _, _, _⟩ := q'
  simp only at hn hf hl
  subst hn hf hl
  rfl

/-- Aggressive vectorization (`enable_aggressive_vectorize=True`) is refused conservatively. -/
theorem getWarpPlan_vectorized {q : Cursor} {a : Agent} {args : List Argument}
    (hb : TileSignature.binds ⟨[`src, `dst, `size, `src_pe, `unroll_factor,
      `enable_aggressive_vectorize], 3, 6⟩ args = Bool.true)
    (hv : GetWarpCut.arg? args `enable_aggressive_vectorize 5 = some (.boolean Bool.true)) :
    q.getWarpPlan a args = .error "aggressive vectorization for get_warp is not modelled" := by
  simp [getWarpPlan, hb, hv, bind, Except.bind, pure, Except.pure]

/-- Decompose an admitted `Cursor.getWarpPlan` into its validated fields. -/
private theorem getWarpPlan_ok_parts {q : Cursor} {a : Agent} {args : List Argument}
    {P : PutCut.Plan} {c : Nat} (h : q.getWarpPlan a args = .ok (P, c)) :
    TileSignature.binds ⟨[`src, `dst, `size, `src_pe, `unroll_factor,
      `enable_aggressive_vectorize], 3, 6⟩ args = Bool.true ∧
    (∃ src s, GetWarpCut.arg? args `src 0 = some src ∧
      PutCut.range (q.frame (.single default)) src P.size = .ok s ∧
      PutVec.chunk s.dtype s.int64 = some c ∧
      P.size % c = 0 ∧ P.src.offset % c = 0 ∧ P.dst.offset % c = 0 ∧
      ∃ pe, q.peArg (GetWarpCut.arg? args `src_pe 3) = .ok pe ∧
        MemCut.peer a q.names s.base pe = .ok P.src) ∧
    (∃ dst d, GetWarpCut.arg? args `dst 1 = some dst ∧
      PutCut.range (q.frame (.single default)) dst P.size = .ok d ∧
      MemCut.peer a q.names d.base none = .ok P.dst) ∧
    q.getWarpSize (GetWarpCut.arg? args `size 2) = .ok P.size ∧
    0 < P.size ∧ PutCut.disjoint P.src P.dst P.size = Bool.true := by
  unfold Cursor.getWarpPlan at h
  simp only [bind, Except.bind, pure, Except.pure] at h
  repeat' (split at h)
  all_goals first | (cases h; done) | skip
  all_goals
    cases h
    have hal : (decide (_ % _ = 0) && decide (_ % _ = 0)) = Bool.true := ‹_›
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hal
    exact ⟨‹_›, ⟨_, _, ‹_›, ‹_›, ‹_›, ‹_›, hal.1, hal.2, _, ‹_›, ‹_›⟩,
      ⟨_, _, ‹_›, ‹_›, ‹_›⟩, ‹_›, ‹_›, ‹_›⟩

/-- **Plan.** An admitted `T.get_warp` call has positive 16-byte chunk length `c`, positive
whole-chunk size (`P.size % c = 0`), chunk-aligned start offsets, and disjoint source and
destination ranges (DL-157). -/
theorem getWarpPlan_spec {q : Cursor} {a : Agent} {args : List Argument}
    {P : PutCut.Plan} {c : Nat} (h : q.getWarpPlan a args = .ok (P, c)) :
    0 < c ∧ 0 < P.size ∧ P.size % c = 0 ∧ P.src.offset % c = 0 ∧ P.dst.offset % c = 0 ∧
      PutCut.disjoint P.src P.dst P.size = Bool.true := by
  obtain ⟨-, ⟨_, _, -, -, hch, hszc, hs0, hd0, -⟩, -, -, hnpos, hdisj⟩ := getWarpPlan_ok_parts h
  exact ⟨PutVec.chunk_pos hch, hnpos, hszc, hs0, hd0, hdisj⟩

/-- Source and destination element cells of an admitted `getWarpPlan` are pairwise distinct. -/
theorem getWarpPlan_disjoint {q : Cursor} {a : Agent} {args : List Argument}
    {P : PutCut.Plan} {c : Nat} (h : q.getWarpPlan a args = .ok (P, c))
    {i j : Nat} (hi : i < P.size) (hj : j < P.size) :
    PutCut.shift P.src i ≠ PutCut.shift P.dst j :=
  PutCut.disjoint_ne (getWarpPlan_spec h).2.2.2.2.2 hi hj

private theorem peer_none_local_gw {a : Agent} {names : List (Name × Expr.Scalar)} {p p' : Addr}
    (h : MemCut.peer a names p none = .ok p') :
    p' = p ∧ (match p'.space with | .global r => r = a.rankOf | s => s.cta? = a.cta?) := by
  cases hs : p.space <;> simp [MemCut.peer, hs] at h <;>
    split at h <;> first | (cases h; exact ⟨rfl, by simpa [hs] using ‹_›⟩) | cases h

private theorem peer_neg1_local_gw {a : Agent} {names : List (Name × Expr.Scalar)} {p p' : Addr}
    (h : MemCut.peer a names p (some (-1)) = .ok p') :
    p' = p ∧ (match p'.space with | .global r => r = a.rankOf | s => s.cta? = a.cta?) := by
  cases hs : p.space <;> simp [MemCut.peer, hs] at h <;>
    split at h <;> first | (cases h; exact ⟨rfl, by simpa [hs] using ‹_›⟩) | cases h

private theorem peer_nonneg_space_gw {a : Agent} {names : List (Name × Expr.Scalar)} {p p' : Addr}
    {k : Int} (hk : 0 ≤ k) (h : MemCut.peer a names p (some k) = .ok p') :
    p'.space = .global k.toNat := by
  have hnotlt : ¬ (k < 0) := by omega
  unfold MemCut.peer at h
  cases k with
  | ofNat n =>
    simp only [bind, Except.bind, pure, Except.pure, hnotlt, ↓reduceIte] at h
    split at h; · cases h
    split at h; swap; · cases h
    split at h; swap; · cases h
    cases h; rfl
  | negSucc n => omega

/-- **Transfer direction.** In an admitted `T.get_warp` plan:
1. The destination `P.dst` is always local to the calling agent `a` (own rank global or own CTA).
2. When `src_pe` evaluates to a non-negative rank `k`, the source `P.src` lives on `.global k.toNat`.
3. When `src_pe` is omitted or `-1`, the source `P.src` is also local to `a`. -/
theorem getWarpPlan_direction {q : Cursor} {a : Agent} {args : List Argument}
    {P : PutCut.Plan} {c : Nat} (h : q.getWarpPlan a args = .ok (P, c)) :
    (match P.dst.space with | .global r => r = a.rankOf | s => s.cta? = a.cta?) ∧
    (∀ k : Int, 0 ≤ k → q.peArg (GetWarpCut.arg? args `src_pe 3) = .ok (some k) →
      P.src.space = .global k.toNat) ∧
    ((q.peArg (GetWarpCut.arg? args `src_pe 3) = .ok none ∨
        q.peArg (GetWarpCut.arg? args `src_pe 3) = .ok (some (-1))) →
      (match P.src.space with | .global r => r = a.rankOf | s => s.cta? = a.cta?)) := by
  obtain ⟨-, ⟨_, _, -, -, -, -, -, -, pe, hpe, hs0⟩, ⟨_, _, -, -, hd0⟩, -⟩ :=
    getWarpPlan_ok_parts h
  refine ⟨(peer_none_local_gw hd0).2, ?_, ?_⟩
  · intro k hk hpek
    rw [hpek] at hpe
    cases hpe
    exact peer_nonneg_space_gw hk hs0
  · intro hloc
    rcases hloc with hnone | hneg1
    · rw [hnone] at hpe; cases hpe; exact (peer_none_local_gw hs0).2
    · rw [hneg1] at hpe; cases hpe; exact (peer_neg1_local_gw hs0).2

/-- **ValidWork, `get_warp`.** A successful cut is issued by a thread `t < B` in a block of
whole warps (`B % 32 = 0`) and is one `GetWarpCut.step` on `GetWarpCut.elems c P.size (t % 32)`. -/
theorem resolveGetWarp_spec {q : Cursor} {s : Statement} {a : Agent} {args : List Argument}
    {n : Next (Except String Cursor)} (h : q.resolveGetWarp s a args = .ok n) :
    ∃ cta g t B P c k, a = .thread cta g t ∧ SyncCut.threadsOf q.names = .ok B ∧
      B % 32 = 0 ∧ t < B ∧
      q.putDone.getWarpPlan a args = .ok (P, c) ∧ PutCut.stepOf q.names = .ok k ∧
      GetWarpCut.step a P (GetWarpCut.elems c P.size (t % 32)) k (q.names.lookup PutCut.valueName)
        (q.putNext s) q.putDone = .ok n := by
  unfold resolveGetWarp at h
  cases a with
  | thread cta g t =>
    dsimp only [Bind.bind, Except.bind] at h
    obtain ⟨B, hB, h⟩ := Expr.bind_ok h
    by_cases hW : B % 32 = 0
    · simp only [hW, ↓reduceIte, pure, Except.pure] at h
      by_cases ht : t < B
      · simp only [ht, ↓reduceIte] at h
        obtain ⟨⟨P, c⟩, hP, h⟩ := Expr.bind_ok h
        obtain ⟨k, hk, h⟩ := Expr.bind_ok h
        exact ⟨cta, g, t, B, P, c, k, rfl, hB, hW, ht, hP, hk, h⟩
      · simp [ht] at h
    · simp [hW] at h
  | _ => cases h

/-- `resolveGetWarp` refuses any non-thread agent. -/
theorem resolveGetWarp_nonThread {q : Cursor} {s : Statement} {a : Agent} {args : List Argument}
    (ha : ∀ c g t, a ≠ .thread c g t) :
    q.resolveGetWarp s a args = .error "get_warp needs a thread agent" := by
  cases a with
  | thread c g t => exact absurd rfl (ha c g t)
  | _ => rfl

/-- **W1 No-SyncEdge, `resolveGetWarp`.** Every event emitted by `resolveGetWarp` is plain
and never forms a `SyncEdge` (neither as source nor as target). -/
theorem resolveGetWarp_no_syncEdge {q : Cursor} {s : Statement} {a a' : Agent} {args : List Argument}
    {e : Event} {d : AccessValue} {ms : List Emission}
    {cont : List (Option MemCell) → Except String Cursor}
    (h : q.resolveGetWarp s a args = .ok (.emitGroup ⟨a', e, d⟩ ms cont)) :
    ms = [] ∧ a' = a ∧
      ∀ reach p x, ¬ SyncEdge reach p (a', e) x ∧
        ¬ SyncEdge reach p x (a', e) := by
  obtain ⟨_, _, _, _, _, _, _, -, -, -, -, -, -, hs⟩ := resolveGetWarp_spec h
  exact GetWarpCut.step_no_syncEdge hs

private theorem afterWithGetWarp_empty {ctx : Worker} {p : Cursor}
    (hc : p.codeWithGetWarp = []) (hp : p.pending = none) (σ : DistState) :
    p.afterWithGetWarp ctx σ = .ok (p.frame σ) := by
  have hl : p.localPrefixWithGetWarp = .ok [] := by
    simp [localPrefixWithGetWarp, hc, Macro.anyNestedList]
  simp [afterWithGetWarp, effectWithGetWarp, hl, hp, LocalWord.writeback, Fx.seq, Fx.ok,
    stmtsFx, bind, Except.bind]

private theorem lookup_clear_ne_gw {names : List (Name × Expr.Scalar)} {k : Name}
    (hk : PutCut.reserved k = Bool.false) :
    (PutCut.clear names).lookup k = names.lookup k := by
  induction names with
  | nil => rfl
  | cons x xs ih =>
    obtain ⟨n, v⟩ := x
    by_cases hkn : k == n
    · have heq : k = n := beq_iff_eq.mp hkn
      subst heq
      simp [PutCut.clear, hk, List.lookup]
    · simp only [PutCut.clear, List.filter_cons]
      split <;> simp only [List.lookup, hkn] <;> exact ih

private theorem threadsOf_bind_gw (k : Nat) (v : Option Expr.Scalar)
    (names : List (Name × Expr.Scalar)) :
    SyncCut.threadsOf (PutCut.bind k v (PutCut.clear names)) = SyncCut.threadsOf names := by
  have h1 : (SyncCut.threadsName == PutCut.stepName) = Bool.false := by decide
  have h2 : (SyncCut.threadsName == PutCut.valueName) = Bool.false := by decide
  have hres : PutCut.reserved SyncCut.threadsName = Bool.false := by decide
  unfold SyncCut.threadsOf
  cases v with
  | none => simp [PutCut.bind, List.lookup, h1, lookup_clear_ne_gw hres]
  | some w => simp [PutCut.bind, List.lookup, h1, h2, lookup_clear_ne_gw hres]

/-- **WorkRuns, `get_warp`.** At a `T.get_warp` cut of thread `t < B` (whole-warp block
`B % 32 = 0`) at event `2 * j` with element `i = (GetWarpCut.elems c P.size (t % 32))[j]`,
`cutAfterWithGetWarp` issues the plain load of (possibly remote) source element `i`; for every
returned cell of a supported dtype, the continuation has an empty segment (`codeWithGetWarp = []`)
and its cut is the plain store of exactly that cell to local destination element `i`; after it
the cursor is at the same call with event `2 * j + 2` if `j + 1` is below the lane's element
count, and otherwise at the statements after the call with the reserved bindings dropped. -/
theorem getWarp_pair {ctx : Worker} {p : Cursor}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {f : Expr.Frame} {ss : List Statement}
    {args : List Argument} {cta : Cta} {g t B j c i : Nat} {P : PutCut.Plan}
    (hag : ctx.agent = .thread cta g t) (hterm : p.terminal = none)
    (hrest : p.restWithGetWarp = .invoke `T.get_warp args :: ss)
    (hB : SyncCut.threadsOf f.names = .ok B) (hW : B % 32 = 0) (ht : t < B)
    (hP : (start f ss p.signals).putDone.getWarpPlan ctx.agent args = .ok (P, c))
    (hk : PutCut.stepOf f.names = .ok (2 * j))
    (hi : (GetWarpCut.elems c P.size (t % 32))[j]? = some i) :
    ∃ k1, p.cutAfterWithGetWarp ctx layout f =
        .ok (.emitGroup ⟨ctx.agent, .access .load (PutCut.shift P.src i) .plain,
          .noValue⟩ [] k1) ∧
      ∀ cell v, PutCut.toScalar cell = some v → ∃ p1, k1 [some cell] = .ok p1 ∧
        p1.codeWithGetWarp = [] ∧ (∀ σ, p1.afterWithGetWarp ctx σ = .ok (p1.frame σ)) ∧
        ∀ σ, ∃ k2, p1.cutAfterWithGetWarp ctx layout (p1.frame σ) =
            .ok (.emitGroup ⟨ctx.agent, .access .store (PutCut.shift P.dst i) .plain,
              .store cell⟩ [] k2) ∧
          ∀ ws, ∃ p2, k2 ws = .ok p2 ∧ p2.signals = p.signals ∧ p2.fixed = f.fixed ∧
            p2.floats = f.floats ∧ p2.pending = none ∧ p2.terminal = none ∧
            PutCut.clear p2.names = PutCut.clear f.names ∧
            (if j + 1 < (GetWarpCut.elems c P.size (t % 32)).length then
              p2.todo = .invoke `T.get_warp args :: ss ∧ PutCut.stepOf p2.names = .ok (2 * j + 2)
            else p2.todo = ss ∧ p2.names = PutCut.clear f.names) := by
  let s : Statement := .invoke `T.get_warp args
  let q := start f ss p.signals
  have h1 : p.cutAfterWithGetWarp ctx layout f = q.resolveGetWarp s ctx.agent args := by
    simp [cutAfterWithGetWarp, hterm, hrest, resolveCutWithGetWarp_getWarp, q, s]
  have hk' : PutCut.stepOf q.names = .ok (2 * j) := hk
  have hB' : SyncCut.threadsOf q.names = .ok B := hB
  have hP' : q.putDone.getWarpPlan ctx.agent args = .ok (P, c) := hP
  have hload : q.resolveGetWarp s ctx.agent args =
      .ok (.emitGroup ⟨ctx.agent, .access .load (PutCut.shift P.src i) .plain,
        .noValue⟩ [] (PutCut.loadResult (q.putNext s (2 * j + 1)))) := by
    rw [hag] at hP' ⊢
    simp only [resolveGetWarp, hB', hW, ht, ↓reduceIte, hP', hk', bind, Except.bind, pure,
      Except.pure, GetWarpCut.step_load hi]
  refine ⟨_, h1.trans hload, fun cell v hcv => ⟨q.putNext s (2 * j + 1) (some v), ?_, ?_, ?_, ?_⟩⟩
  · simp [PutCut.loadResult, hcv]
  · simp [codeWithGetWarp, putNext, q, s, siteWithGetWarp_getWarp]
  · exact afterWithGetWarp_empty (by simp [codeWithGetWarp, putNext, q, s, siteWithGetWarp_getWarp]) rfl
  · intro σ
    let p1 := q.putNext s (2 * j + 1) (some v)
    let q1 := start (p1.frame σ) ss p1.signals
    have h2 : p1.cutAfterWithGetWarp ctx layout (p1.frame σ) =
        q1.resolveGetWarp s ctx.agent args := by
      have hr1 : p1.restWithGetWarp = s :: ss := by
        simp [p1, restWithGetWarp, putNext, q, s, start, siteWithGetWarp_getWarp]
      simp only [cutAfterWithGetWarp, hr1]
      exact resolveCutWithGetWarp_getWarp _ _ _ _
    have hB1 : SyncCut.threadsOf q1.names = .ok B := by
      change SyncCut.threadsOf (PutCut.bind (2 * j + 1) (some v) (PutCut.clear f.names)) = .ok B
      rw [threadsOf_bind_gw]
      exact hB
    have hP1 : q1.putDone.getWarpPlan ctx.agent args = .ok (P, c) := by
      rw [← hP]
      apply getWarpPlan_congr
      · simp [q1, p1, q, putDone, putNext, start, frame, PutCut.clear_bind, PutCut.clear_clear]
      · rfl
      · rfl
    have hk1 : PutCut.stepOf q1.names = .ok (2 * j + 1) :=
      PutCut.stepOf_bind (2 * j + 1) (some v) (PutCut.clear q.names)
    have hv1 : q1.names.lookup PutCut.valueName = some v :=
      PutCut.lookup_value_bind (2 * j + 1) v (PutCut.clear q.names)
    have hc := PutCut.ofScalar_toScalar hcv
    have hst : q1.resolveGetWarp s ctx.agent args =
        .ok (.emitGroup ⟨ctx.agent, .access .store (PutCut.shift P.dst i) .plain,
          .store cell⟩ [] fun _ => .ok (if j + 1 < (GetWarpCut.elems c P.size (t % 32)).length then
            q1.putNext s (2 * j + 2) none else q1.putDone)) := by
      rw [hag] at hP1 ⊢
      simp only [resolveGetWarp, hB1, hW, ht, ↓reduceIte, hP1, hk1, hv1, bind, Except.bind, pure,
        Except.pure, GetWarpCut.step_store hi hc]
    refine ⟨_, h2.trans hst, fun _ => ⟨_, rfl, ?_⟩⟩
    have hn1 : PutCut.clear q1.names = PutCut.clear f.names := by
      simp [q1, p1, q, putNext, start, frame, PutCut.clear_bind, PutCut.clear_clear]
    split
    · refine ⟨rfl, rfl, rfl, rfl, rfl, ?_, rfl, PutCut.stepOf_bind (2 * j + 2) none (PutCut.clear q1.names)⟩
      simp [putNext, PutCut.clear_bind, PutCut.clear_clear, hn1]
    · refine ⟨rfl, rfl, rfl, rfl, rfl, ?_, rfl, ?_⟩
      · simp [putDone, PutCut.clear_clear, hn1]
      · simp [putDone, hn1]

private theorem getWarp_step_conts {α : Type} {a : Agent} {P : PutCut.Plan} {es : List Nat} {k : Nat}
    {value : Option Expr.Scalar} {again : Nat → Option Expr.Scalar → α} {done : α}
    {n : Next (Except String α)} (h : GetWarpCut.step a P es k value again done = .ok n) :
    Conts (fun x => (∃ k' v, x = again k' v) ∨ x = done) n := by
  obtain ⟨_, -, ⟨-, rfl⟩ | ⟨-, -, -, -, -, rfl⟩⟩ := GetWarpCut.step_spec h
  · intro vs x hx
    match vs, hx with
    | [some c], hx =>
      simp only [PutCut.loadResult] at hx
      split at hx
      · cases hx; exact .inl ⟨_, _, rfl⟩
      · cases hx
  · intro vs x hx
    simp only [Except.ok.injEq] at hx
    subst hx
    split
    · exact .inl ⟨_, _, rfl⟩
    · exact .inr rfl

/-- **KeepsSignals, `get_warp`.** -/
theorem resolveGetWarp_keeps {q : Cursor} {s : Statement} {a : Agent} {args : List Argument}
    {n : Next (Except String Cursor)} (h : q.resolveGetWarp s a args = .ok n) :
    Conts (fun q' => KeepsSignals q q' ∧ PutCut.clear q'.names = PutCut.clear q.names) n := by
  obtain ⟨_, _, _, _, _, _, _, -, -, -, -, -, -, hs⟩ := resolveGetWarp_spec h
  have hc := getWarp_step_conts hs
  cases n with
  | finish => trivial
  | emitGroup _ _ k =>
    intro vs x hx
    rcases hc vs x hx with ⟨k', v, rfl⟩ | rfl
    · exact ⟨⟨rfl, rfl, rfl⟩, by simp [putNext, PutCut.clear_bind, PutCut.clear_clear]⟩
    · exact ⟨⟨rfl, rfl, rfl⟩, by simp [putDone, PutCut.clear_clear]⟩

/-- **ReadFree, `get_warp`.** Every continuation runs the same call again or the rest. -/
theorem resolveGetWarp_readFree {ctx : Context} {q : Cursor} {s : Statement} {a : Agent}
    {args : List Argument} {n : Next (Except String Cursor)}
    (hrf : ReadFreeCode ctx q.signals (s :: q.todo)) (h : q.resolveGetWarp s a args = .ok n) :
    Conts (ReadFree ctx) n := by
  obtain ⟨_, _, _, _, _, _, _, -, -, -, -, -, -, hs⟩ := resolveGetWarp_spec h
  have hc := getWarp_step_conts hs
  cases n with
  | finish => trivial
  | emitGroup _ _ k =>
    intro vs x hx
    rcases hc vs x hx with ⟨k', v, rfl⟩ | rfl
    · exact hrf
    · exact hrf.tail

private theorem toScalar_ne_region_gw {c : MemCell} {v : Expr.Scalar}
    (h : PutCut.toScalar c = some v) (r : Expr.Region) : v ≠ .region r := by
  obtain ⟨d, x⟩ := c
  cases d <;> simp only [PutCut.toScalar, Option.some.injEq, reduceCtorEq] at h <;>
    subst h <;> intro hr <;> cases hr

private theorem clear_scoped_gw {a : Agent} {names : List (Name × Expr.Scalar)}
    (hs : Expr.Scoped a names) : Expr.Scoped a (PutCut.clear names) :=
  fun n r hm => hs n r (List.mem_filter.mp hm).1

private theorem bind_scoped_gw {a : Agent} {names : List (Name × Expr.Scalar)} {k : Nat}
    {v : Option Expr.Scalar} (hv : ∀ r, v ≠ some (.region r))
    (hs : Expr.Scoped a names) : Expr.Scoped a (PutCut.bind k v names) := by
  intro n r hm
  cases v with
  | none =>
    simp only [PutCut.bind, List.mem_cons, Prod.mk.injEq, reduceCtorEq, and_false, false_or] at hm
    exact hs n r hm
  | some w =>
    simp only [PutCut.bind, List.mem_cons, Prod.mk.injEq, reduceCtorEq, and_false, false_or] at hm
    rcases hm with ⟨-, hwr⟩ | hm
    · exact False.elim (hv r (congrArg some hwr.symm))
    · exact hs n r hm

/-- **Scoped, `get_warp`.** Every continuation cursor returned by `resolveGetWarp` preserves
`Expr.Scoped a`. -/
theorem resolveGetWarp_scoped {q : Cursor} {s : Statement} {a : Agent} {args : List Argument}
    {n : Next (Except String Cursor)} (hs : Expr.Scoped a q.names)
    (h : q.resolveGetWarp s a args = .ok n) :
    Conts (fun q' => Expr.Scoped a q'.names) n := by
  obtain ⟨_, _, _, _, _, _, _, -, -, -, -, -, -, hstep⟩ := resolveGetWarp_spec h
  obtain ⟨_, -, ⟨-, rfl⟩ | ⟨-, -, -, -, -, rfl⟩⟩ := GetWarpCut.step_spec hstep
  · intro vs q' hq
    match vs, hq with
    | [some c], hq =>
      simp only [PutCut.loadResult] at hq
      cases hsc : PutCut.toScalar c with
      | none => simp [hsc] at hq
      | some v =>
        simp only [hsc, Except.ok.injEq] at hq
        subst hq
        exact bind_scoped_gw (fun r hr => toScalar_ne_region_gw hsc r (Option.some.inj hr))
          (clear_scoped_gw hs)
  · intro vs q' hq
    simp only [Except.ok.injEq] at hq
    subst hq
    split
    · exact bind_scoped_gw (v := none) (fun _ hr => nomatch hr) (clear_scoped_gw hs)
    · exact clear_scoped_gw hs

/-- **SoundAt, `effectWithGetWarp`.** -/
theorem effectWithGetWarp_sound_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx) (p : Cursor) :
    (p.effectWithGetWarp ctx lib).Sound ctx := by
  unfold effectWithGetWarp
  split
  · exact Fx.fail_sound _ _
  · exact Fx.seq_sound (LocalWord.writeback_sound _ _) (stmtsFx_sound_lib ctx hk ha _)

/-- **SoundAt, `checkedEffectWithGetWarp`.** -/
theorem checkedEffectWithGetWarp_sound_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx) (p : Cursor)
    (layout : Addr → Option Frontend.SignalRegion.Reading) :
    (p.checkedEffectWithGetWarp ctx layout lib).Sound ctx :=
  Fx.seq_sound (p.effectWithGetWarp_sound_lib hk ha)
    (Fx.cond_sound (fun _ _ _ => ⟨rfl, rfl⟩) (fun _ _ => Fx.ok_sound _))

/-- **SoundAt / FootprintSound, `Cursor.programWithGetWarp`.** -/
theorem programWithGetWarp_sound_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (pc : Except String Cursor)
    (hs : ∀ p, pc = .ok p → Expr.Scoped ctx.agent p.names) :
    ((programWithGetWarp ctx layout lib).segment pc).FootprintSound := by
  cases pc with
  | error _ => constructor <;> simp [programWithGetWarp]
  | ok p => exact (p.checkedEffectWithGetWarp_sound_lib hk ha layout).segment _ (hs p rfl)

/-- **Run, `Cursor.programWithGetWarp`.** -/
theorem programWithGetWarp_run {ctx : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    {pc : Except String Cursor} {σ τ : DistState}
    (h : ((programWithGetWarp ctx layout lib).segment pc).run σ = some τ) :
    ∃ p f, pc = .ok p ∧ (p.effectWithGetWarp ctx lib).run (p.frame σ) = .ok f ∧ f.memory = τ ∧
      p.cutAfterWithGetWarp ctx layout f = .ok ((programWithGetWarp ctx layout lib).next pc σ) := by
  cases pc with
  | error _ => cases h
  | ok p =>
    change ((p.checkedEffectWithGetWarp ctx layout lib).run (p.frame σ)).toOption.map (·.memory) =
      some τ at h
    cases hc : (p.checkedEffectWithGetWarp ctx layout lib).run (p.frame σ) with
    | error _ => rw [hc] at h; cases h
    | ok f =>
      rw [hc] at h
      have hm : f.memory = τ := Option.some.inj h
      obtain ⟨x, hx, h1⟩ := Expr.bind_ok hc
      obtain ⟨e, he, h2⟩ := Expr.bind_ok h1
      have hxf : x = f := Except.ok.inj h2
      subst hxf
      refine ⟨p, x, rfl, hx, hm, ?_⟩
      show p.cutAfterWithGetWarp ctx layout x = Except.ok
        (((p.effectWithGetWarp ctx lib).run (p.frame σ) >>= p.cutAfterWithGetWarp ctx layout).toOption.getD .finish)
      rw [hx]
      show p.cutAfterWithGetWarp ctx layout x = Except.ok ((p.cutAfterWithGetWarp ctx layout x).toOption.getD .finish)
      rw [he]; rfl

/-- **Frame, `Cursor.programWithGetWarp`.** A step of `programWithGetWarp` modifies no cell
outside its write footprint, and agreement on its read footprint and agent-local state yields
the exact same next cut and matching written cells. -/
theorem programWithGetWarp_frame {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor}
    (hs : Expr.Scoped ctx.agent p.names) {σ τ σ' : DistState}
    (hrun : ((programWithGetWarp ctx layout lib).segment (.ok p)).run σ = some τ)
    (hag : DistState.AgreesOn (((programWithGetWarp ctx layout lib).segment (.ok p)).reads σ) σ σ')
    (hl : DistState.SameLocal ctx.agent σ σ') :
    (∀ addr, addr ∉ ((programWithGetWarp ctx layout lib).segment (.ok p)).writes σ →
      τ.cell addr = σ.cell addr) ∧
    (∃ τ', ((programWithGetWarp ctx layout lib).segment (.ok p)).run σ' = some τ' ∧
      DistState.AgreesOn (((programWithGetWarp ctx layout lib).segment (.ok p)).writes σ) τ τ' ∧
      DistState.SameLocal ctx.agent τ τ') ∧
    (programWithGetWarp ctx layout lib).next (.ok p) σ' =
      (programWithGetWarp ctx layout lib).next (.ok p) σ := by
  have hsound := programWithGetWarp_sound_lib hk ha layout (.ok p) (fun _ h => by cases h; exact hs)
  have heff := p.checkedEffectWithGetWarp_sound_lib hk ha layout
  obtain ⟨p', f, hp', hf, hmem, hcut⟩ := programWithGetWarp_run hrun
  cases hp'
  have hchk : (p.checkedEffectWithGetWarp ctx layout lib).run (p.frame σ) = .ok f := by
    show (p.effectWithGetWarp ctx lib).run (p.frame σ) >>= _ = _
    rw [hf]
    show (p.cutAfterWithGetWarp ctx layout f >>= fun _ => .ok f) = _
    rw [hcut]; rfl
  obtain ⟨-, -, hdet⟩ := heff.determine (p.frame σ) σ' hag hl
  obtain ⟨υ, hυ, hagree, hloc⟩ := hdet f hchk
  have hrun' : ((programWithGetWarp ctx layout lib).segment (.ok p)).run σ' = some υ := by
    change ((p.checkedEffectWithGetWarp ctx layout lib).run (p.frame σ')).toOption.map (·.memory) =
      some υ
    have hfr : { p.frame σ with memory := σ' } = p.frame σ' := rfl
    rw [hfr] at hυ
    rw [hυ]; rfl
  refine ⟨fun addr haddr => hsound.frame σ τ hrun addr haddr,
    ⟨υ, hrun', by rw [← hmem]; exact hagree, by rw [← hmem]; exact hloc⟩, ?_⟩
  have hfr : { p.frame σ with memory := σ' } = p.frame σ' := rfl
  rw [hfr] at hυ
  obtain ⟨x', hx', h1'⟩ := Expr.bind_ok hυ
  obtain ⟨e', he', h2'⟩ := Expr.bind_ok h1'
  have hx'eq : x' = { f with memory := υ } := Except.ok.inj h2'
  subst hx'eq
  show (((p.effectWithGetWarp ctx lib).run (p.frame σ') >>= p.cutAfterWithGetWarp ctx layout).toOption.getD .finish) =
    (((p.effectWithGetWarp ctx lib).run (p.frame σ) >>= p.cutAfterWithGetWarp ctx layout).toOption.getD .finish)
  rw [hx', hf]
  rfl

end Cursor

/-! ## Part 3: `Nested` and `Unroll` Soundness & Launch Metatheorems -/

private theorem fx_ext_gw {A B : Fx} (hr : ∀ f, A.run f = B.run f) (h₁ : A.reads = B.reads)
    (h₂ : A.writes = B.writes) : A = B := by
  cases A; cases B; cases h₁; cases h₂; congr; funext f; exact hr f

private theorem walk_ext_gw {A B : Walk} (hr : ∀ f, A.run f = B.run f)
    (h₁ : ∀ f, A.reads f = B.reads f) (h₂ : ∀ f, A.writes f = B.writes f) : A = B := by
  cases A; cases B; congr <;> funext f
  · exact hr f
  · exact h₁ f
  · exact h₂ f

private theorem dropWhile_head_gw {α : Type} {P : α → Bool} :
    ∀ {l : List α} {s : α} {ss : List α}, l.dropWhile P = s :: ss → P s = Bool.false
  | [], _, _, h => by simp at h
  | x :: xs, s, ss, h => by
    by_cases hx : P x
    · rw [List.dropWhile_cons_of_pos hx] at h
      exact dropWhile_head_gw h
    · rw [List.dropWhile_cons_of_neg hx] at h
      cases h
      simpa using hx

private theorem restWithGetWarp_head {p : Cursor} {s : Statement} {ss : List Statement}
    (h : p.restWithGetWarp = s :: ss) :
    Cursor.siteWithGetWarp p.signals s = Bool.true := by
  have := dropWhile_head_gw (P := fun s => !Cursor.siteWithGetWarp p.signals s) h
  simpa using this

private theorem resume_restWithGetWarp (p : Cursor) :
    (Nested.resume p p.restWithGetWarp).restWithGetWarp = p.restWithGetWarp := by
  cases h : p.restWithGetWarp with
  | nil => rfl
  | cons s ss =>
    show List.dropWhile (fun s => !Cursor.siteWithGetWarp p.signals s) (s :: ss) = s :: ss
    exact List.dropWhile_cons_of_neg (by simp [restWithGetWarp_head h])

private theorem leaf_ok_gw {chk : Expr.Frame → Except String Unit} {r r' : List Statement}
    {f g : Expr.Frame} (h : (Walk.leaf chk r).run f = .ok (g, r')) :
    (∃ u, chk f = .ok u) ∧ g = f ∧ r' = r := by
  obtain ⟨u, hu, hg⟩ := Walk.map_ok h
  have hg' : (f, r) = (g, r') := hg
  obtain ⟨h1, h2⟩ := Prod.mk.inj hg'
  exact ⟨⟨u, hu⟩, h1.symm, h2.symm⟩

private theorem cond_ok_gw {c : Value} {k : Expr.Scalar → Walk}
    (hv : ∀ v, (∀ b : Bool, v ≠ .boolean b) → k v = .fail "expected a boolean condition")
    {f g : Expr.Frame} {r : List Statement}
    (h : (Walk.cond (Expr.eval · c) (Expr.evalReads · c) k).run f = .ok (g, r)) :
    ∃ b : Bool, Expr.eval f c = .ok (.boolean b) ∧ (k (.boolean b)).run f = .ok (g, r) := by
  obtain ⟨v, hv₁, h⟩ := Expr.bind_ok h
  by_cases hv' : ∃ b : Bool, v = .boolean b
  · obtain ⟨b, rfl⟩ := hv'; exact ⟨b, hv₁, h⟩
  · rw [hv v fun b h => hv' ⟨b, h⟩] at h; cases h

private theorem checkedWithGetWarp_ok {ctx : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor} {f g : Expr.Frame}
    (h : (p.checkedEffectWithGetWarp ctx layout lib).run f = .ok g) :
    (p.effectWithGetWarp ctx lib).run f = .ok g ∧ ∃ e, p.cutAfterWithGetWarp ctx layout g = .ok e := by
  obtain ⟨x, hx, h⟩ := Expr.bind_ok h
  obtain ⟨e, he, h⟩ := Expr.bind_ok h
  cases h
  exact ⟨hx, e, he⟩

namespace Nested

private theorem checkWithGetWarp_memory (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (r : List Statement) (f : Expr.Frame) (σ : DistState) :
    checkWithGetWarp ctx layout p r { f with memory := σ } =
      checkWithGetWarp ctx layout p r f := rfl

private theorem flatWithGetWarp_fx_lib (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (lib : Ops.Library) :
    (flatWithGetWarp ctx layout p lib).fx = p.checkedEffectWithGetWarp ctx layout lib :=
  fx_ext_gw (fun f => by
    simp only [Walk.fx, flatWithGetWarp]
    cases (p.checkedEffectWithGetWarp ctx layout lib).run f <;> rfl) rfl rfl

private theorem walkWithGetWarp_nested_lib {ctx : Worker}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor} (lib : Ops.Library)
    (h : Macro.anyNestedList (Cursor.siteWithGetWarp p.signals) p.codeWithGetWarp = Bool.true) :
    walkWithGetWarp ctx layout p lib = .seq (LocalWord.writeback ctx p.pending)
      (walkLWithGetWarp ctx p.signals (checkWithGetWarp ctx layout p) p.todo []
        (.leaf (checkWithGetWarp ctx layout p []) []) lib) := by
  unfold walkWithGetWarp; exact if_pos h

private theorem walkWithGetWarp_flat_lib {ctx : Worker}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor} (lib : Ops.Library)
    (h : Macro.anyNestedList (Cursor.siteWithGetWarp p.signals) p.codeWithGetWarp = Bool.false) :
    walkWithGetWarp ctx layout p lib = flatWithGetWarp ctx layout p lib := by
  unfold walkWithGetWarp; exact if_neg (by rw [h]; decide)

private theorem resume_cutWithGetWarp (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) (f : Expr.Frame) :
    (resume p p.restWithGetWarp).cutAfterWithGetWarp ctx layout f =
      p.cutAfterWithGetWarp ctx layout f := by
  unfold Cursor.cutAfterWithGetWarp
  rw [resume_restWithGetWarp]
  rfl

private theorem walkLWithGetWarp_rec_lib (ctx : Worker) (signals : List Name)
    (chk : List Statement → Expr.Frame → Except String Unit) (lib : Ops.Library)
    (P : Walk → List Statement → Prop)
    (leaf : ∀ s after, Cursor.siteWithGetWarp signals s = Bool.true →
      P (.leaf (chk (s :: after)) (s :: after)) (s :: after))
    (fail : ∀ e l, P (.fail e) l)
    (step : ∀ s after K, P K after → P (.seq (stmtFx ctx s lib) K) (s :: after))
    (branch : ∀ c yes no after K (k : Expr.Scalar → Walk),
      (∀ b : Bool, k (.boolean b) = walkLWithGetWarp ctx signals chk (if b then yes else no) after K lib) →
      (∀ v, (∀ b : Bool, v ≠ .boolean b) → k v = .fail "expected a boolean condition") →
      (∀ b : Bool, P (walkLWithGetWarp ctx signals chk (if b then yes else no) after K lib)
        ((if b then yes else no) ++ after)) →
      P (.cond (Expr.eval · c) (Expr.evalReads · c) k) (.branch c yes no :: after)) :
    ∀ l after K, P K after → P (walkLWithGetWarp ctx signals chk l after K lib) (l ++ after) := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
  intro after K hK
  cases l with
  | nil => exact hK
  | cons s ss =>
    have hss : P (walkLWithGetWarp ctx signals chk ss after K lib) (ss ++ after) :=
      ih (sizeOf ss) (by subst hn; simp only [List.cons.sizeOf_spec]; omega) ss rfl after K hK
    show P (walkSWithGetWarp ctx signals chk s (ss ++ after)
      (walkLWithGetWarp ctx signals chk ss after K lib) lib) (s :: (ss ++ after))
    cases s
    case branch c yes no =>
      simp only [walkSWithGetWarp]
      split
      · exact leaf _ _ ‹_›
      · split
        · refine branch c yes no (ss ++ after) (walkLWithGetWarp ctx signals chk ss after K lib)
            _ (fun b => by cases b <;> rfl) (fun v hv => by
              cases v with
              | boolean b => exact absurd rfl (hv b)
              | _ => rfl) (fun b => ?_)
          cases b
          · exact ih (sizeOf no) (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega) no rfl _ _ hss
          · exact ih (sizeOf yes) (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega) yes rfl _ _ hss
        · exact step _ _ _ hss
    all_goals
      simp only [walkSWithGetWarp, plainWithGetWarp]
      split
      · exact leaf _ _ ‹_›
      · split
        · exact fail _ _
        · exact step _ _ _ hss

theorem walkWithGetWarp_sound_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) :
    (walkWithGetWarp ctx layout p lib).Sound ctx := by
  cases hb : Macro.anyNestedList (Cursor.siteWithGetWarp p.signals) p.codeWithGetWarp
  · rw [walkWithGetWarp_flat_lib lib hb]
    have hs := p.checkedEffectWithGetWarp_sound_lib hk ha layout
    refine ⟨by rw [flatWithGetWarp_fx_lib]; exact hs, fun f σ hag hsl g r hr => ?_⟩
    obtain ⟨g₀, hrun, hg⟩ := Walk.map_ok hr
    have hg' : (g₀, p.restWithGetWarp) = (g, r) := hg
    obtain ⟨-, rfl⟩ := Prod.mk.inj hg'
    obtain ⟨-, -, hd⟩ := hs.determine f σ hag hsl
    obtain ⟨τ, hτ, -⟩ := hd g₀ hrun
    refine ⟨{ g₀ with memory := τ }, ?_⟩
    show (·, p.restWithGetWarp) <$> (p.checkedEffectWithGetWarp ctx layout lib).run { f with memory := σ } = _
    rw [hτ]; rfl
  · rw [walkWithGetWarp_nested_lib lib hb]
    refine Walk.seq_sound (LocalWord.writeback_sound _ _) ?_
    refine walkLWithGetWarp_rec_lib ctx p.signals (checkWithGetWarp ctx layout p) lib
      (fun W _ => W.Sound ctx)
      (fun s after _ => Walk.leaf_sound (checkWithGetWarp_memory ctx layout p _) _)
      (fun e _ => Walk.fail_sound _ e)
      (fun s _ _ hK => Walk.seq_sound (stmtFx_sound_lib ctx hk ha s) hK)
      (fun c _ _ _ _ k hb hv hP => ?_) p.todo [] _
      (Walk.leaf_sound (checkWithGetWarp_memory ctx layout p _) _)
    refine Walk.cond_sound
      (fun f σ h => ⟨(Expr.eval_congr f σ c h).2, (Expr.eval_congr f σ c h).1⟩) fun v => ?_
    by_cases hv' : ∃ b : Bool, v = .boolean b
    · obtain ⟨b, rfl⟩ := hv'
      rw [hb]; exact hP b
    · rw [hv v fun b h => hv' ⟨b, h⟩]
      exact Walk.fail_sound _ _

theorem programWithGetWarp_sound_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (pc : Except String Cursor) (hs : ∀ p, pc = .ok p → Expr.Scoped ctx.agent p.names) :
    ((programWithGetWarp ctx layout lib).segment pc).FootprintSound := by
  cases pc with
  | error _ => constructor <;> simp [programWithGetWarp]
  | ok p => exact (walkWithGetWarp_sound_lib hk ha layout p).fx.segment _ (hs p rfl)

theorem walkWithGetWarp_cut_lib {ctx : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor}
    {f g : Expr.Frame} {r : List Statement}
    (h : (walkWithGetWarp ctx layout p lib).run f = .ok (g, r)) :
    (∃ e, (resume p r).cutAfterWithGetWarp ctx layout g = .ok e) ∧
      ∀ s ss, r = s :: ss → Cursor.siteWithGetWarp p.signals s = Bool.true := by
  cases hb : Macro.anyNestedList (Cursor.siteWithGetWarp p.signals) p.codeWithGetWarp
  · rw [walkWithGetWarp_flat_lib lib hb] at h
    obtain ⟨g₀, hrun, hg⟩ := Walk.map_ok h
    have hg' : (g₀, p.restWithGetWarp) = (g, r) := hg
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj hg'
    obtain ⟨-, e, he⟩ := checkedWithGetWarp_ok hrun
    exact ⟨⟨e, by rw [resume_cutWithGetWarp]; exact he⟩, fun s ss h => restWithGetWarp_head h⟩
  · rw [walkWithGetWarp_nested_lib lib hb] at h
    have key := walkLWithGetWarp_rec_lib ctx p.signals (checkWithGetWarp ctx layout p) lib
      (fun W _ => ∀ f g r, W.run f = .ok (g, r) →
        (∃ e, (resume p r).cutAfterWithGetWarp ctx layout g = .ok e) ∧
          ∀ s ss, r = s :: ss → Cursor.siteWithGetWarp p.signals s = Bool.true)
      (fun s' after hs f g r h => by
        obtain ⟨⟨u, hu⟩, rfl, rfl⟩ := leaf_ok_gw h
        obtain ⟨e, he, -⟩ := Walk.map_ok hu
        exact ⟨⟨e, he⟩, fun s ss h => by cases h; exact hs⟩)
      (fun _ _ _ _ _ h => by cases h)
      (fun _ _ _ hK f g r h => by
        obtain ⟨g₁, -, h⟩ := Expr.bind_ok h
        exact hK g₁ g r h)
      (fun c yes no after K k hb hv hP f g r h => by
        obtain ⟨b, -, h⟩ := cond_ok_gw hv h
        rw [hb] at h; exact hP b f g r h)
      p.todo [] (.leaf (checkWithGetWarp ctx layout p []) [])
      (fun f g r h => by
        obtain ⟨⟨u, hu⟩, rfl, rfl⟩ := leaf_ok_gw h
        obtain ⟨e, he, -⟩ := Walk.map_ok hu
        exact ⟨⟨e, he⟩, fun s ss h => by cases h⟩)
    obtain ⟨g₁, -, h⟩ := Expr.bind_ok h
    exact key g₁ g r h

theorem programWithGetWarp_run_lib {ctx : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    {pc : Except String Cursor} {σ τ : DistState}
    (h : ((programWithGetWarp ctx layout lib).segment pc).run σ = some τ) :
    ∃ p f r, pc = .ok p ∧ (walkWithGetWarp ctx layout p lib).run (p.frame σ) = .ok (f, r) ∧
      f.memory = τ ∧
      (resume p r).cutAfterWithGetWarp ctx layout f = .ok ((programWithGetWarp ctx layout lib).next pc σ) := by
  cases pc with
  | error _ => cases h
  | ok p =>
    change (Prod.fst <$> (walkWithGetWarp ctx layout p lib).run (p.frame σ)).toOption.map (·.memory) =
      some τ at h
    cases hw : (walkWithGetWarp ctx layout p lib).run (p.frame σ) with
    | error => rw [hw] at h; cases h
    | ok fr =>
      obtain ⟨f, r⟩ := fr
      rw [hw] at h
      have hm : f.memory = τ := Option.some.inj h
      obtain ⟨⟨e, he⟩, -⟩ := walkWithGetWarp_cut_lib hw
      refine ⟨p, f, r, rfl, hw, hm, ?_⟩
      show _ = Except.ok (((walkWithGetWarp ctx layout p lib).run (p.frame σ) >>= fun fr =>
        (resume p fr.2).cutAfterWithGetWarp ctx layout fr.1).toOption.getD .finish)
      rw [hw]
      show _ = Except.ok (((resume p r).cutAfterWithGetWarp ctx layout f).toOption.getD .finish)
      rw [he]; rfl

theorem nextWithGetWarp_determine_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor} {σ τ : DistState}
    {f : Expr.Frame} {r : List Statement}
    (hag : DistState.AgreesOn ((walkWithGetWarp ctx layout p lib).reads (p.frame σ)) σ τ)
    (hl : DistState.SameLocal ctx.agent σ τ)
    (h : (walkWithGetWarp ctx layout p lib).run (p.frame σ) = .ok (f, r)) :
    (programWithGetWarp ctx layout lib).next (.ok p) τ =
      (programWithGetWarp ctx layout lib).next (.ok p) σ := by
  have hs := walkWithGetWarp_sound_lib hk ha layout p
  obtain ⟨g', hg'⟩ := hs.rest (p.frame σ) τ hag hl f r h
  obtain ⟨-, -, hd⟩ := hs.fx.determine (p.frame σ) τ hag hl
  obtain ⟨υ, hυ, -⟩ := hd f (by show Prod.fst <$> _ = _; rw [h]; rfl)
  have hτ : (walkWithGetWarp ctx layout p lib).run (p.frame τ) = .ok (g', r) := hg'
  change Prod.fst <$> (walkWithGetWarp ctx layout p lib).run (p.frame τ) = _ at hυ
  rw [hτ] at hυ
  have hg : g' = { f with memory := υ } := Except.ok.inj hυ
  show ((walkWithGetWarp ctx layout p lib).run (p.frame τ) >>= fun fr =>
      (resume p fr.2).cutAfterWithGetWarp ctx layout fr.1).toOption.getD .finish =
    ((walkWithGetWarp ctx layout p lib).run (p.frame σ) >>= fun fr =>
      (resume p fr.2).cutAfterWithGetWarp ctx layout fr.1).toOption.getD .finish
  rw [hτ, h, hg]; rfl

theorem threadLaunchWithGetWarp_sound_lib {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {lib : ScaleArgs → Ops.Library} {a : ScaleArgs}
    {pc : Except String Cursor} (h : threads a.threadAgent = some a)
    (hk : ContractsSoundAt a.worker (lib a)) (ha : AllocsScoped a.worker)
    (hs : ∀ p, pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((threadLaunchWithGetWarp env σ threads body signals floats lib).program a.threadAgent).segment
      pc).FootprintSound := by
  simp only [threadLaunchWithGetWarp, h, if_true]
  exact programWithGetWarp_sound_lib hk ha a.signalRegion pc hs

theorem threadLaunchWithGetWarp_footprints_lib {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {lib : ScaleArgs → Ops.Library} (actor : Agent)
    (pc : Except String Cursor)
    (hk : ∀ a, threads actor = some a → ContractsSoundAt a.worker (lib a))
    (hs : ∀ a p, threads actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((threadLaunchWithGetWarp env σ threads body signals floats lib).program actor).segment
      pc).FootprintSound := by
  simp only [threadLaunchWithGetWarp]
  cases h : threads actor with
  | none => constructor <;> simp [blockedGetWarp]
  | some a =>
    simp only
    split
    · rename_i he; subst he
      exact programWithGetWarp_sound_lib (hk a h) (thread_allocsScoped _ _ _) a.signalRegion pc
        fun p hp => hs a p h hp
    · constructor <;> simp [blockedGetWarp]

end Nested

namespace Unroll

private theorem sizeOf_append_right_gw' {α : Type} [SizeOf α] (a b : List α) :
    sizeOf b ≤ sizeOf (a ++ b) := by
  induction a with
  | nil => exact Nat.le_refl _
  | cons _ xs ih => simp only [List.cons_append, List.cons.sizeOf_spec]; omega

private theorem siteWithGetWarp_not_replayable {signals : List Name} {t : Statement}
    (ht : Cursor.siteWithGetWarp signals t = Bool.true) : replayable t = Bool.false := by
  cases t
  case assign dst v =>
    cases dst
    case «variable» id =>
      cases v
      case call callee args =>
        unfold replayable
        split
        · rename_i id' he
          cases he
          simp [Cursor.siteWithGetWarp, Cursor.site] at ht
        · rename_i id' v' _ he
          cases he
          rfl
        · rfl
      all_goals simp [Cursor.siteWithGetWarp, Cursor.site] at ht
    all_goals simp [replayable]
  all_goals simp [replayable]

private theorem unitWithGetWarp_not_replayable {signals : List Name} {t : Statement}
    (ht : (unitHeadWithGetWarp? signals t).isSome = Bool.true) : replayable t = Bool.false := by
  cases t
  case loop => rfl
  all_goals simp [unitHeadWithGetWarp?] at ht

private theorem split_replay_gw {t : Statement} (ht : replayable t = Bool.false) :
    ∀ (Rb S : List Statement), Rb.all replayable = Bool.true →
      (Rb ++ t :: S).dropWhile replayable = t :: S ∧ (Rb ++ t :: S).takeWhile replayable = Rb
  | [], S, _ => by simp [ht]
  | s :: ss, S, h => by
    simp only [List.all_cons, Bool.and_eq_true] at h
    obtain ⟨h1, h2⟩ := split_replay_gw ht ss S h.2
    simp [h.1, h1, h2]

private theorem unitWithGetWarp_stop {signals : List Name} {i : Name} {v : Nat}
    {Rb : List Statement} {t : Statement} {S : List Statement} (hv : v + 1 < 2^31)
    (hR : Rb.all replayable = Bool.true)
    (ht : Cursor.siteWithGetWarp signals t = Bool.true) (hr : (Macro.rebinds t).isEmpty = Bool.true) :
    unitHeadWithGetWarp? signals (unit i v (Rb ++ t :: S)) = some (i, v, Rb, t, S) := by
  obtain ⟨h1, h2⟩ := split_replay_gw (siteWithGetWarp_not_replayable ht) Rb S hR
  have hv' : v < 2147483647 := by omega
  unfold unit
  rw [unitHeadWithGetWarp?]
  split
  · rename_i t' S' hdrop
    rw [h1] at hdrop; cases hdrop
    simp [h2, ht, hr, hv']
  · rename_i hdrop
    rw [h1] at hdrop; cases hdrop

private theorem unitWithGetWarp_stop_nested {signals : List Name} {i : Name} {v : Nat}
    {Rb : List Statement} {t : Statement} {S : List Statement} (hv : v + 1 < 2^31)
    (hR : Rb.all replayable = Bool.true)
    (ht : (unitHeadWithGetWarp? signals t).isSome = Bool.true) :
    unitHeadWithGetWarp? signals (unit i v (Rb ++ t :: S)) = some (i, v, Rb, t, S) := by
  obtain ⟨h1, h2⟩ := split_replay_gw (unitWithGetWarp_not_replayable ht) Rb S hR
  have hv' : v < 2147483647 := by omega
  unfold unit
  rw [unitHeadWithGetWarp?]
  split
  · rename_i t' S' hdrop
    rw [h1] at hdrop; cases hdrop
    simp [h2, ht, hv']
  · rename_i hdrop
    rw [h1] at hdrop; cases hdrop

theorem cutInWithGetWarp_memory (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (f : Expr.Frame) (σ : DistState) :
    cutInWithGetWarp ctx layout p { f with memory := σ } = cutInWithGetWarp ctx layout p f := by
  induction hn : sizeOf p.todo using Nat.strong_induction_on generalizing p f σ with
  | _ n ih =>
  rw [cutInWithGetWarp, cutInWithGetWarp]
  cases hterm : p.terminal with
  | some _ => rfl
  | none =>
    cases htodo : p.todo with
    | nil => rfl
    | cons s ss =>
      dsimp only
      cases hu : unitHeadWithGetWarp? p.signals s with
      | none => rfl
      | some x =>
        obtain ⟨i, v, Rb, t, S⟩ := x
        have hspec := unitHeadWithGetWarp_spec hu
        have hR := hspec.2.1
        dsimp only
        by_cases hi : f.fixed.contains i = Bool.true
        · simp only [hi, if_true]
        · rw [if_neg hi, if_neg hi]
          rw [show enter { f with memory := σ } i v = { enter f i v with memory := σ } from rfl,
            (replay_run ctx _ Rb hR (enter f i v) σ).1]
          cases hrb : (stmtsFx ctx Rb).run (enter f i v) with
          | error _ => rfl
          | ok g =>
            dsimp only [Functor.map, Except.map]
            by_cases ht : (unitHeadWithGetWarp? p.signals t).isSome = Bool.true
            · simp only [ht, ↓reduceIte]
              have hlt : sizeOf (Cursor.start { g with memory := σ } (t :: S) p.signals).todo < n := by
                have hle := sizeOf_append_right_gw' Rb (t :: S)
                show sizeOf (t :: S) < n
                rw [← hn, htodo, hspec.1]
                have h1 : sizeOf (Rb ++ t :: S) < sizeOf (unit i v (Rb ++ t :: S)) := by
                  unfold unit; simp only [Statement.loop.sizeOf_spec]; omega
                have h2 : sizeOf (unit i v (Rb ++ t :: S)) < sizeOf (unit i v (Rb ++ t :: S) :: ss) := by
                  simp only [List.cons.sizeOf_spec]; omega
                omega
              have hcur : Cursor.start { g with memory := σ } (t :: S) p.signals =
                  Cursor.start g (t :: S) p.signals := rfl
              rw [hcur, ih _ hlt (Cursor.start g (t :: S) p.signals) g σ rfl]
              rfl
            · simp only [ht]; rfl

theorem cutInWithGetWarp_rest (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) (f : Expr.Frame) :
    cutInWithGetWarp ctx layout (Nested.resume p p.restWithGetWarp) f =
      p.cutAfterWithGetWarp ctx layout f := by
  have hc : (Nested.resume p p.restWithGetWarp).cutAfterWithGetWarp ctx layout f =
      p.cutAfterWithGetWarp ctx layout f := by
    unfold Cursor.cutAfterWithGetWarp; rw [resume_restWithGetWarp]; rfl
  rw [cutInWithGetWarp]
  split
  · rename_i s ss _ hs
    have hs' : p.restWithGetWarp = s :: ss := hs
    have hu : unitHeadWithGetWarp? (Nested.resume p p.restWithGetWarp).signals s = none :=
      unitHeadWithGetWarp_site (restWithGetWarp_head ((resume_restWithGetWarp p).trans hs'))
    rw [hu]; exact hc
  · exact hc

private theorem checkWithGetWarp_memory (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) (r : List Statement) (f : Expr.Frame) (σ : DistState) :
    checkWithGetWarp ctx layout p r { f with memory := σ } =
      checkWithGetWarp ctx layout p r f := by
  unfold checkWithGetWarp; rw [cutInWithGetWarp_memory]

private theorem walkWithGetWarp_nested {ctx : Worker}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor} {lib : Ops.Library}
    (h : Macro.anyNestedList (Cursor.siteWithGetWarp p.signals) p.codeWithGetWarp = Bool.true) :
    walkWithGetWarp ctx layout p lib = .seq (LocalWord.writeback ctx p.pending)
      (walkLWithGetWarp ctx p.signals (checkWithGetWarp ctx layout p) p.todo []
        (.leaf (checkWithGetWarp ctx layout p []) []) lib) := by
  unfold walkWithGetWarp; exact if_pos h

private theorem walkWithGetWarp_flat {ctx : Worker}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor} {lib : Ops.Library}
    (h : Macro.anyNestedList (Cursor.siteWithGetWarp p.signals) p.codeWithGetWarp = Bool.false) :
    walkWithGetWarp ctx layout p lib = Nested.flatWithGetWarp ctx layout p lib := by
  unfold walkWithGetWarp; exact if_neg (by rw [h]; decide)

private theorem dynKWithGetWarp_sound {c : Worker} {ctx : Worker} {signals : List Name}
    {chk : List Statement → Expr.Frame → Except String Unit}
    (hchk : ∀ r f σ, chk r { f with memory := σ } = chk r f) {i : Name} {B : List Statement}
    {Wb : Walk} {after : List Statement} {K : Walk} (hK : K.Sound c) (hB : Wb.Sound c) :
    ∀ vs, (dynKWithGetWarp ctx signals chk i B Wb after K vs).Sound c
  | [] => hK
  | v :: vs => scopeW_sound hB (fun g r => by
      cases r with
      | nil => exact dynKWithGetWarp_sound hchk hK hB vs
      | cons t S =>
        simp only [iterContWithGetWarp]
        split
        · exact Walk.cond_sound (fun h σ _ => ⟨rfl, scopeStop_memory ctx i v h g σ _⟩)
            fun _ => Walk.leaf_sound (hchk _) _
        · exact Walk.fail_sound _ _)
      (fun g τ r => by cases r <;> rfl)

private theorem walkLWithGetWarp_rec (ctx : Worker) (signals : List Name)
    (chk : List Statement → Expr.Frame → Except String Unit) (lib : Ops.Library)
    (P : Walk → List Statement → Prop)
    (leaf : ∀ s after, stopWithGetWarp signals s = Bool.true →
      P (.leaf (chk (s :: after)) (s :: after)) (s :: after))
    (fail : ∀ e l, P (.fail e) l)
    (step : ∀ s after K, P K after → P (.seq (stmtFx ctx s lib) K) (s :: after))
    (branch : ∀ c yes no after K (k : Expr.Scalar → Walk),
      (∀ b : Bool, k (.boolean b) = walkLWithGetWarp ctx signals chk (if b then yes else no) after K lib) →
      (∀ v, (∀ b : Bool, v ≠ .boolean b) → k v = .fail "expected a boolean condition") →
      (∀ b : Bool, P (walkLWithGetWarp ctx signals chk (if b then yes else no) after K lib)
        ((if b then yes else no) ++ after)) →
      P (.cond (Expr.eval · c) (Expr.evalReads · c) k) (.branch c yes no :: after))
    (dyn : ∀ s after K l i B,
      dynamicCellsWithGetWarp? (threadScalarCells ctx.allocs) signals s = some (l, i, B) →
      P K after →
      P (walkLWithGetWarp ctx signals chk B [] (.leaf (chk []) []) lib) B →
      P (.cond (dynPlan l i) (planReads · l)
        (dynKWithGetWarp ctx signals chk i B
          (walkLWithGetWarp ctx signals chk B [] (.leaf (chk []) []) lib) after K))
        (s :: after))
    (empty : P (.leaf (chk []) []) []) :
    ∀ l after K, P K after → P (walkLWithGetWarp ctx signals chk l after K lib) (l ++ after) := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
  intro after K hK
  cases l with
  | nil => exact hK
  | cons s ss =>
    have hss : P (walkLWithGetWarp ctx signals chk ss after K lib) (ss ++ after) :=
      ih (sizeOf ss) (by subst hn; simp only [List.cons.sizeOf_spec]; omega) ss rfl after K hK
    show P (walkSWithGetWarp ctx signals chk s (ss ++ after)
      (walkLWithGetWarp ctx signals chk ss after K lib) lib) (s :: (ss ++ after))
    cases s
    case branch c yes no =>
      simp only [walkSWithGetWarp]
      split
      · exact leaf _ _ ‹_›
      · split
        · refine branch c yes no (ss ++ after) (walkLWithGetWarp ctx signals chk ss after K lib)
            _ (fun b => by cases b <;> rfl) (fun v hv => by
              cases v with
              | boolean b => exact absurd rfl (hv b)
              | _ => rfl) (fun b => ?_)
          cases b
          · exact ih (sizeOf no) (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega) no rfl _ _ hss
          · exact ih (sizeOf yes) (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega) yes rfl _ _ hss
        · exact step _ _ _ hss
    case loop bs it args body =>
      simp only [walkSWithGetWarp, plainWithGetWarp]
      split
      · exact leaf _ _ ‹_›
      · split
        · rename_i l' i' B' hdyn
          have hBeq : B' = body := by
            unfold dynamicCellsWithGetWarp? at hdyn
            cases hlf : (Statement.loop bs it args body).loopForm with
            | error _ => simp [hlf] at hdyn
            | ok lf =>
              simp only [hlf] at hdyn
              cases hsch : lf.schedule with
              | serial =>
                cases hrgs : lf.ranges with
                | nil => simp [hsch, hrgs] at hdyn
                | cons r rs =>
                  cases rs with
                  | nil =>
                    simp only [hsch, hrgs] at hdyn
                    split at hdyn
                    · cases hdyn; rfl
                    · cases hdyn
                  | cons _ _ => simp [hsch, hrgs] at hdyn
              | _ => simp [hsch] at hdyn
          subst hBeq
          have hB : P (walkLWithGetWarp ctx signals chk B' [] (.leaf (chk []) []) lib) (B' ++ []) :=
            ih (sizeOf B') (by subst hn; simp only [List.cons.sizeOf_spec, Statement.loop.sizeOf_spec]; omega) B' rfl [] _ empty
          rw [List.append_nil] at hB
          exact dyn _ _ _ l' i' B' hdyn hss hB
        · split
          · exact fail _ _
          · exact step _ _ _ hss
    all_goals
      simp only [walkSWithGetWarp, plainWithGetWarp]
      split
      · exact leaf _ _ ‹_›
      · split
        · rename_i l' i' B' hdyn
          simp [dynamicCellsWithGetWarp?] at hdyn
        · split
          · exact fail _ _
          · exact step _ _ _ hss

theorem walkWithGetWarp_sound_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor) :
    (walkWithGetWarp ctx layout p lib).Sound ctx := by
  cases hb : Macro.anyNestedList (Cursor.siteWithGetWarp p.signals) p.codeWithGetWarp
  · rw [walkWithGetWarp_flat hb]
    have hs := p.checkedEffectWithGetWarp_sound_lib hk ha layout
    refine ⟨by
      have hfx : (Nested.flatWithGetWarp ctx layout p lib).fx =
          p.checkedEffectWithGetWarp ctx layout lib :=
        fx_ext_gw (fun f => by
          simp only [Walk.fx, Nested.flatWithGetWarp]
          cases (p.checkedEffectWithGetWarp ctx layout lib).run f <;> rfl) rfl rfl
      rw [hfx]; exact hs, fun f σ hag hsl g r hr => ?_⟩
    obtain ⟨g₀, hrun, hg⟩ := Walk.map_ok hr
    have hg' : (g₀, p.restWithGetWarp) = (g, r) := hg
    obtain ⟨-, rfl⟩ := Prod.mk.inj hg'
    obtain ⟨-, -, hd⟩ := hs.determine f σ hag hsl
    obtain ⟨τ, hτ, -⟩ := hd g₀ hrun
    refine ⟨{ g₀ with memory := τ }, ?_⟩
    show (·, p.restWithGetWarp) <$> (p.checkedEffectWithGetWarp ctx layout lib).run { f with memory := σ } = _
    rw [hτ]; rfl
  · rw [walkWithGetWarp_nested hb]
    refine Walk.seq_sound (LocalWord.writeback_sound _ _) ?_
    refine walkLWithGetWarp_rec ctx p.signals (checkWithGetWarp ctx layout p) lib
      (fun W _ => W.Sound ctx)
      (fun s after _ => Walk.leaf_sound (checkWithGetWarp_memory ctx layout p _) _)
      (fun e _ => Walk.fail_sound _ e)
      (fun s _ _ hK => Walk.seq_sound (stmtFx_sound_lib ctx hk ha s) hK)
      (fun c _ _ _ _ k hb hv hP => ?_)
      (fun _ _ _ l i _ _ hK hB => Walk.cond_sound (fun f σ h => dynPlan_congr l i f σ h)
        (dynKWithGetWarp_sound (fun r f σ => checkWithGetWarp_memory ctx layout p r f σ) hK hB))
      (Walk.leaf_sound (checkWithGetWarp_memory ctx layout p _) _) p.todo [] _
      (Walk.leaf_sound (checkWithGetWarp_memory ctx layout p _) _)
    refine Walk.cond_sound
      (fun f σ h => ⟨(Expr.eval_congr f σ c h).2, (Expr.eval_congr f σ c h).1⟩) fun v => ?_
    by_cases hv' : ∃ b : Bool, v = .boolean b
    · obtain ⟨b, rfl⟩ := hv'
      rw [hb]; exact hP b
    · rw [hv v fun b h => hv' ⟨b, h⟩]
      exact Walk.fail_sound _ _

theorem programWithGetWarp_sound_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (pc : Except String Cursor)
    (hs : ∀ p, pc = .ok p → Expr.Scoped ctx.agent p.names) :
    ((programWithGetWarp ctx layout lib).segment pc).FootprintSound := by
  cases pc with
  | error _ => constructor <;> simp [programWithGetWarp]
  | ok p => exact (walkWithGetWarp_sound_lib hk ha layout p).fx.segment _ (hs p rfl)

private theorem dynKWithGetWarp_cut {ctx : Worker}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Cursor} {i : Name} {B : List Statement} {Wb : Walk} {after : List Statement} {K : Walk}
    (hK : ∀ f g r, K.run f = .ok (g, r) →
      (∃ e, cutInWithGetWarp ctx layout (Nested.resume p r) g = .ok e) ∧
        ∀ s ss, r = s :: ss → stopWithGetWarp p.signals s = Bool.true) :
    ∀ vs, (∀ v ∈ vs, v + 1 < 2^31) → ∀ f g r,
      (dynKWithGetWarp ctx p.signals (checkWithGetWarp ctx layout p) i B Wb after K vs).run f = .ok (g, r) →
      (∃ e, cutInWithGetWarp ctx layout (Nested.resume p r) g = .ok e) ∧
        ∀ s ss, r = s :: ss → stopWithGetWarp p.signals s = Bool.true
  | [], _, f, g, r, h => hK f g r h
  | v :: vs, hv, f, g, r, h => by
    obtain ⟨⟨g₁, r₁⟩, -, h⟩ := Expr.bind_ok h
    cases r₁ with
    | nil =>
      exact dynKWithGetWarp_cut hK vs (fun w hw => hv w (by simp [hw])) { f with memory := g₁.memory } g r h
    | cons t S =>
      simp only [iterContWithGetWarp] at h
      split at h
      · rename_i hc
        simp only [Bool.or_eq_true, Bool.and_eq_true] at hc
        obtain ⟨B', hB', h⟩ := Expr.bind_ok h
        obtain ⟨⟨u, hu⟩, rfl, rfl⟩ := leaf_ok_gw h
        obtain ⟨e, he, -⟩ := Walk.map_ok hu
        obtain ⟨Rb, g', rfl, hR, -⟩ := scopeStop_spec hB'
        refine ⟨⟨e, he⟩, fun s' ss h => ?_⟩
        cases h
        rcases hc with ⟨hts, hre⟩ | htn
        · simp [stopWithGetWarp, unitWithGetWarp_stop (hv v (by simp)) hR hts hre]
        · simp [stopWithGetWarp, unitWithGetWarp_stop_nested (hv v (by simp)) hR htn]
      · cases h

theorem walkWithGetWarp_cut {ctx : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Cursor} {f g : Expr.Frame} {r : List Statement}
    (h : (walkWithGetWarp ctx layout p lib).run f = .ok (g, r)) :
    (∃ e, cutInWithGetWarp ctx layout (Nested.resume p r) g = .ok e) ∧
      ∀ s ss, r = s :: ss → stopWithGetWarp p.signals s = Bool.true := by
  cases hb : Macro.anyNestedList (Cursor.siteWithGetWarp p.signals) p.codeWithGetWarp
  · rw [walkWithGetWarp_flat hb] at h
    obtain ⟨g₀, hrun, hg⟩ := Walk.map_ok h
    have hg' : (g₀, p.restWithGetWarp) = (g, r) := hg
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj hg'
    obtain ⟨-, e, he⟩ := checkedWithGetWarp_ok hrun
    exact ⟨⟨e, by rw [cutInWithGetWarp_rest]; exact he⟩,
      fun s ss h => by simp [stopWithGetWarp, restWithGetWarp_head h]⟩
  · rw [walkWithGetWarp_nested hb] at h
    have key := walkLWithGetWarp_rec ctx p.signals (checkWithGetWarp ctx layout p) lib
      (fun W _ => ∀ f g r, W.run f = .ok (g, r) →
        (∃ e, cutInWithGetWarp ctx layout (Nested.resume p r) g = .ok e) ∧
          ∀ s ss, r = s :: ss → stopWithGetWarp p.signals s = Bool.true)
      (fun s' after hs f g r h => by
        obtain ⟨⟨u, hu⟩, rfl, rfl⟩ := leaf_ok_gw h
        obtain ⟨e, he, -⟩ := Walk.map_ok hu
        exact ⟨⟨e, he⟩, fun s ss h => by cases h; exact hs⟩)
      (fun _ _ _ _ _ h => by cases h)
      (fun _ _ _ hK f g r h => by
        obtain ⟨g₁, -, h⟩ := Expr.bind_ok h
        exact hK g₁ g r h)
      (fun c yes no after K k hb hv hP f g r h => by
        obtain ⟨b, -, h⟩ := cond_ok_gw hv h
        rw [hb] at h; exact hP b f g r h)
      (fun s after K l i B hd hK _ f g r h => by
        obtain ⟨vs, hvs, h⟩ := Expr.bind_ok h
        exact dynKWithGetWarp_cut hK vs (dynPlan_ok hvs).2.2 f g r h)
      (fun f g r h => by
        obtain ⟨⟨u, hu⟩, rfl, rfl⟩ := leaf_ok_gw h
        obtain ⟨e, he, -⟩ := Walk.map_ok hu
        exact ⟨⟨e, he⟩, fun s ss h => by cases h⟩)
      p.todo [] (.leaf (checkWithGetWarp ctx layout p []) [])
      (fun f g r h => by
        obtain ⟨⟨u, hu⟩, rfl, rfl⟩ := leaf_ok_gw h
        obtain ⟨e, he, -⟩ := Walk.map_ok hu
        exact ⟨⟨e, he⟩, fun s ss h => by cases h⟩)
    obtain ⟨g₁, -, h⟩ := Expr.bind_ok h
    exact key g₁ g r h

theorem programWithGetWarp_run {ctx : Worker} {lib : Ops.Library}
    {layout : Addr → Option Frontend.SignalRegion.Reading}
    {pc : Except String Cursor} {σ τ : DistState}
    (h : ((programWithGetWarp ctx layout lib).segment pc).run σ = some τ) :
    ∃ p f r, pc = .ok p ∧ (walkWithGetWarp ctx layout p lib).run (p.frame σ) = .ok (f, r) ∧
      f.memory = τ ∧
      cutInWithGetWarp ctx layout (Nested.resume p r) f = .ok ((programWithGetWarp ctx layout lib).next pc σ) := by
  cases pc with
  | error _ => cases h
  | ok p =>
    change (Prod.fst <$> (walkWithGetWarp ctx layout p lib).run (p.frame σ)).toOption.map (·.memory) =
      some τ at h
    cases hw : (walkWithGetWarp ctx layout p lib).run (p.frame σ) with
    | error => rw [hw] at h; cases h
    | ok fr =>
      obtain ⟨f, r⟩ := fr
      rw [hw] at h
      have hm : f.memory = τ := Option.some.inj h
      obtain ⟨⟨e, he⟩, -⟩ := walkWithGetWarp_cut hw
      refine ⟨p, f, r, rfl, hw, hm, ?_⟩
      show _ = Except.ok (((walkWithGetWarp ctx layout p lib).run (p.frame σ) >>= fun fr =>
        cutInWithGetWarp ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish)
      rw [hw]
      show _ = Except.ok ((cutInWithGetWarp ctx layout (Nested.resume p r) f).toOption.getD .finish)
      rw [he]; rfl

theorem nextWithGetWarp_determine_lib {ctx : Worker} {lib : Ops.Library}
    (hk : ContractsSoundAt ctx lib) (ha : AllocsScoped ctx)
    {layout : Addr → Option Frontend.SignalRegion.Reading} {p : Cursor} {σ τ : DistState}
    {f : Expr.Frame} {r : List Statement}
    (hag : DistState.AgreesOn ((walkWithGetWarp ctx layout p lib).reads (p.frame σ)) σ τ)
    (hl : DistState.SameLocal ctx.agent σ τ)
    (h : (walkWithGetWarp ctx layout p lib).run (p.frame σ) = .ok (f, r)) :
    (programWithGetWarp ctx layout lib).next (.ok p) τ =
      (programWithGetWarp ctx layout lib).next (.ok p) σ := by
  have hs := walkWithGetWarp_sound_lib hk ha layout p
  obtain ⟨g', hg'⟩ := hs.rest (p.frame σ) τ hag hl f r h
  obtain ⟨-, -, hd⟩ := hs.fx.determine (p.frame σ) τ hag hl
  obtain ⟨υ, hυ, -⟩ := hd f (by show Prod.fst <$> _ = _; rw [h]; rfl)
  have hτ : (walkWithGetWarp ctx layout p lib).run (p.frame τ) = .ok (g', r) := hg'
  change Prod.fst <$> (walkWithGetWarp ctx layout p lib).run (p.frame τ) = _ at hυ
  rw [hτ] at hυ
  have hg : g' = { f with memory := υ } := Except.ok.inj hυ
  show ((walkWithGetWarp ctx layout p lib).run (p.frame τ) >>= fun fr =>
      cutInWithGetWarp ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish =
    ((walkWithGetWarp ctx layout p lib).run (p.frame σ) >>= fun fr =>
      cutInWithGetWarp ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish
  rw [hτ, h, hg]
  show (cutInWithGetWarp ctx layout (Nested.resume p r) { f with memory := υ }).toOption.getD .finish =
    (cutInWithGetWarp ctx layout (Nested.resume p r) f).toOption.getD .finish
  rw [cutInWithGetWarp_memory]

theorem threadLaunchLibWithGetWarp_program {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {lib : ScaleArgs → Ops.Library} {a : ScaleArgs}
    (h : threads a.threadAgent = some a) :
    (threadLaunchLibWithGetWarp env σ threads body signals floats lib).program a.threadAgent =
      programWithGetWarp a.worker a.signalRegion (lib a) := by
  simp only [threadLaunchLibWithGetWarp, h, if_true]

theorem threadLaunchLibWithGetWarp_footprints {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {lib : ScaleArgs → Ops.Library} (actor : Agent)
    (pc : Except String Cursor)
    (hk : ∀ a, threads actor = some a → ContractsSoundAt a.worker (lib a))
    (hs : ∀ a p, threads actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((threadLaunchLibWithGetWarp env σ threads body signals floats lib).program actor).segment
      pc).FootprintSound := by
  simp only [threadLaunchLibWithGetWarp]
  cases h : threads actor with
  | none => constructor <;> simp [blockedGetWarp]
  | some a =>
    simp only
    split
    · rename_i he; subst he
      exact programWithGetWarp_sound_lib (hk a h) (thread_allocsScoped _ _ _) a.signalRegion pc
        fun p hp => hs a p h hp
    · constructor <;> simp [blockedGetWarp]

theorem threadLaunchWithGetWarp_footprints {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} (actor : Agent) (pc : Except String Cursor)
    (hs : ∀ a p, threads actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((threadLaunchWithGetWarp env σ threads body signals floats).program actor).segment
      pc).FootprintSound := by
  simp only [threadLaunchWithGetWarp]
  cases h : threads actor with
  | none => constructor <;> simp [blockedGetWarp]
  | some a =>
    simp only
    split
    · rename_i he; subst he
      exact programWithGetWarp_sound_lib (contractsSoundAt_libraryAt a.worker)
        (thread_allocsScoped _ _ _) a.signalRegion pc fun p hp => hs a p h hp
    · constructor <;> simp [blockedGetWarp]

end Unroll

namespace Nested

theorem threadLaunchAtWithGetWarp_program {plan : Ops.FillPlan}
    {env : Dist.Launch Unit} {σ : DistState} {threads : Agent → Option ScaleArgs}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats} {a : ScaleArgs}
    (h : threads a.threadAgent = some a) :
    (threadLaunchAtWithGetWarp plan env σ threads body signals floats).program a.threadAgent =
      Unroll.programWithGetWarp a.worker a.signalRegion
        (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan) :=
  Unroll.threadLaunchLibWithGetWarp_program (env := env) (σ := σ) (body := body) (signals := signals)
    (floats := floats) h

theorem threadLaunchAtWithGetWarp_footprints {plan : Ops.FillPlan}
    {env : Dist.Launch Unit} {σ : DistState} {threads : Agent → Option ScaleArgs}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats}
    (actor : Agent) (pc : Except String Cursor)
    (hs : ∀ a p, threads actor = some a → pc = .ok p → Expr.Scoped a.threadAgent p.names) :
    (((threadLaunchAtWithGetWarp plan env σ threads body signals floats).program actor).segment
      pc).FootprintSound :=
  Unroll.threadLaunchLibWithGetWarp_footprints (env := env) (σ := σ) (body := body)
    (signals := signals) (floats := floats) actor pc
    (fun a _ => contractsSoundAt_threadLibraryAt a.worker plan) hs

end Nested

/-! ## Part 4: Agreement with Frozen `Cursor`, `Nested`, and `Unroll` When No `T.get_warp` Occurs -/

namespace GetWarpCut

mutual
/-- Proposition stating that `s` contains no `T.get_warp` invocation anywhere inside it. -/
def noGetWarpStmt : Statement → Prop
  | .invoke fn _ => fn ≠ `T.get_warp
  | .branch _ yes no => noGetWarpList yes ∧ noGetWarpList no
  | .loop _ _ _ body => noGetWarpList body
  | .whileLoop _ body => noGetWarpList body
  | .role _ body => noGetWarpList body
  | .kernel _ _ body => noGetWarpList body
  | _ => True

/-- Proposition stating that `ss` contains no `T.get_warp` invocation anywhere inside it. -/
def noGetWarpList : List Statement → Prop
  | [] => True
  | s :: ss => noGetWarpStmt s ∧ noGetWarpList ss
end

theorem noGetWarpList_append : ∀ {xs ys : List Statement},
    noGetWarpList (xs ++ ys) ↔ noGetWarpList xs ∧ noGetWarpList ys
  | [], _ => by simp [noGetWarpList]
  | _ :: xs, ys => by
    simp only [List.cons_append, noGetWarpList, noGetWarpList_append (xs := xs) (ys := ys),
      and_assoc]

theorem noGetWarpList_takeWhile (p : Statement → Bool) :
    ∀ {l : List Statement}, noGetWarpList l → noGetWarpList (l.takeWhile p)
  | [], _ => trivial
  | s :: ss, ⟨hs, hss⟩ => by
    cases hp : p s
    · simp [List.takeWhile, hp, noGetWarpList]
    · simp [List.takeWhile, hp, noGetWarpList, hs, noGetWarpList_takeWhile p hss]

theorem noGetWarpList_dropWhile (p : Statement → Bool) :
    ∀ {l : List Statement}, noGetWarpList l → noGetWarpList (l.dropWhile p)
  | [], _ => trivial
  | s :: ss, ⟨hs, hss⟩ => by
    cases hp : p s
    · simp [List.dropWhile, hp, noGetWarpList, hs, hss]
    · simp [List.dropWhile, hp, noGetWarpList_dropWhile p hss]

theorem noGetWarpStmt_of_replayable {s : Statement} (h : Unroll.replayable s = Bool.true) :
    noGetWarpStmt s := by
  cases s <;> simp [Unroll.replayable, noGetWarpStmt] at h ⊢

theorem noGetWarpList_of_all_replayable :
    ∀ {l : List Statement}, l.all Unroll.replayable = Bool.true → noGetWarpList l
  | [], _ => trivial
  | s :: ss, h => by
    simp only [List.all_cons, Bool.and_eq_true] at h
    exact ⟨noGetWarpStmt_of_replayable h.1, noGetWarpList_of_all_replayable h.2⟩

theorem noGetWarpStmt_unit {i : Name} {v : Nat} {B : List Statement} (h : noGetWarpList B) :
    noGetWarpStmt (Unroll.unit i v B) := h

theorem noGetWarpList_units {i : Name} {B : List Statement} (h : noGetWarpList B) :
    ∀ vs : List Nat, noGetWarpList (Unroll.units i B vs)
  | [] => trivial
  | _ :: vs => ⟨h, noGetWarpList_units h vs⟩

private theorem noGetWarpStmt_ne_getWarp {s : Statement} (h : noGetWarpStmt s) :
    ∀ args, s ≠ .invoke `T.get_warp args := by
  intro args heq
  subst heq
  exact h rfl

end GetWarpCut

namespace Cursor

theorem siteWithGetWarp_eq_site_of_noGetWarp (signals : List Name) {s : Statement}
    (h : GetWarpCut.noGetWarpStmt s) :
    siteWithGetWarp signals s = site signals s :=
  siteWithGetWarp_other signals s (GetWarpCut.noGetWarpStmt_ne_getWarp h)

mutual
theorem anyNested_siteWithGetWarp_eq_of_noGetWarp (signals : List Name) :
    ∀ s : Statement, GetWarpCut.noGetWarpStmt s →
      Macro.anyNested (siteWithGetWarp signals) s = Macro.anyNested (site signals) s
  | .branch c yes no, ⟨hy, hn⟩ => by
    simp [Macro.anyNested, siteWithGetWarp_eq_site_of_noGetWarp signals (s := .branch c yes no) ⟨hy, hn⟩,
      anyNestedList_siteWithGetWarp_eq_of_noGetWarp signals yes hy,
      anyNestedList_siteWithGetWarp_eq_of_noGetWarp signals no hn]
  | .loop bs it args body, hb => by
    simp [Macro.anyNested, siteWithGetWarp_eq_site_of_noGetWarp signals (s := .loop bs it args body) hb,
      anyNestedList_siteWithGetWarp_eq_of_noGetWarp signals body hb]
  | .whileLoop c body, hb => by
    simp [Macro.anyNested, siteWithGetWarp_eq_site_of_noGetWarp signals (s := .whileLoop c body) hb,
      anyNestedList_siteWithGetWarp_eq_of_noGetWarp signals body hb]
  | .role n body, hb => by
    simp [Macro.anyNested, siteWithGetWarp_eq_site_of_noGetWarp signals (s := .role n body) hb,
      anyNestedList_siteWithGetWarp_eq_of_noGetWarp signals body hb]
  | .kernel g bs body, hb => by
    simp [Macro.anyNested, siteWithGetWarp_eq_site_of_noGetWarp signals (s := .kernel g bs body) hb,
      anyNestedList_siteWithGetWarp_eq_of_noGetWarp signals body hb]
  | .assign a b, h | .annotate a b c, h | .update a b c, h | .invoke a b, h
  | .ret a, h | .assertStatic a b, h | .breakLoop, h | .continueLoop, h => by
    simp [Macro.anyNested, siteWithGetWarp_eq_site_of_noGetWarp signals h]

theorem anyNestedList_siteWithGetWarp_eq_of_noGetWarp (signals : List Name) :
    ∀ ss : List Statement, GetWarpCut.noGetWarpList ss →
      Macro.anyNestedList (siteWithGetWarp signals) ss = Macro.anyNestedList (site signals) ss
  | [], _ => rfl
  | s :: ss, ⟨hs, hss⟩ => by
    simp [Macro.anyNestedList, anyNested_siteWithGetWarp_eq_of_noGetWarp signals s hs,
      anyNestedList_siteWithGetWarp_eq_of_noGetWarp signals ss hss]
end

private theorem takeWhile_siteWithGetWarp_eq (signals : List Name) :
    ∀ ss : List Statement, GetWarpCut.noGetWarpList ss →
      ss.takeWhile (fun s => !siteWithGetWarp signals s) =
        ss.takeWhile (fun s => !site signals s)
  | [], _ => rfl
  | s :: ss, ⟨hs, hss⟩ => by
    rw [List.takeWhile, List.takeWhile, siteWithGetWarp_eq_site_of_noGetWarp signals hs]
    cases site signals s <;> simp [takeWhile_siteWithGetWarp_eq signals ss hss]

private theorem dropWhile_siteWithGetWarp_eq (signals : List Name) :
    ∀ ss : List Statement, GetWarpCut.noGetWarpList ss →
      ss.dropWhile (fun s => !siteWithGetWarp signals s) =
        ss.dropWhile (fun s => !site signals s)
  | [], _ => rfl
  | s :: ss, ⟨hs, hss⟩ => by
    rw [List.dropWhile, List.dropWhile, siteWithGetWarp_eq_site_of_noGetWarp signals hs]
    cases site signals s <;> simp [dropWhile_siteWithGetWarp_eq signals ss hss]

theorem codeWithGetWarp_eq_code_of_noGetWarp {p : Cursor}
    (h : GetWarpCut.noGetWarpList p.todo) : p.codeWithGetWarp = p.code :=
  takeWhile_siteWithGetWarp_eq p.signals p.todo h

theorem restWithGetWarp_eq_rest_of_noGetWarp {p : Cursor}
    (h : GetWarpCut.noGetWarpList p.todo) : p.restWithGetWarp = p.rest :=
  dropWhile_siteWithGetWarp_eq p.signals p.todo h

theorem localPrefixWithGetWarp_eq_of_noGetWarp {p : Cursor}
    (h : GetWarpCut.noGetWarpList p.todo) : p.localPrefixWithGetWarp = p.localPrefix := by
  unfold localPrefixWithGetWarp localPrefix
  rw [codeWithGetWarp_eq_code_of_noGetWarp h]
  have hcode : GetWarpCut.noGetWarpList p.code := GetWarpCut.noGetWarpList_takeWhile _ h
  rw [anyNestedList_siteWithGetWarp_eq_of_noGetWarp p.signals p.code hcode]

theorem effectWithGetWarp_eq_effect_of_noGetWarp (ctx : Worker) {p : Cursor} (lib : Ops.Library)
    (h : GetWarpCut.noGetWarpList p.todo) : p.effectWithGetWarp ctx lib = p.effect ctx lib := by
  unfold effectWithGetWarp effect
  rw [localPrefixWithGetWarp_eq_of_noGetWarp h]
  rfl

theorem cutAfterWithGetWarp_eq_cutAfter_of_noGetWarp (ctx : Worker) {p : Cursor}
    (layout : Addr → Option Frontend.SignalRegion.Reading) (f : Expr.Frame)
    (h : GetWarpCut.noGetWarpList p.todo) :
    p.cutAfterWithGetWarp ctx layout f = p.cutAfter ctx layout f := by
  unfold cutAfterWithGetWarp cutAfter
  rw [restWithGetWarp_eq_rest_of_noGetWarp h]
  cases p.terminal with
  | some resolve =>
    cases p.rest <;> rfl
  | none =>
    cases hrest : p.rest with
    | nil => rfl
    | cons s ss =>
      have hnr : GetWarpCut.noGetWarpList (s :: ss) := by
        rw [← hrest]; exact GetWarpCut.noGetWarpList_dropWhile _ h
      exact resolveCutWithGetWarp_other _ s ctx.agent layout
        (GetWarpCut.noGetWarpStmt_ne_getWarp hnr.1)

theorem checkedEffectWithGetWarp_eq_checkedEffect_of_noGetWarp (ctx : Worker) {p : Cursor}
    (layout : Addr → Option Frontend.SignalRegion.Reading) (lib : Ops.Library)
    (h : GetWarpCut.noGetWarpList p.todo) :
    p.checkedEffectWithGetWarp ctx layout lib = p.checkedEffect ctx layout lib := by
  unfold checkedEffectWithGetWarp checkedEffect
  rw [effectWithGetWarp_eq_effect_of_noGetWarp ctx lib h]
  have hcut : p.cutAfterWithGetWarp ctx layout = p.cutAfter ctx layout :=
    funext fun f => cutAfterWithGetWarp_eq_cutAfter_of_noGetWarp ctx layout f h
  rw [hcut]

/-- **Agreement with frozen `Cursor.program`.** On any cursor containing no `T.get_warp`,
`Cursor.programWithGetWarp` has the exact same `segment` and `next` as frozen `Cursor.program`. -/
theorem programWithGetWarp_eq_program_of_noGetWarp (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (lib : Ops.Library)
    {p : Cursor} (h : GetWarpCut.noGetWarpList p.todo) :
    (programWithGetWarp ctx layout lib).segment (.ok p) = (program ctx layout lib).segment (.ok p) ∧
    ∀ σ, (programWithGetWarp ctx layout lib).next (.ok p) σ = (program ctx layout lib).next (.ok p) σ := by
  constructor
  · simp [programWithGetWarp, program, checkedEffectWithGetWarp_eq_checkedEffect_of_noGetWarp ctx layout lib h]
  · intro σ
    simp only [programWithGetWarp, program, effectWithGetWarp_eq_effect_of_noGetWarp ctx lib h,
      Cursor.after, bind, Except.bind]
    cases (p.effect ctx lib).run (p.frame σ) with
    | error _ => rfl
    | ok f =>
      simp only [cutAfterWithGetWarp_eq_cutAfter_of_noGetWarp ctx layout f h]

end Cursor

namespace Nested

private theorem checkWithGetWarp_eq_of_noGetWarp (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) {r : List Statement} (hr : GetWarpCut.noGetWarpList r) :
    checkWithGetWarp ctx layout p r = check ctx layout p r := by
  funext f
  unfold checkWithGetWarp check
  rw [Cursor.cutAfterWithGetWarp_eq_cutAfter_of_noGetWarp ctx layout f hr]

private theorem walkLWithGetWarp_eq_walkL_of_noGetWarp (ctx : Worker) (signals : List Name)
    (chk₁ chk₂ : List Statement → Expr.Frame → Except String Unit) (lib : Ops.Library)
    (hchk : ∀ r, GetWarpCut.noGetWarpList r → chk₁ r = chk₂ r) :
    ∀ l after K₁ K₂, GetWarpCut.noGetWarpList l → GetWarpCut.noGetWarpList after →
      K₁ = K₂ →
      walkLWithGetWarp ctx signals chk₁ l after K₁ lib = walkL ctx signals chk₂ l after K₂ lib := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
  intro after K₁ K₂ hl ha hK
  cases l with
  | nil => exact hK
  | cons s ss =>
    obtain ⟨hs, hss⟩ := hl
    have hrest : GetWarpCut.noGetWarpList (ss ++ after) :=
      GetWarpCut.noGetWarpList_append.mpr ⟨hss, ha⟩
    have htail : walkLWithGetWarp ctx signals chk₁ ss after K₁ lib =
        walkL ctx signals chk₂ ss after K₂ lib :=
      ih (sizeOf ss) (by subst hn; simp only [List.cons.sizeOf_spec]; omega) ss rfl after K₁ K₂ hss ha hK
    show walkSWithGetWarp ctx signals chk₁ s (ss ++ after)
        (walkLWithGetWarp ctx signals chk₁ ss after K₁ lib) lib =
      walkS ctx signals chk₂ s (ss ++ after)
        (walkL ctx signals chk₂ ss after K₂ lib) lib
    cases s
    case branch c yes no =>
      obtain ⟨hy, hno⟩ := hs
      have hsbr : GetWarpCut.noGetWarpStmt (.branch c yes no) := ⟨hy, hno⟩
      simp only [walkSWithGetWarp, walkS,
        Cursor.siteWithGetWarp_eq_site_of_noGetWarp signals hsbr,
        Cursor.anyNestedList_siteWithGetWarp_eq_of_noGetWarp signals yes hy,
        Cursor.anyNestedList_siteWithGetWarp_eq_of_noGetWarp signals no hno]
      split
      · rw [hchk (.branch c yes no :: (ss ++ after)) ⟨hsbr, hrest⟩]
      · split
        · congr 1
          funext v
          cases v with
          | boolean b =>
            cases b
            · exact ih (sizeOf no)
                (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
                no rfl (ss ++ after) _ _ hno hrest htail
            · exact ih (sizeOf yes)
                (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
                yes rfl (ss ++ after) _ _ hy hrest htail
          | _ => rfl
        · rw [htail]
    all_goals
      simp only [walkSWithGetWarp, walkS, plainWithGetWarp, plain,
        Cursor.siteWithGetWarp_eq_site_of_noGetWarp signals hs,
        Cursor.anyNested_siteWithGetWarp_eq_of_noGetWarp signals _ hs]
      split
      · rw [hchk (_ :: (ss ++ after)) ⟨hs, hrest⟩]
      · split
        · rfl
        · rw [htail]

private theorem walkL_noGetWarp_res (ctx : Worker) (signals : List Name)
    (chk : List Statement → Expr.Frame → Except String Unit) (lib : Ops.Library) :
    ∀ l after K, GetWarpCut.noGetWarpList l → GetWarpCut.noGetWarpList after →
      (∀ f g r, K.run f = .ok (g, r) → GetWarpCut.noGetWarpList r) →
      ∀ f g r, (walkL ctx signals chk l after K lib).run f = .ok (g, r) →
        GetWarpCut.noGetWarpList r := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
  intro after K hl ha hK f g r hrun
  cases l with
  | nil => exact hK f g r hrun
  | cons s ss =>
    obtain ⟨hs, hss⟩ := hl
    have hrest : GetWarpCut.noGetWarpList (ss ++ after) :=
      GetWarpCut.noGetWarpList_append.mpr ⟨hss, ha⟩
    have htail : ∀ f g r, (walkL ctx signals chk ss after K lib).run f = .ok (g, r) →
        GetWarpCut.noGetWarpList r :=
      ih (sizeOf ss) (by subst hn; simp only [List.cons.sizeOf_spec]; omega) ss rfl after K hss ha hK
    show GetWarpCut.noGetWarpList r
    cases s
    case branch c yes no =>
      obtain ⟨hy, hno⟩ := hs
      simp only [walkL, walkS] at hrun
      split at hrun
      · obtain ⟨-, -, rfl⟩ := leaf_ok_gw hrun
        exact ⟨⟨hy, hno⟩, hrest⟩
      · split at hrun
        · obtain ⟨b, -, hb⟩ := cond_ok_gw (fun v hv => by
            cases v with
            | boolean b => exact absurd rfl (hv b)
            | _ => rfl) hrun
          cases b
          · exact ih (sizeOf no)
              (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
              no rfl (ss ++ after) _ hno hrest htail f g r hb
          · exact ih (sizeOf yes)
              (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
              yes rfl (ss ++ after) _ hy hrest htail f g r hb
        · obtain ⟨g₁, -, hrun⟩ := Expr.bind_ok hrun
          exact htail g₁ g r hrun
    all_goals
      simp only [walkL, walkS, plain] at hrun
      split at hrun
      · obtain ⟨-, -, rfl⟩ := leaf_ok_gw hrun
        exact ⟨hs, hrest⟩
      · split at hrun
        · cases hrun
        · obtain ⟨g₁, -, hrun⟩ := Expr.bind_ok hrun
          exact htail g₁ g r hrun

theorem walkWithGetWarp_eq_walk_of_noGetWarp (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (lib : Ops.Library)
    {p : Cursor} (h : GetWarpCut.noGetWarpList p.todo) :
    walkWithGetWarp ctx layout p lib = walk ctx layout p lib := by
  unfold walkWithGetWarp walk
  rw [Cursor.codeWithGetWarp_eq_code_of_noGetWarp h]
  have hcode : GetWarpCut.noGetWarpList p.code := GetWarpCut.noGetWarpList_takeWhile _ h
  rw [Cursor.anyNestedList_siteWithGetWarp_eq_of_noGetWarp p.signals p.code hcode]
  split
  · congr 1
    exact walkLWithGetWarp_eq_walkL_of_noGetWarp ctx p.signals
      (checkWithGetWarp ctx layout p) (check ctx layout p) lib
      (fun r hr => checkWithGetWarp_eq_of_noGetWarp ctx layout p hr)
      p.todo [] _ _ h trivial (by rw [checkWithGetWarp_eq_of_noGetWarp ctx layout p (r := []) trivial])
  · unfold flatWithGetWarp flat
    rw [Cursor.restWithGetWarp_eq_rest_of_noGetWarp h,
      Cursor.checkedEffectWithGetWarp_eq_checkedEffect_of_noGetWarp ctx layout lib h]

/-- **Agreement with frozen `Nested.program`.** On any cursor containing no `T.get_warp`,
`Nested.programWithGetWarp` has the exact same `segment` and `next` as frozen `Nested.program`. -/
theorem programWithGetWarp_eq_program_of_noGetWarp (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (lib : Ops.Library)
    {p : Cursor} (h : GetWarpCut.noGetWarpList p.todo) :
    (programWithGetWarp ctx layout lib).segment (.ok p) = (program ctx layout lib).segment (.ok p) ∧
    ∀ σ, (programWithGetWarp ctx layout lib).next (.ok p) σ = (program ctx layout lib).next (.ok p) σ := by
  have hw := walkWithGetWarp_eq_walk_of_noGetWarp ctx layout lib h
  constructor
  · simp [programWithGetWarp, program, hw]
  · intro σ
    simp only [programWithGetWarp, program, hw, bind, Except.bind]
    cases hrun : (walk ctx layout p lib).run (p.frame σ) with
    | error _ => rfl
    | ok fr =>
      obtain ⟨f, r⟩ := fr
      have hr : GetWarpCut.noGetWarpList r := by
        unfold walk at hrun
        split at hrun
        · obtain ⟨g₁, -, hrun⟩ := Expr.bind_ok hrun
          exact walkL_noGetWarp_res ctx p.signals (check ctx layout p) lib p.todo [] _ h trivial
            (fun _ _ _ hl => by obtain ⟨-, -, rfl⟩ := leaf_ok_gw hl; trivial) g₁ f r hrun
        · obtain ⟨g₀, -, hg⟩ := Walk.map_ok hrun
          have hg' : (g₀, p.rest) = (f, r) := hg
          obtain ⟨-, rfl⟩ := Prod.mk.inj hg'
          exact GetWarpCut.noGetWarpList_dropWhile _ h
      show ((resume p r).cutAfterWithGetWarp ctx layout f).toOption.getD .finish =
        ((resume p r).cutAfter ctx layout f).toOption.getD .finish
      rw [Cursor.cutAfterWithGetWarp_eq_cutAfter_of_noGetWarp ctx layout f hr]

end Nested

namespace Unroll

theorem unitHeadWithGetWarp_eq_of_noGetWarp (signals : List Name) :
    ∀ s : Statement, GetWarpCut.noGetWarpStmt s →
      unitHeadWithGetWarp? signals s = unitHead? signals s := by
  intro s
  induction hn : sizeOf s using Nat.strong_induction_on generalizing s with
  | _ n ih =>
  intro hs
  unfold unitHeadWithGetWarp?
  split
  · rename_i i v w body
    rw [unitHead?]
    split
    · rename_i t S hdrop
      have hbody : GetWarpCut.noGetWarpList (t :: S) := by
        rw [← hdrop]; exact GetWarpCut.noGetWarpList_dropWhile _ hs
      have hlt : sizeOf t < n := by
        have hmem : t ∈ body := by
          have h1 : t ∈ body.dropWhile replayable := by rw [hdrop]; simp
          rw [← List.takeWhile_append_dropWhile (p := replayable) (l := body)]
          exact List.mem_append_right _ h1
        have := List.sizeOf_lt_of_mem hmem
        rw [← hn]; simp only [Statement.loop.sizeOf_spec]; omega
      rw [Cursor.siteWithGetWarp_eq_site_of_noGetWarp signals hbody.1,
        ih (sizeOf t) hlt t rfl hbody.1]
      symm
      split
      · rename_i t' S' hdrop'
        rw [hdrop] at hdrop'; cases hdrop'; rfl
      · rename_i hdrop'
        rw [hdrop] at hdrop'; cases hdrop'
    · rename_i hdrop
      symm
      split
      · rename_i t' S' hdrop'
        rw [hdrop] at hdrop'; cases hdrop'
      · rfl
  · rename_i hne
    unfold unitHead?
    split
    · rename_i i v w body
      exact absurd rfl (hne i v w body)
    · rfl

theorem stopWithGetWarp_eq_of_noGetWarp (signals : List Name) {s : Statement}
    (h : GetWarpCut.noGetWarpStmt s) :
    stopWithGetWarp signals s = stop signals s := by
  unfold stopWithGetWarp stop
  rw [Cursor.siteWithGetWarp_eq_site_of_noGetWarp signals h,
    unitHeadWithGetWarp_eq_of_noGetWarp signals s h]

mutual
private theorem anyNested_stopWithGetWarp_eq_of_noGetWarp (signals : List Name) :
    ∀ s : Statement, GetWarpCut.noGetWarpStmt s →
      Macro.anyNested (stopWithGetWarp signals) s = Macro.anyNested (stop signals) s
  | .branch c yes no, ⟨hy, hn⟩ => by
    simp [Macro.anyNested, stopWithGetWarp_eq_of_noGetWarp signals (s := .branch c yes no) ⟨hy, hn⟩,
      anyNestedList_stopWithGetWarp_eq_of_noGetWarp signals yes hy,
      anyNestedList_stopWithGetWarp_eq_of_noGetWarp signals no hn]
  | .loop bs it args body, hb => by
    simp [Macro.anyNested, stopWithGetWarp_eq_of_noGetWarp signals (s := .loop bs it args body) hb,
      anyNestedList_stopWithGetWarp_eq_of_noGetWarp signals body hb]
  | .whileLoop c body, hb => by
    simp [Macro.anyNested, stopWithGetWarp_eq_of_noGetWarp signals (s := .whileLoop c body) hb,
      anyNestedList_stopWithGetWarp_eq_of_noGetWarp signals body hb]
  | .role n body, hb => by
    simp [Macro.anyNested, stopWithGetWarp_eq_of_noGetWarp signals (s := .role n body) hb,
      anyNestedList_stopWithGetWarp_eq_of_noGetWarp signals body hb]
  | .kernel g bs body, hb => by
    simp [Macro.anyNested, stopWithGetWarp_eq_of_noGetWarp signals (s := .kernel g bs body) hb,
      anyNestedList_stopWithGetWarp_eq_of_noGetWarp signals body hb]
  | .assign a b, h | .annotate a b c, h | .update a b c, h | .invoke a b, h
  | .ret a, h | .assertStatic a b, h | .breakLoop, h | .continueLoop, h => by
    simp [Macro.anyNested, stopWithGetWarp_eq_of_noGetWarp signals h]

private theorem anyNestedList_stopWithGetWarp_eq_of_noGetWarp (signals : List Name) :
    ∀ ss : List Statement, GetWarpCut.noGetWarpList ss →
      Macro.anyNestedList (stopWithGetWarp signals) ss = Macro.anyNestedList (stop signals) ss
  | [], _ => rfl
  | s :: ss, ⟨hs, hss⟩ => by
    simp [Macro.anyNestedList, anyNested_stopWithGetWarp_eq_of_noGetWarp signals s hs,
      anyNestedList_stopWithGetWarp_eq_of_noGetWarp signals ss hss]
end

private theorem dynamicCellsWithGetWarp_eq_of_noGetWarp (cells signals : List Name) {s : Statement}
    (h : GetWarpCut.noGetWarpStmt s) :
    dynamicCellsWithGetWarp? cells signals s = dynamicCells? cells signals s := by
  cases s with
  | loop bs it args body =>
    simp only [dynamicCellsWithGetWarp?, dynamicCells?,
      anyNestedList_stopWithGetWarp_eq_of_noGetWarp signals body h]
    rfl
  | _ => rfl

theorem cutInWithGetWarp_eq_of_noGetWarp (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) :
    ∀ (p : Cursor) (f : Expr.Frame), GetWarpCut.noGetWarpList p.todo →
      cutInWithGetWarp ctx layout p f = cutIn ctx layout p f := by
  intro p
  induction hn : sizeOf p.todo using Nat.strong_induction_on generalizing p with
  | _ n ih =>
  intro f hp
  rw [cutInWithGetWarp, cutIn]
  cases hterm : p.terminal with
  | some _ =>
    exact Cursor.cutAfterWithGetWarp_eq_cutAfter_of_noGetWarp ctx layout f hp
  | none =>
    cases htodo : p.todo with
    | nil =>
      exact Cursor.cutAfterWithGetWarp_eq_cutAfter_of_noGetWarp ctx layout f hp
    | cons s ss =>
      have hss : GetWarpCut.noGetWarpList (s :: ss) := by rwa [← htodo]
      dsimp only
      rw [unitHeadWithGetWarp_eq_of_noGetWarp p.signals s hss.1]
      cases hu : unitHead? p.signals s with
      | none =>
        exact Cursor.cutAfterWithGetWarp_eq_cutAfter_of_noGetWarp ctx layout f hp
      | some x =>
        obtain ⟨i, v, Rb, t, S⟩ := x
        have hspec := unitHead_spec hu
        have hbody : GetWarpCut.noGetWarpList (Rb ++ t :: S) := by
          have hs' := hss.1
          rw [hspec.1] at hs'
          exact hs'
        have htS : GetWarpCut.noGetWarpList (t :: S) :=
          (GetWarpCut.noGetWarpList_append.mp hbody).2
        dsimp only
        by_cases hi : f.fixed.contains i = Bool.true
        · simp only [hi, if_true]
        · rw [if_neg hi, if_neg hi]
          cases hrb : (stmtsFx ctx Rb).run (enter f i v) with
          | error _ => rfl
          | ok g =>
            dsimp only
            rw [unitHeadWithGetWarp_eq_of_noGetWarp p.signals t htS.1]
            have hinner :
                (if (unitHead? p.signals t).isSome = Bool.true then
                    cutInWithGetWarp ctx layout (Cursor.start g (t :: S) p.signals) g
                  else (Cursor.start g S p.signals).resolveCutWithGetWarp t ctx.agent layout) =
                (if (unitHead? p.signals t).isSome = Bool.true then
                    cutIn ctx layout (Cursor.start g (t :: S) p.signals) g
                  else (Cursor.start g S p.signals).resolveCut t ctx.agent layout) := by
              split
              · have hlt : sizeOf (Cursor.start g (t :: S) p.signals).todo < n := by
                  have hle := sizeOf_append_right_gw' Rb (t :: S)
                  show sizeOf (t :: S) < n
                  rw [← hn, htodo, hspec.1]
                  have h1 : sizeOf (Rb ++ t :: S) < sizeOf (unit i v (Rb ++ t :: S)) := by
                    unfold unit; simp only [Statement.loop.sizeOf_spec]; omega
                  have h2 : sizeOf (unit i v (Rb ++ t :: S)) < sizeOf (unit i v (Rb ++ t :: S) :: ss) := by
                    simp only [List.cons.sizeOf_spec]; omega
                  omega
                exact ih _ hlt (Cursor.start g (t :: S) p.signals) rfl g htS
              · exact Cursor.resolveCutWithGetWarp_other _ t ctx.agent layout
                  (GetWarpCut.noGetWarpStmt_ne_getWarp htS.1)
            rw [hinner]
            cases (if (unitHead? p.signals t).isSome = Bool.true then
                cutIn ctx layout (Cursor.start g (t :: S) p.signals) g
              else (Cursor.start g S p.signals).resolveCut t ctx.agent layout) with
            | error _ => rfl
            | ok nxt =>
              cases nxt <;> rfl

private theorem checkWithGetWarp_eq_of_noGetWarp (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) {r : List Statement} (hr : GetWarpCut.noGetWarpList r) :
    checkWithGetWarp ctx layout p r = check ctx layout p r := by
  funext f
  unfold checkWithGetWarp check
  rw [cutInWithGetWarp_eq_of_noGetWarp ctx layout (Nested.resume p r) f hr]

private theorem walk_cond_congr {α : Type} {g : Expr.Frame → Except String α}
    {G : Expr.Frame → Set Addr} {k₁ k₂ : α → Walk}
    (hk : ∀ f a, g f = .ok a → k₁ a = k₂ a) :
    Walk.cond g G k₁ = Walk.cond g G k₂ := by
  apply walk_ext_gw
  · intro f
    simp only [Walk.cond, bind, Except.bind]
    cases hg : g f with
    | error _ => rfl
    | ok a => dsimp only; rw [hk f a hg]
  · intro f
    simp only [Walk.cond, Fx.cond]
    cases hg : g f with
    | error _ => rfl
    | ok a => dsimp only; rw [hk f a hg]
  · intro f
    simp only [Walk.cond, Fx.cond]
    cases hg : g f with
    | error _ => rfl
    | ok a => dsimp only; rw [hk f a hg]

private theorem scopeW_congr {i : Name} {v : Nat} {Wb : Walk}
    {k₁ k₂ : Expr.Frame → List Statement → Walk}
    (hk : ∀ f g r, Wb.run (enter f i v) = .ok (g, r) → k₁ g r = k₂ g r) :
    scopeW i v Wb k₁ = scopeW i v Wb k₂ := by
  apply walk_ext_gw
  · intro f
    simp only [scopeW, bind, Except.bind]
    cases hrun : Wb.run (enter f i v) with
    | error _ => rfl
    | ok gr =>
      obtain ⟨g, r⟩ := gr
      dsimp only; rw [hk f g r hrun]
  · intro f
    simp only [scopeW]
    cases hrun : Wb.run (enter f i v) with
    | error _ => rfl
    | ok gr =>
      obtain ⟨g, r⟩ := gr
      dsimp only; rw [hk f g r hrun]
  · intro f
    simp only [scopeW]
    cases hrun : Wb.run (enter f i v) with
    | error _ => rfl
    | ok gr =>
      obtain ⟨g, r⟩ := gr
      dsimp only; rw [hk f g r hrun]

private theorem dynK_noGetWarp_res (ctx : Worker) (signals : List Name)
    (chk : List Statement → Expr.Frame → Except String Unit)
    {i : Name} {B : List Statement} {Wb : Walk} {after : List Statement} {K : Walk}
    (hB : GetWarpCut.noGetWarpList B) (ha : GetWarpCut.noGetWarpList after)
    (hWb : ∀ f g r, Wb.run f = .ok (g, r) → GetWarpCut.noGetWarpList r)
    (hK : ∀ f g r, K.run f = .ok (g, r) → GetWarpCut.noGetWarpList r) :
    ∀ vs f g r, (dynK ctx signals chk i B Wb after K vs).run f = .ok (g, r) →
      GetWarpCut.noGetWarpList r
  | [], f, g, r, h => hK f g r h
  | v :: vs, f, g, r, h => by
    simp only [dynK, scopeW, bind, Except.bind] at h
    cases hrun : Wb.run (enter f i v) with
    | error _ => simp [hrun] at h
    | ok gr =>
      obtain ⟨g₁, r₁⟩ := gr
      simp only [hrun] at h
      cases r₁ with
      | nil => exact dynK_noGetWarp_res ctx signals chk hB ha hWb hK vs _ g r h
      | cons t S =>
        simp only [iterCont] at h
        split at h
        · obtain ⟨B', hB', h⟩ := Expr.bind_ok h
          obtain ⟨-, -, rfl⟩ := leaf_ok_gw h
          obtain ⟨Rb, _, rfl, hRb, -⟩ := scopeStop_spec hB'
          have hr1 : GetWarpCut.noGetWarpList (t :: S) := hWb _ g₁ (t :: S) hrun
          have hRb' : GetWarpCut.noGetWarpList Rb := GetWarpCut.noGetWarpList_of_all_replayable hRb
          exact ⟨GetWarpCut.noGetWarpStmt_unit (GetWarpCut.noGetWarpList_append.mpr ⟨hRb', hr1⟩),
            GetWarpCut.noGetWarpList_append.mpr ⟨GetWarpCut.noGetWarpList_units hB vs, ha⟩⟩
        · cases h

private theorem walkL_noGetWarp_res (ctx : Worker) (signals : List Name)
    (chk : List Statement → Expr.Frame → Except String Unit) (lib : Ops.Library) :
    ∀ l after K, GetWarpCut.noGetWarpList l → GetWarpCut.noGetWarpList after →
      (∀ f g r, K.run f = .ok (g, r) → GetWarpCut.noGetWarpList r) →
      ∀ f g r, (walkL ctx signals chk l after K lib).run f = .ok (g, r) →
        GetWarpCut.noGetWarpList r := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
  intro after K hl ha hK f g r hrun
  cases l with
  | nil => exact hK f g r hrun
  | cons s ss =>
    obtain ⟨hs, hss⟩ := hl
    have hrest : GetWarpCut.noGetWarpList (ss ++ after) :=
      GetWarpCut.noGetWarpList_append.mpr ⟨hss, ha⟩
    have htail : ∀ f g r, (walkL ctx signals chk ss after K lib).run f = .ok (g, r) →
        GetWarpCut.noGetWarpList r :=
      ih (sizeOf ss) (by subst hn; simp only [List.cons.sizeOf_spec]; omega) ss rfl after K hss ha hK
    cases s
    case branch c yes no =>
      obtain ⟨hy, hno⟩ := hs
      simp only [walkL, walkS] at hrun
      split at hrun
      · obtain ⟨-, -, rfl⟩ := leaf_ok_gw hrun
        exact ⟨⟨hy, hno⟩, hrest⟩
      · split at hrun
        · obtain ⟨b, -, hb⟩ := cond_ok_gw (fun v hv => by
            cases v with
            | boolean b => exact absurd rfl (hv b)
            | _ => rfl) hrun
          cases b
          · exact ih (sizeOf no)
              (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
              no rfl (ss ++ after) _ hno hrest htail f g r hb
          · exact ih (sizeOf yes)
              (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
              yes rfl (ss ++ after) _ hy hrest htail f g r hb
        · obtain ⟨g₁, -, hrun⟩ := Expr.bind_ok hrun
          exact htail g₁ g r hrun
    case loop bs it args body =>
      simp only [walkL, walkS, plain] at hrun
      split at hrun
      · obtain ⟨-, -, rfl⟩ := leaf_ok_gw hrun
        exact ⟨hs, hrest⟩
      · split at hrun
        · rename_i l' i' B' hdyn
          have hBeq : B' = body := by
            unfold dynamicCells? at hdyn
            cases hlf : (Statement.loop bs it args body).loopForm with
            | error _ => simp [hlf] at hdyn
            | ok lf =>
              simp only [hlf] at hdyn
              cases hsch : lf.schedule with
              | serial =>
                cases hrgs : lf.ranges with
                | nil => simp [hsch, hrgs] at hdyn
                | cons r rs =>
                  cases rs with
                  | nil =>
                    simp only [hsch, hrgs] at hdyn
                    split at hdyn
                    · cases hdyn; rfl
                    · cases hdyn
                  | cons _ _ => simp [hsch, hrgs] at hdyn
              | _ => simp [hsch] at hdyn
          subst hBeq
          have hWb : ∀ f g r, (walkL ctx signals chk B' [] (.leaf (chk []) []) lib).run f = .ok (g, r) →
              GetWarpCut.noGetWarpList r :=
            ih (sizeOf B') (by subst hn; simp only [List.cons.sizeOf_spec, Statement.loop.sizeOf_spec]; omega)
              B' rfl [] _ hs trivial (fun _ _ _ hl => by obtain ⟨-, -, rfl⟩ := leaf_ok_gw hl; trivial)
          obtain ⟨vs, -, hrun⟩ := Expr.bind_ok hrun
          exact dynK_noGetWarp_res ctx signals chk hs hrest hWb htail vs f g r hrun
        · split at hrun
          · cases hrun
          · obtain ⟨g₁, -, hrun⟩ := Expr.bind_ok hrun
            exact htail g₁ g r hrun
    all_goals
      simp only [walkL, walkS, plain] at hrun
      split at hrun
      · obtain ⟨-, -, rfl⟩ := leaf_ok_gw hrun
        exact ⟨hs, hrest⟩
      · split at hrun
        · rename_i l' i' B' hdyn
          simp [dynamicCells?] at hdyn
        · split at hrun
          · cases hrun
          · obtain ⟨g₁, -, hrun⟩ := Expr.bind_ok hrun
            exact htail g₁ g r hrun

private theorem dynKWithGetWarp_eq_dynK_of_noGetWarp (ctx : Worker) (signals : List Name)
    (chk₁ chk₂ : List Statement → Expr.Frame → Except String Unit)
    (hchk : ∀ r, GetWarpCut.noGetWarpList r → chk₁ r = chk₂ r)
    {i : Name} {B : List Statement} {Wb : Walk} {after : List Statement} {K : Walk}
    (hB : GetWarpCut.noGetWarpList B) (ha : GetWarpCut.noGetWarpList after)
    (hWb : ∀ f g r, Wb.run f = .ok (g, r) → GetWarpCut.noGetWarpList r) :
    ∀ vs, dynKWithGetWarp ctx signals chk₁ i B Wb after K vs =
      dynK ctx signals chk₂ i B Wb after K vs
  | [] => rfl
  | v :: vs => by
    unfold dynKWithGetWarp dynK
    apply scopeW_congr
    intro f g r hrun
    have hr := hWb _ g r hrun
    cases r with
    | nil => exact dynKWithGetWarp_eq_dynK_of_noGetWarp ctx signals chk₁ chk₂ hchk hB ha hWb vs
    | cons t S =>
      simp only [iterContWithGetWarp, iterCont,
        Cursor.siteWithGetWarp_eq_site_of_noGetWarp signals hr.1,
        unitHeadWithGetWarp_eq_of_noGetWarp signals t hr.1]
      split
      · apply walk_cond_congr
        intro h B' hB'
        obtain ⟨Rb, _, rfl, hRb, -⟩ := scopeStop_spec hB'
        have hRb' : GetWarpCut.noGetWarpList Rb := GetWarpCut.noGetWarpList_of_all_replayable hRb
        have hrem : GetWarpCut.noGetWarpList (unit i v (Rb ++ t :: S) :: (units i B vs ++ after)) :=
          ⟨GetWarpCut.noGetWarpStmt_unit (GetWarpCut.noGetWarpList_append.mpr ⟨hRb', hr⟩),
            GetWarpCut.noGetWarpList_append.mpr ⟨GetWarpCut.noGetWarpList_units hB vs, ha⟩⟩
        rw [hchk _ hrem]
      · rfl

private theorem walkLWithGetWarp_eq_walkL_of_noGetWarp (ctx : Worker) (signals : List Name)
    (chk₁ chk₂ : List Statement → Expr.Frame → Except String Unit) (lib : Ops.Library)
    (hchk : ∀ r, GetWarpCut.noGetWarpList r → chk₁ r = chk₂ r) :
    ∀ l after K₁ K₂, GetWarpCut.noGetWarpList l → GetWarpCut.noGetWarpList after →
      K₁ = K₂ →
      walkLWithGetWarp ctx signals chk₁ l after K₁ lib = walkL ctx signals chk₂ l after K₂ lib := by
  intro l
  induction hn : sizeOf l using Nat.strong_induction_on generalizing l with
  | _ n ih =>
  intro after K₁ K₂ hl ha hK
  cases l with
  | nil => exact hK
  | cons s ss =>
    obtain ⟨hs, hss⟩ := hl
    have hrest : GetWarpCut.noGetWarpList (ss ++ after) :=
      GetWarpCut.noGetWarpList_append.mpr ⟨hss, ha⟩
    have htail : walkLWithGetWarp ctx signals chk₁ ss after K₁ lib =
        walkL ctx signals chk₂ ss after K₂ lib :=
      ih (sizeOf ss) (by subst hn; simp only [List.cons.sizeOf_spec]; omega) ss rfl after K₁ K₂ hss ha hK
    show walkSWithGetWarp ctx signals chk₁ s (ss ++ after)
        (walkLWithGetWarp ctx signals chk₁ ss after K₁ lib) lib =
      walkS ctx signals chk₂ s (ss ++ after)
        (walkL ctx signals chk₂ ss after K₂ lib) lib
    cases s
    case branch c yes no =>
      obtain ⟨hy, hno⟩ := hs
      have hsbr : GetWarpCut.noGetWarpStmt (.branch c yes no) := ⟨hy, hno⟩
      simp only [walkSWithGetWarp, walkS,
        stopWithGetWarp_eq_of_noGetWarp signals hsbr,
        anyNestedList_stopWithGetWarp_eq_of_noGetWarp signals yes hy,
        anyNestedList_stopWithGetWarp_eq_of_noGetWarp signals no hno]
      split
      · rw [hchk (.branch c yes no :: (ss ++ after)) ⟨hsbr, hrest⟩]
      · split
        · congr 1
          funext v
          cases v with
          | boolean b =>
            cases b
            · exact ih (sizeOf no)
                (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
                no rfl (ss ++ after) _ _ hno hrest htail
            · exact ih (sizeOf yes)
                (by subst hn; simp only [List.cons.sizeOf_spec, Statement.branch.sizeOf_spec]; omega)
                yes rfl (ss ++ after) _ _ hy hrest htail
          | _ => rfl
        · rw [htail]
    case loop bs it args body =>
      have hd := dynamicCellsWithGetWarp_eq_of_noGetWarp (threadScalarCells ctx.allocs) signals hs
      simp only [walkSWithGetWarp, walkS, plainWithGetWarp, plain,
        stopWithGetWarp_eq_of_noGetWarp signals hs, hd,
        anyNested_stopWithGetWarp_eq_of_noGetWarp signals _ hs]
      split
      · rw [hchk (_ :: (ss ++ after)) ⟨hs, hrest⟩]
      · cases hdyn : dynamicCells? (threadScalarCells ctx.allocs) signals (.loop bs it args body) with
        | none =>
          dsimp only
          split
          · rfl
          · rw [htail]
        | some x =>
          obtain ⟨l', i', B'⟩ := x
          have hBeq : B' = body := by
            unfold dynamicCells? at hdyn
            cases hlf : (Statement.loop bs it args body).loopForm with
            | error _ => simp [hlf] at hdyn
            | ok lf =>
              simp only [hlf] at hdyn
              cases hsch : lf.schedule with
              | serial =>
                cases hrgs : lf.ranges with
                | nil => simp [hsch, hrgs] at hdyn
                | cons r rs =>
                  cases rs with
                  | nil =>
                    simp only [hsch, hrgs] at hdyn
                    split at hdyn
                    · cases hdyn; rfl
                    · cases hdyn
                  | cons _ _ => simp [hsch, hrgs] at hdyn
              | _ => simp [hsch] at hdyn
          subst hBeq
          have hWbEq : walkLWithGetWarp ctx signals chk₁ B' [] (.leaf (chk₁ []) []) lib =
              walkL ctx signals chk₂ B' [] (.leaf (chk₂ []) []) lib :=
            ih (sizeOf B') (by subst hn; simp only [List.cons.sizeOf_spec, Statement.loop.sizeOf_spec]; omega)
              B' rfl [] _ _ hs trivial (by rw [hchk [] trivial])
          dsimp only
          rw [hWbEq, htail]
          congr 1
          funext vs
          exact dynKWithGetWarp_eq_dynK_of_noGetWarp ctx signals chk₁ chk₂ hchk hs hrest
            (walkL_noGetWarp_res ctx signals chk₂ lib B' [] _ hs trivial
              (fun _ _ _ hl => by obtain ⟨-, -, rfl⟩ := leaf_ok_gw hl; trivial)) vs
    all_goals
      simp only [walkSWithGetWarp, walkS, plainWithGetWarp, plain,
        stopWithGetWarp_eq_of_noGetWarp signals hs,
        dynamicCellsWithGetWarp_eq_of_noGetWarp _ signals hs,
        anyNested_stopWithGetWarp_eq_of_noGetWarp signals _ hs]
      split
      · rw [hchk (_ :: (ss ++ after)) ⟨hs, hrest⟩]
      · simp only [dynamicCells?]
        split
        · rfl
        · rw [htail]

theorem walkWithGetWarp_eq_walk_of_noGetWarp (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (lib : Ops.Library)
    {p : Cursor} (h : GetWarpCut.noGetWarpList p.todo) :
    walkWithGetWarp ctx layout p lib = walk ctx layout p lib := by
  unfold walkWithGetWarp walk
  rw [Cursor.codeWithGetWarp_eq_code_of_noGetWarp h]
  have hcode : GetWarpCut.noGetWarpList p.code := GetWarpCut.noGetWarpList_takeWhile _ h
  rw [Cursor.anyNestedList_siteWithGetWarp_eq_of_noGetWarp p.signals p.code hcode]
  split
  · congr 1
    exact walkLWithGetWarp_eq_walkL_of_noGetWarp ctx p.signals
      (checkWithGetWarp ctx layout p) (check ctx layout p) lib
      (fun r hr => checkWithGetWarp_eq_of_noGetWarp ctx layout p hr)
      p.todo [] _ _ h trivial (by rw [checkWithGetWarp_eq_of_noGetWarp ctx layout p (r := []) trivial])
  · unfold Nested.flatWithGetWarp Nested.flat
    rw [Cursor.restWithGetWarp_eq_rest_of_noGetWarp h,
      Cursor.checkedEffectWithGetWarp_eq_checkedEffect_of_noGetWarp ctx layout lib h]

/-- **Agreement with frozen `Unroll.program`.** On any cursor containing no `T.get_warp`,
`Unroll.programWithGetWarp` has the exact same `segment` and `next` as frozen `Unroll.program`. -/
theorem programWithGetWarp_eq_program_of_noGetWarp (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (lib : Ops.Library)
    {p : Cursor} (h : GetWarpCut.noGetWarpList p.todo) :
    (programWithGetWarp ctx layout lib).segment (.ok p) = (program ctx layout lib).segment (.ok p) ∧
    ∀ σ, (programWithGetWarp ctx layout lib).next (.ok p) σ = (program ctx layout lib).next (.ok p) σ := by
  have hw := walkWithGetWarp_eq_walk_of_noGetWarp ctx layout lib h
  constructor
  · simp [programWithGetWarp, program, hw]
  · intro σ
    simp only [programWithGetWarp, program, hw, bind, Except.bind]
    cases hrun : (walk ctx layout p lib).run (p.frame σ) with
    | error _ => rfl
    | ok fr =>
      obtain ⟨f, r⟩ := fr
      have hr : GetWarpCut.noGetWarpList r := by
        unfold walk at hrun
        split at hrun
        · obtain ⟨g₁, -, hrun⟩ := Expr.bind_ok hrun
          exact walkL_noGetWarp_res ctx p.signals (check ctx layout p) lib p.todo [] _ h trivial
            (fun _ _ _ hl => by obtain ⟨-, -, rfl⟩ := leaf_ok_gw hl; trivial) g₁ f r hrun
        · obtain ⟨g₀, -, hg⟩ := Walk.map_ok hrun
          have hg' : (g₀, p.rest) = (f, r) := hg
          obtain ⟨-, rfl⟩ := Prod.mk.inj hg'
          exact GetWarpCut.noGetWarpList_dropWhile _ h
      show (cutInWithGetWarp ctx layout (Nested.resume p r) f).toOption.getD .finish =
        (cutIn ctx layout (Nested.resume p r) f).toOption.getD .finish
      rw [cutInWithGetWarp_eq_of_noGetWarp ctx layout (Nested.resume p r) f hr]

end Unroll

/-! ## Axiom Cleanliness Audit -/

#axiomsClean VeriTile.TileLang.Scale.GetWarpCut.row_args
#axiomsClean VeriTile.TileLang.Scale.GetWarpCut.owner_lt
#axiomsClean VeriTile.TileLang.Scale.GetWarpCut.mem_elems
#axiomsClean VeriTile.TileLang.Scale.GetWarpCut.mem_elems_iff_lane_elem
#axiomsClean VeriTile.TileLang.Scale.GetWarpCut.elems_disjoint
#axiomsClean VeriTile.TileLang.Scale.GetWarpCut.elems_complete
#axiomsClean VeriTile.TileLang.Scale.GetWarpCut.elems_lt
#axiomsClean VeriTile.TileLang.Scale.GetWarpCut.elems_empty_of_ge_chunks
#axiomsClean VeriTile.TileLang.Scale.GetWarpCut.elems_eq_putBlockCut
#axiomsClean VeriTile.TileLang.Scale.GetWarpCut.elems_nonempty_zero
#axiomsClean VeriTile.TileLang.Scale.GetWarpCut.elems_nodup
#axiomsClean VeriTile.TileLang.Scale.GetWarpCut.elems_pairwise_lt
#axiomsClean VeriTile.TileLang.Scale.GetWarpCut.elems_getElem?_eq
#axiomsClean VeriTile.TileLang.Scale.GetWarpCut.step_nil
#axiomsClean VeriTile.TileLang.Scale.GetWarpCut.step_out_of_range
#axiomsClean VeriTile.TileLang.Scale.GetWarpCut.step_load
#axiomsClean VeriTile.TileLang.Scale.GetWarpCut.step_store
#axiomsClean VeriTile.TileLang.Scale.GetWarpCut.step_spec
#axiomsClean VeriTile.TileLang.Scale.GetWarpCut.step_no_syncEdge
#axiomsClean VeriTile.TileLang.Scale.Cursor.siteWithGetWarp_getWarp
#axiomsClean VeriTile.TileLang.Scale.Cursor.siteWithGetWarp_other
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveCutWithGetWarp_getWarp
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveCutWithGetWarp_other
#axiomsClean VeriTile.TileLang.Scale.Cursor.cutAfterWithGetWarp_memory
#axiomsClean VeriTile.TileLang.Scale.Cursor.getWarpSize_congr
#axiomsClean VeriTile.TileLang.Scale.Cursor.getWarpPlan_congr
#axiomsClean VeriTile.TileLang.Scale.Cursor.getWarpPlan_vectorized
#axiomsClean VeriTile.TileLang.Scale.Cursor.getWarpPlan_spec
#axiomsClean VeriTile.TileLang.Scale.Cursor.getWarpPlan_disjoint
#axiomsClean VeriTile.TileLang.Scale.Cursor.getWarpPlan_direction
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveGetWarp_spec
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveGetWarp_nonThread
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveGetWarp_no_syncEdge
#axiomsClean VeriTile.TileLang.Scale.Cursor.getWarp_pair
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveGetWarp_keeps
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveGetWarp_readFree
#axiomsClean VeriTile.TileLang.Scale.Cursor.resolveGetWarp_scoped
#axiomsClean VeriTile.TileLang.Scale.Cursor.effectWithGetWarp_sound_lib
#axiomsClean VeriTile.TileLang.Scale.Cursor.checkedEffectWithGetWarp_sound_lib
#axiomsClean VeriTile.TileLang.Scale.Cursor.programWithGetWarp_sound_lib
#axiomsClean VeriTile.TileLang.Scale.Cursor.programWithGetWarp_run
#axiomsClean VeriTile.TileLang.Scale.Cursor.programWithGetWarp_frame
#axiomsClean VeriTile.TileLang.Scale.Nested.walkWithGetWarp_sound_lib
#axiomsClean VeriTile.TileLang.Scale.Nested.programWithGetWarp_sound_lib
#axiomsClean VeriTile.TileLang.Scale.Nested.walkWithGetWarp_cut_lib
#axiomsClean VeriTile.TileLang.Scale.Nested.programWithGetWarp_run_lib
#axiomsClean VeriTile.TileLang.Scale.Nested.nextWithGetWarp_determine_lib
#axiomsClean VeriTile.TileLang.Scale.Nested.threadLaunchWithGetWarp_sound_lib
#axiomsClean VeriTile.TileLang.Scale.Nested.threadLaunchWithGetWarp_footprints_lib
#axiomsClean VeriTile.TileLang.Scale.Unroll.unitHeadWithGetWarp_spec
#axiomsClean VeriTile.TileLang.Scale.Unroll.unitHeadWithGetWarp_site
#axiomsClean VeriTile.TileLang.Scale.Unroll.cutInWithGetWarp_memory
#axiomsClean VeriTile.TileLang.Scale.Unroll.cutInWithGetWarp_rest
#axiomsClean VeriTile.TileLang.Scale.Unroll.walkWithGetWarp_sound_lib
#axiomsClean VeriTile.TileLang.Scale.Unroll.programWithGetWarp_sound_lib
#axiomsClean VeriTile.TileLang.Scale.Unroll.walkWithGetWarp_cut
#axiomsClean VeriTile.TileLang.Scale.Unroll.programWithGetWarp_run
#axiomsClean VeriTile.TileLang.Scale.Unroll.nextWithGetWarp_determine_lib
#axiomsClean VeriTile.TileLang.Scale.Unroll.threadLaunchLibWithGetWarp_program
#axiomsClean VeriTile.TileLang.Scale.Unroll.threadLaunchLibWithGetWarp_footprints
#axiomsClean VeriTile.TileLang.Scale.Unroll.threadLaunchWithGetWarp_footprints
#axiomsClean VeriTile.TileLang.Scale.Nested.threadLaunchAtWithGetWarp_program
#axiomsClean VeriTile.TileLang.Scale.Nested.threadLaunchAtWithGetWarp_footprints
#axiomsClean VeriTile.TileLang.Scale.GetWarpCut.noGetWarpList_append
#axiomsClean VeriTile.TileLang.Scale.GetWarpCut.noGetWarpList_takeWhile
#axiomsClean VeriTile.TileLang.Scale.GetWarpCut.noGetWarpList_dropWhile
#axiomsClean VeriTile.TileLang.Scale.GetWarpCut.noGetWarpStmt_of_replayable
#axiomsClean VeriTile.TileLang.Scale.GetWarpCut.noGetWarpList_of_all_replayable
#axiomsClean VeriTile.TileLang.Scale.GetWarpCut.noGetWarpStmt_unit
#axiomsClean VeriTile.TileLang.Scale.GetWarpCut.noGetWarpList_units
#axiomsClean VeriTile.TileLang.Scale.Cursor.siteWithGetWarp_eq_site_of_noGetWarp
#axiomsClean VeriTile.TileLang.Scale.Cursor.anyNested_siteWithGetWarp_eq_of_noGetWarp
#axiomsClean VeriTile.TileLang.Scale.Cursor.anyNestedList_siteWithGetWarp_eq_of_noGetWarp
#axiomsClean VeriTile.TileLang.Scale.Cursor.codeWithGetWarp_eq_code_of_noGetWarp
#axiomsClean VeriTile.TileLang.Scale.Cursor.restWithGetWarp_eq_rest_of_noGetWarp
#axiomsClean VeriTile.TileLang.Scale.Cursor.localPrefixWithGetWarp_eq_of_noGetWarp
#axiomsClean VeriTile.TileLang.Scale.Cursor.effectWithGetWarp_eq_effect_of_noGetWarp
#axiomsClean VeriTile.TileLang.Scale.Cursor.cutAfterWithGetWarp_eq_cutAfter_of_noGetWarp
#axiomsClean VeriTile.TileLang.Scale.Cursor.checkedEffectWithGetWarp_eq_checkedEffect_of_noGetWarp
#axiomsClean VeriTile.TileLang.Scale.Cursor.programWithGetWarp_eq_program_of_noGetWarp
#axiomsClean VeriTile.TileLang.Scale.Nested.walkWithGetWarp_eq_walk_of_noGetWarp
#axiomsClean VeriTile.TileLang.Scale.Nested.programWithGetWarp_eq_program_of_noGetWarp
#axiomsClean VeriTile.TileLang.Scale.Unroll.unitHeadWithGetWarp_eq_of_noGetWarp
#axiomsClean VeriTile.TileLang.Scale.Unroll.stopWithGetWarp_eq_of_noGetWarp
#axiomsClean VeriTile.TileLang.Scale.Unroll.cutInWithGetWarp_eq_of_noGetWarp
#axiomsClean VeriTile.TileLang.Scale.Unroll.walkWithGetWarp_eq_walk_of_noGetWarp
#axiomsClean VeriTile.TileLang.Scale.Unroll.programWithGetWarp_eq_program_of_noGetWarp

end VeriTile.TileLang.Scale
