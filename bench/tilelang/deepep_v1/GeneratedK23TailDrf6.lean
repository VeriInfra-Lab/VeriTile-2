import bench.tilelang.deepep_v1.GeneratedK23TailDrf5
import bench.tilelang.deepep_v1.GeneratedK23Impl2

/-! # #2597 K23, round 95 B: DRF of every segment pair, the CTA 0 intra-rank pairs by phase

UNSIGNED, CANDIDATE, NO CLAIM. Every declaration here is new; no earlier statement, signed text,
frozen definition, ledger value or limits state changes. It imports round 94 B
(`GeneratedK23TailDrf5`) and round 90 E (`GeneratedK23Impl2`, merged into this branch with
`--no-ff`; no name clashes).

**The phase of a segment.** `k23A0 h r t n` counts the `T.sync_threads` arrivals (the bumps of
the CTA 0 phase object `c114 r 0`) of CTA 0 thread `t` of rank `r` before history position `n`.
Phase 0 is before the patched `74` arrival, phase 1 between the patched `74` return and the
`DD:87` arrival, phase 2 between the `DD:87` return and the patched `107` arrival, phase 3 after.

**The per-cell footprint by phase.** `K23PhFoot plan N C r ph t p k`: a global cell of rank `r`
that a phase-`ph` segment of thread `t` touches with kind `k` is
- a load of a buffer no segment writes (`k23RO`: `num_tokens_per_rank`, `num_tokens_per_expert`,
  `per_expert_buffer`, `barrier_signal`), in any phase;
- in phase 1 (`DD:73`–`DD:86`): a cell of column `t` of `per_rank_buffer` (`prbAddr`, `t < N`),
  `moe_recv_counter_mapped` (only `t = r`), or cell `t` of `moe_recv_expert_counter_mapped`;
- in phase 2 (`DD:91`–`DD:97`): a load of `per_rank_buffer`, or a cell of thread `t`'s plan share
  of the `T.copy` into `rank_prefix_matrix` or of one of the four `T.clear`s (`K23Sh2`).

**The obligation `K23Ph0`** (named, on the run): every access of a CTA 0 segment at position `n`
is to a local cell of its thread (`LocT r 0 t`) or is in `K23PhFoot` at the segment's phase, and a
segment of phase `ph ≥ 1` comes after its thread's round-`ph` return. Not proved here; see
"Open" below.

**The result.**
- `k23PhFoot_disj`: two different threads in the same phase touch no common cell with a write
  (the column and offset arithmetic, `Ops.fillShare_disjoint`, `Ops.threadCopy_writes_disjoint`).
- `genK23_ph_hb`: a segment of thread `t` before its `ph'`-th arrival happens before every
  occurrence of thread `t'` after its round-`ph'` return (`genK23I2_hb0`, the arrival position
  found by `k23A0_cross`, the order `genK23I2_order0`).
- `genK23_ph_ge`: the later segment's thread has at least as many arrivals as the round of a
  return before the earlier one (`genK23I2_order0`).
- `genK23_noRace_cta0`: two segments of different threads of one rank's CTA 0 form no
  `DataRace` pair, under `K23Ph0`.
- `genK23_noRace_all`: `genK23_noRace_segR` without the case restriction, under `K23Ph0`.
- `genK23_noRace_segAll`: the same for every pair of segment occurrences of the launch.

**Open.** `K23Ph0` itself: the cell-level footprint of each CTA 0 cursor's segment (round 94's
bound `QR r` is by name) and the link from the cursor to the arrival count of its position.
-/

set_option linter.unusedSimpArgs false

namespace VeriTile.Bench.DeepEP.GeneratedK23
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.DeepEP.ReachWrap

/-! ## The phase of a position -/

/-- Round 95. The `T.sync_threads` arrivals of CTA 0 thread `t` of rank `r` before position `n`. -/
abbrev k23A0 (h : History) (r t n : Nat) : Nat := Trace.arrivals (k23I2T h n) (genAgent r 0 t) (c114 r 0)

theorem k23A0_mono (h : History) (r t : Nat) {n n' : Nat} (hn : n ≤ n') : k23A0 h r t n ≤ k23A0 h r t n' := by
  have hpre : k23I2T h n <+: k23I2T h n' := (List.take_prefix_take_left hn).filterMap _
  exact hpre.sublist.countP_le (p := fun x : Agent × Event =>
    decide (x.1 = genAgent r 0 t ∧ x.2.bump?.map Bump.counter = some (c114 r 0)))

theorem k23A0_succ {h : History} {r t n : Nat} {o : Occurrence} (ho : h[n]? = some o) :
    k23A0 h r t (n + 1) = k23A0 h r t n + o.event?.toList.countP (fun x : Agent × Event =>
      decide (x.1 = genAgent r 0 t ∧ x.2.bump?.map Bump.counter = some (c114 r 0))) := by
  simp only [k23A0, k23I2T, Trace.arrivals, take_succ_filterMap ho, List.countP_append]

theorem k23A0_none {h : History} {r t n : Nat} (ho : h[n]? = none) : k23A0 h r t (n + 1) = k23A0 h r t n := by
  have hl := List.getElem?_eq_none_iff.1 ho
  simp only [k23A0, k23I2T, List.take_of_length_le (show h.length ≤ n + 1 by omega),
    List.take_of_length_le hl]

/-- Round 95. **The position of an arrival**: if thread `t` has at most `k` arrivals before `i`
and more than `k` before `n`, its `(k+1)`-th arrival is at some position `ia` in `[i, n)`. -/
theorem k23A0_cross (h : History) (r t i k : Nat) : ∀ n, i ≤ n → k23A0 h r t i ≤ k → k < k23A0 h r t n →
    ∃ ia o y, i ≤ ia ∧ ia < n ∧ k23A0 h r t ia = k ∧ h[ia]? = some o ∧ o.event? = some y ∧
      y.1 = genAgent r 0 t ∧ y.2.bump?.map Bump.counter = some (c114 r 0)
  | 0, hi, h1, h2 => by simp [k23A0, k23I2T, Trace.arrivals] at h2
  | n + 1, hi, h1, h2 => by
    by_cases hlt : k < k23A0 h r t n
    · by_cases hin : i ≤ n
      · obtain ⟨ia, o, y, a1, a2, a3⟩ := k23A0_cross h r t i k n hin h1 hlt
        exact ⟨ia, o, y, a1, by omega, a3⟩
      · have e : i = n + 1 := by omega
        subst e; omega
    · cases ho : h[n]? with
      | none => rw [k23A0_none ho] at h2; omega
      | some o =>
        rw [k23A0_succ ho] at h2
        have hc1 : o.event?.toList.countP (fun x : Agent × Event =>
            decide (x.1 = genAgent r 0 t ∧ x.2.bump?.map Bump.counter = some (c114 r 0))) ≤ 1 :=
          (List.countP_le_length).trans (by cases o.event? <;> simp)
        have hpos : 0 < o.event?.toList.countP (fun x : Agent × Event =>
            decide (x.1 = genAgent r 0 t ∧ x.2.bump?.map Bump.counter = some (c114 r 0))) := by omega
        obtain ⟨y, hy, hpy⟩ := List.countP_pos_iff.1 hpos
        have hy' : o.event? = some y := by
          cases e : o.event? with
          | none => rw [e] at hy; simp at hy
          | some z => rw [e] at hy; simp at hy; rw [hy]
        simp only [decide_eq_true_eq] at hpy
        have hin : i ≤ n := by
          by_contra hc
          have := k23A0_mono h r t (show n + 1 ≤ i by omega)
          rw [k23A0_succ ho] at this
          omega
        exact ⟨n, o, y, hin, by omega, by omega, ho, hy', hpy.1, hpy.2⟩

/-! ## The order between phases -/

theorem seg_program {a : Agent} {o : Occurrence} (h : isSegOf a o = Bool.true) : o.program? = some a := by
  cases o <;> simp_all [isSegOf, Occurrence.program?]

theorem seg_event {a : Agent} {o : Occurrence} (h : isSegOf a o = Bool.true) : o.event? = none := by
  cases o <;> simp_all [isSegOf, Occurrence.event?]

section Order
variable (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)

/-- Round 95. A round-`k+1` return at `jr` (half `2k+1`) splits the trace for `genK23I2_order0`. -/
theorem genK23_ret_split {N E C A T : Nat} {σ : DistState} {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    {r t k jr : Nat}
    (hret : (f.history[jr]? >>= Occurrence.event?) = some (genAgent r 0 t, SyncCut.half ⟨r, [0]⟩ 128 (2 * k + 1))) :
    ∃ post, f.trace = k23I2T f.history jr ++ (genAgent r 0 t, SyncCut.half ⟨r, [0]⟩ 128 (2 * k + 1)) :: post := by
  obtain ⟨ob, hob, heb, -⟩ := genK23_prog_of_event plan env σ₀ run
    (by intro t₀ e; rw [k23I2_halfOdd] at e; cases e) hret
  have trB := trace_split_at hob
  rw [heb] at trB
  simp only [Option.toList_some, List.singleton_append] at trB
  exact ⟨_, trB⟩

/-- CANDIDATE (round 95). **Phases are monotone along the barrier**: if thread `t` has a round-`ph`
return (half `2 ph - 1`, `ph ≥ 1`) at `jr`, every thread `t'` of the CTA has at least `ph`
arrivals before every position `j > jr` (`genK23I2_order0`). -/
theorem genK23_ph_ge {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hP : K23Plan plan N C)
    (hNE : N ≤ E) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState}
    (hR : K23Range N E A B σ) {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hlink : K23LinkB N f.trace) {r t t' ph jr j : Nat} (hr : r < N) (ht' : t' < 128) (hph : 0 < ph)
    (hret : (f.history[jr]? >>= Occurrence.event?) = some (genAgent r 0 t, SyncCut.half ⟨r, [0]⟩ 128 (2 * ph - 1)))
    (hj : jr ≤ j) : ph ≤ k23A0 f.history r t' j := by
  obtain ⟨k, rfl⟩ : ∃ k, ph = k + 1 := ⟨ph - 1, by omega⟩
  rw [show 2 * (k + 1) - 1 = 2 * k + 1 by omega] at hret
  obtain ⟨post, tr⟩ := genK23_ret_split plan env σ₀ run hret
  have ord := genK23I2_order0 plan env σ₀ hN hS hP hNE hro hR run hlink hr tr t' ht'
  exact ord.trans (k23A0_mono f.history r t' hj)

/-- CANDIDATE (round 95). **The barrier orders an earlier phase before a later one**: a segment
of CTA 0 thread `t` at `i` with fewer than `ph'` arrivals happens before every occurrence `j` of
thread `t'` after its round-`ph'` return `jr` (at every cell). The `ph'`-th arrival of `t` is
between `i` and `jr` (`k23A0_cross`, `genK23I2_order0`); then `genK23I2_hb0`. -/
theorem genK23_ph_hb {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hP : K23Plan plan N C)
    (hNE : N ≤ E) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState}
    (hR : K23Range N E A B σ) {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hlink : K23LinkB N f.trace) {r t t' : Nat} (hr : r < N) (ht : t < 128) (ht' : t' < 128)
    {i j jr ph' : Nat} {oi : Occurrence}
    (hoi : f.history[i]? = some oi) (hsi : isSegOf (genAgent r 0 t) oi = Bool.true)
    (hj : (f.history[j]? >>= Occurrence.program?) = some (genAgent r 0 t'))
    (hlt : k23A0 f.history r t i < ph') (hjr : jr < j)
    (hret : (f.history[jr]? >>= Occurrence.event?) = some (genAgent r 0 t', SyncCut.half ⟨r, [0]⟩ 128 (2 * ph' - 1)))
    (p : Addr) : HB (genK23Launch plan env σ₀ N E C A T) f.history p i j := by
  have ord := genK23_ph_ge plan env σ₀ hN hS hP hNE hro hR run hlink hr ht (by omega) hret le_rfl
  obtain ⟨k, rfl⟩ : ∃ k, ph' = k + 1 := ⟨ph' - 1, by omega⟩
  rw [show 2 * (k + 1) - 1 = 2 * k + 1 by omega] at hret
  have hij : i ≤ jr := by
    by_contra hc
    have := k23A0_mono f.history r t (show jr ≤ i by omega)
    omega
  obtain ⟨ia, o, y, h1, h2, h3, h4, h5, h6, h7⟩ := k23A0_cross f.history r t i k jr hij (by omega) (by omega)
  have hyt : y ∈ f.trace := List.mem_filterMap.2 ⟨o, List.mem_of_getElem? h4, h5⟩
  obtain ⟨b, hb⟩ : ∃ b, y.2.bump? = some b := by
    cases e : y.2.bump? with
    | none => rw [e] at h7; cases h7
    | some b => exact ⟨b, rfl⟩
  have hbc : b.counter = c114 r 0 := by rw [hb] at h7; simpa using h7
  obtain ⟨t₀, -, e⟩ := genK23I2_phase0 plan env σ₀ hN hS hP hNE hR run hlink r y hyt b hb hbc
  have et : t₀ = t := by
    rw [e] at h6
    exact (genAgent_inj h6).2.2
  subst et
  have hia : (f.history[ia]? >>= Occurrence.event?) = some (genAgent r 0 t₀, SyncCut.half ⟨r, [0]⟩ 128 0) := by
    rw [h4]; simp [h5, e]
  have hne : ia ≠ i := by
    intro ei; subst ei; rw [hoi] at h4; cases h4; rw [seg_event hsi] at h5; cases h5
  have hi : (f.history[i]? >>= Occurrence.program?) = some (genAgent r 0 t₀) := by
    rw [hoi]; simp [seg_program hsi]
  exact genK23I2_hb0 plan env σ₀ hN hS hP hNE hro hR run hlink hr ht ht' (k := k) hia h3 hret hi
    (by omega) hj hjr p

end Order

/-! ## The per-cell footprint by phase -/

/-- Round 95. The buffers a CTA 0 segment only loads. -/
def k23RO : List VeriTile.Triton.RegionName :=
  [⟨"num_tokens_per_rank"⟩, ⟨"num_tokens_per_expert"⟩, ⟨"per_expert_buffer"⟩, ⟨"barrier_signal"⟩]

/-- Round 95. The four channel buffers `DD:94`–`DD:97` clear. -/
def k23ChanNames : List String :=
  ["channel_start_offset", "channel_end_offset", "channel_head_idx", "channel_tail_idx"]

/-- Round 95. **Thread `t`'s phase-2 write share on rank `r`**: its plan share of the `DD:91`
`T.copy` into `rank_prefix_matrix`, or of one of the four `T.clear`s. -/
def K23Sh2 (plan : Ops.FillPlan) (N C r t : Nat) (p : Addr) : Prop :=
  (∃ s ∈ k23ChanNames, p ∈ Ops.fillShare (view r s [C, N]) 0 128 (plan (view r s [C, N])).2.2 t) ∨
  p ∈ (Ops.copyShare (view r "rank_prefix_matrix" [N, N]) 0 128 (plan (view r "rank_prefix_matrix" [N, N])).2.2 t).map
    fun j => (view r "rank_prefix_matrix" [N, N]).addrAt (Expr.expand (view r "rank_prefix_matrix" [N, N]).extents j)

/-- Round 95. **The per-cell footprint of a phase-`ph` segment of CTA 0 thread `t` of rank `r`**
on global cells: loads of `k23RO`; in phase 1 column `t` of `per_rank_buffer`,
`moe_recv_counter_mapped` (thread `r` only) and cell `t` of `moe_recv_expert_counter_mapped`; in
phase 2 loads of `per_rank_buffer` and the share `K23Sh2`. -/
def K23PhFoot (plan : Ops.FillPlan) (N C r ph t : Nat) (p : Addr) (k : AccessKind) : Prop :=
  p.space = .global r ∧
  ((k = .load ∧ p.region ∈ k23RO) ∨
   (ph = 1 ∧ t < N ∧ ∃ j < N, p = prbAddr N r t j) ∨
   (ph = 1 ∧ p.region = ⟨"moe_recv_counter_mapped"⟩ ∧ t = r) ∨
   (ph = 1 ∧ p.region = ⟨"moe_recv_expert_counter_mapped"⟩ ∧ p.offset = t) ∨
   (ph = 2 ∧ k = .load ∧ p.region = ⟨"per_rank_buffer"⟩) ∨
   (ph = 2 ∧ K23Sh2 plan N C r t p))

/-- Round 95. **The phase obligation of CTA 0** (named, on the run `f`): every access of a segment of
CTA 0 thread `t` of rank `r` at position `n` is to a local cell of the thread or lies in
`K23PhFoot` at the segment's phase `k23A0 f.history r t n`; a segment of phase `ph ≥ 1` comes after
the thread's round-`ph` return (half `2 ph - 1`). -/
def K23Ph0 (plan : Ops.FillPlan) (N C : Nat) (f : Config (Except String Cursor)) : Prop :=
  ∀ r t n o, r < N → t < 128 → f.history[n]? = some o → isSegOf (genAgent r 0 t) o = Bool.true →
    ∀ p k md, o.access p k md → LocT r 0 t p ∨
      ((0 < k23A0 f.history r t n → ∃ jr < n, (f.history[jr]? >>= Occurrence.event?) =
          some (genAgent r 0 t, SyncCut.half ⟨r, [0]⟩ 128 (2 * k23A0 f.history r t n - 1))) ∧
        K23PhFoot plan N C r (k23A0 f.history r t n) t p k)

theorem view_addrAt_region (r : Nat) (s : String) (sh : List Nat) (o : List Nat) :
    ((view r s sh).addrAt o).region = ⟨s⟩ := by
  simp [Expr.Region.addrAt, view]

theorem k23Sh2_region {plan : Ops.FillPlan} {N C r t : Nat} {p : Addr} (h : K23Sh2 plan N C r t p) :
    p.region = ⟨"rank_prefix_matrix"⟩ ∨ ∃ s ∈ k23ChanNames, p.region = ⟨s⟩ := by
  rcases h with ⟨s, hs, hp⟩ | hp
  · obtain ⟨o, -, -, rfl⟩ := Ops.mem_fillShare.1 hp
    exact .inr ⟨s, hs, view_addrAt_region _ _ _ _⟩
  · obtain ⟨j, -, rfl⟩ := List.mem_map.1 hp
    exact .inl (view_addrAt_region _ _ _ _)

theorem k23Sh2_notRO {plan : Ops.FillPlan} {N C r t : Nat} {p : Addr} (h : K23Sh2 plan N C r t p) :
    p.region ∉ k23RO := by
  rcases k23Sh2_region h with h0 | ⟨s, hs, h0⟩ <;> rw [h0]
  · decide
  · simp only [k23ChanNames, List.mem_cons, List.not_mem_nil, or_false] at hs
    rcases hs with rfl | rfl | rfl | rfl <;> decide

theorem k23Sh2_disj {plan : Ops.FillPlan} {N C r t t' : Nat} {p : Addr} (htt : t ≠ t')
    (h : K23Sh2 plan N C r t p) (h' : K23Sh2 plan N C r t' p) : False := by
  rcases h with ⟨s, hs, hp⟩ | hp <;> rcases h' with ⟨s', hs', hp'⟩ | hp'
  · obtain ⟨o, -, -, e⟩ := Ops.mem_fillShare.1 hp
    obtain ⟨o', -, -, e'⟩ := Ops.mem_fillShare.1 hp'
    have hss : s = s' := by
      have h1 := view_addrAt_region r s [C, N] o
      have h2 := view_addrAt_region r s' [C, N] o'
      rw [e] at h1; rw [e'] at h2; rw [h1] at h2
      simpa using h2
    subst hss
    exact Ops.fillShare_disjoint (Ops.addrs_nodup_dense2 rfl) htt hp hp'
  · obtain ⟨o, -, -, e⟩ := Ops.mem_fillShare.1 hp
    obtain ⟨j, -, e'⟩ := List.mem_map.1 hp'
    have h1 := view_addrAt_region r s [C, N] o
    have h2 := view_addrAt_region r "rank_prefix_matrix" [N, N] (Expr.expand (view r "rank_prefix_matrix" [N, N]).extents j)
    rw [e] at h1; rw [e', h1] at h2
    injection h2 with h2
    subst h2
    simp [k23ChanNames] at hs
  · obtain ⟨o, -, -, e⟩ := Ops.mem_fillShare.1 hp'
    obtain ⟨j, -, e'⟩ := List.mem_map.1 hp
    have h1 := view_addrAt_region r s' [C, N] o
    have h2 := view_addrAt_region r "rank_prefix_matrix" [N, N] (Expr.expand (view r "rank_prefix_matrix" [N, N]).extents j)
    rw [e] at h1; rw [e', h1] at h2
    injection h2 with h2
    subst h2
    simp [k23ChanNames] at hs'
  · exact Ops.threadCopy_writes_disjoint (copy91_admits (tx := t)) htt hp hp'

theorem prbAddr_col {N r t t' j j' : Nat} (ht : t < N) (ht' : t' < N) (e : prbAddr N r t j = prbAddr N r t' j') :
    t = t' := by
  simp only [prbAddr, Addr.mk.injEq] at e
  have h1 : (j * N + t) % N = t := by rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt ht]
  have h2 : (j' * N + t') % N = t' := by rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt ht']
  rw [← h1, ← h2, e.2.2]

/-- CANDIDATE (round 95). **Two different threads in one phase touch no common cell with a write**:
the write cells of `K23PhFoot` are column `t` of `per_rank_buffer`, cells of `moe_recv_*` fixed by
`t`, and thread `t`'s plan shares, which differ for different threads; the `k23RO` buffers and the
phase-2 `per_rank_buffer` cells are only loaded. -/
theorem k23PhFoot_disj {plan : Ops.FillPlan} {N C r ph t t' : Nat} {p : Addr} {k k' : AccessKind}
    (htt : t ≠ t') (h : K23PhFoot plan N C r ph t p k) (h' : K23PhFoot plan N C r ph t' p k')
    (hw : k.writes = Bool.true ∨ k'.writes = Bool.true) : False := by
  obtain ⟨-, h⟩ := h
  obtain ⟨-, h'⟩ := h'
  rcases h with ⟨rfl, h⟩ | ⟨rfl, ht, j, -, rfl⟩ | ⟨rfl, h, rfl⟩ | ⟨rfl, h, ho⟩ | ⟨rfl, rfl, h⟩ | ⟨rfl, h⟩ <;>
  rcases h' with ⟨rfl, h'⟩ | ⟨e1, ht', j', -, e⟩ | ⟨e1, h', e⟩ | ⟨e1, h', ho'⟩ | ⟨e1, rfl, h'⟩ | ⟨e1, h'⟩ <;>
  first
    | (simp [AccessKind.writes] at hw; done)
    | omega
    | (subst_vars; simp_all [k23RO, prbAddr]; done)
    | (simp_all [k23RO, prbAddr]; done)
    | (rcases k23Sh2_region h with h0 | ⟨s, hs, h0⟩ <;> rw [h0] at h' <;> simp_all [k23RO, k23ChanNames, prbAddr] <;> done)
    | (rcases k23Sh2_region h' with h0 | ⟨s, hs, h0⟩ <;> rw [h0] at h <;> simp_all [k23RO, k23ChanNames, prbAddr] <;> done)
    | (rcases k23Sh2_region h' with h0 | ⟨s, hs, h0⟩ <;> subst_vars <;> simp_all [k23RO, k23ChanNames, prbAddr] <;> done)
    | (rcases k23Sh2_region h with h0 | ⟨s, hs, h0⟩ <;> subst_vars <;> simp_all [k23RO, k23ChanNames, prbAddr] <;> done)
    | exact htt (prbAddr_col ht ht' e)
    | exact htt (e.symm)
    | exact htt (ho.symm.trans ho')
    | exact k23Sh2_disj htt h h'
    | exact k23Sh2_notRO h' h
    | exact k23Sh2_notRO h h'

/-! ## The obligation at the configuration that runs the segment -/

/-- Round 95. One step appends a segment of the agent it runs at its program state, or only
occurrences that are no segments. -/
theorem k23_step_hist {P : Type} {l : Launch P} {s u : Config P} {c : Choice} (st : step l s c u) :
    (∃ b pc, s.pc b = some (.ready pc) ∧ u.history = s.history ++ [segOcc l b pc s.mem]) ∨
      ∃ X, u.history = s.history ++ X ∧ ∀ o ∈ X, ∀ b, isSegOf b o = Bool.false := by
  cases st with
  | @segment b pc seg mem atPC code owner _ _ =>
    subst code
    exact .inl ⟨b, pc, atPC, rfl⟩
  | @fire b h t k final values atPC owned events =>
    refine .inr ⟨_, fireGroup_history events, fun o ho b' => ?_⟩
    obtain ⟨x, -, rfl⟩ := List.mem_map.1 ho
    rfl
  | deliver =>
    exact .inr ⟨_, rfl, fun o ho b' => by simp at ho; subst ho; rfl⟩

theorem k23_run_hist {P : Type} {l : Launch P} {s u : Config P} {cs : Schedule} (run : Run l s cs u) :
    ∃ X, u.history = s.history ++ X := by
  induction run with
  | nil => exact ⟨[], by simp⟩
  | cons st _ ih =>
    obtain ⟨X, hX⟩ := ih
    rcases k23_step_hist st with ⟨b, pc, -, e⟩ | ⟨Y, e, -⟩
    · exact ⟨_, by rw [hX, e, List.append_assoc]⟩
    · exact ⟨_, by rw [hX, e, List.append_assoc]⟩

/-- CANDIDATE (round 95). **The configuration that ran a segment**: every segment occurrence at
position `n` of a run from `s₀` (past `s₀`'s history) was appended by a segment step at a
configuration `s` the run reaches, whose history is the first `n` occurrences, in which its agent
is ready at the program state the segment ran from, from `s`'s memory. -/
theorem k23_run_seg {P : Type} {l : Launch P} {s₀ f : Config P} {cs : Schedule} (run : Run l s₀ cs f) :
    ∀ n o b, s₀.history.length ≤ n → f.history[n]? = some o → isSegOf b o = Bool.true →
      ∃ cs' s pc, Run l s₀ cs' s ∧ s.history = f.history.take n ∧ s.pc b = some (.ready pc) ∧
        o = segOcc l b pc s.mem := by
  induction run with
  | nil s =>
    intro n o b hn ho _
    have := (List.getElem?_eq_some_iff.1 ho).1
    omega
  | @cons s t u c cs st rest ih =>
    intro n o b hn ho hs
    obtain ⟨X, hX⟩ := k23_run_hist rest
    rcases k23_step_hist st with ⟨b', pc, hpc, e⟩ | ⟨Y, e, hY⟩
    · by_cases hlt : n < t.history.length
      · have hn' : n = s.history.length := by rw [e] at hlt; simp at hlt; omega
        have ho' : t.history[n]? = some o := by
          rw [hX, List.getElem?_append_left hlt] at ho; exact ho
        rw [e, hn', List.getElem?_append_right le_rfl] at ho'
        simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at ho'
        subst ho'
        have hb : b' = b := by simpa [isSegOf, segOcc] using hs
        subst hb
        refine ⟨[], s, pc, .nil _, ?_, hpc, rfl⟩
        rw [hX, e, hn', List.append_assoc, List.take_left' rfl]
      · obtain ⟨cs', s', pc', r', h1, h2, h3⟩ := ih n o b (by omega) ho hs
        exact ⟨c :: cs', s', pc', .cons st r', h1, h2, h3⟩
    · by_cases hlt : n < t.history.length
      · have ho' : t.history[n]? = some o := by
          rw [hX, List.getElem?_append_left hlt] at ho; exact ho
        rw [e, List.getElem?_append_right hn] at ho'
        rw [hY o (List.mem_of_getElem? ho') b] at hs
        cases hs
      · obtain ⟨cs', s', pc', r', h1, h2, h3⟩ := ih n o b (by omega) ho hs
        exact ⟨c :: cs', s', pc', .cons st r', h1, h2, h3⟩

/-- Round 95. **The phase obligation at a configuration** (named): in every run from `σ`, at every
configuration where CTA 0 thread `t` of rank `r` is ready at `pc`, every access of the segment of
`pc` from the configuration's memory is to a local cell of the thread or lies in `K23PhFoot` at
the thread's arrival count in the trace; with `ph ≥ 1` arrivals the trace has its round-`ph`
return. The same shape as `K23SegCol`/`K23ColPos`. -/
def K23Ph0C (plan : Ops.FillPlan) (N C : Nat) (l : Launch (Except String Cursor)) (σ : DistState) : Prop :=
  ∀ sched s, Run l (l.initial σ) sched s → ∀ r t pc, r < N → t < 128 → s.pc (genAgent r 0 t) = some (.ready pc) →
    ∀ p k md, (segOcc l (genAgent r 0 t) pc s.mem).access p k md → LocT r 0 t p ∨
      ((0 < Trace.arrivals s.trace (genAgent r 0 t) (c114 r 0) → ∃ jr < s.history.length,
          (s.history[jr]? >>= Occurrence.event?) = some (genAgent r 0 t,
            SyncCut.half ⟨r, [0]⟩ 128 (2 * Trace.arrivals s.trace (genAgent r 0 t) (c114 r 0) - 1))) ∧
        K23PhFoot plan N C r (Trace.arrivals s.trace (genAgent r 0 t) (c114 r 0)) t p k)

/-- CANDIDATE (round 95). **`K23Ph0` from its configuration form**: each segment occurrence of the
run was run at a configuration of the run whose history is the occurrences before it
(`k23_run_seg`), so its phase is that configuration's arrival count. -/
theorem k23Ph0_of_C {plan : Ops.FillPlan} {N C : Nat} {l : Launch (Except String Cursor)} {σ : DistState}
    (hC : K23Ph0C plan N C l σ) {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run l (l.initial σ) sched f) : K23Ph0 plan N C f := by
  intro r t n o hr ht ho hs p k md hacc
  obtain ⟨cs', s, pc, rs, hh, hpc, rfl⟩ := k23_run_seg run n o (genAgent r 0 t) (by simp [Launch.initial]) ho hs
  have hA : k23A0 f.history r t n = Trace.arrivals s.trace (genAgent r 0 t) (c114 r 0) := by
    simp only [k23A0, k23I2T, Machine.trace, hh]
  have hlen : s.history.length ≤ n := by rw [hh]; exact List.length_take_le _ _
  rcases hC _ s rs r t pc hr ht hpc p k md hacc with hl | ⟨hret, hf⟩
  · exact .inl hl
  · refine .inr ⟨fun h0 => ?_, hA ▸ hf⟩
    rw [hA] at h0 ⊢
    obtain ⟨jr, hjr, e⟩ := hret h0
    refine ⟨jr, by omega, ?_⟩
    rw [hh, List.getElem?_take_of_lt (by rw [hh] at hjr; simp at hjr; omega)] at e
    exact e

/-! ## DRF -/

section DRF
variable (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)

/-- CANDIDATE (round 95). **Two segments of different threads of one rank's CTA 0 form no
`DataRace` pair**, in every run from the int32 range whose trace satisfies `K23LinkB`, under the
phase obligation `K23Ph0`: local cells belong to one thread; at equal phases the footprints are
disjoint (`k23PhFoot_disj`); an earlier phase is ordered before a later one by the barrier
(`genK23_ph_hb`); a later phase cannot come first (`genK23_ph_ge`). -/
theorem genK23_noRace_cta0 {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T)
    (hP : K23Plan plan N C) (hNE : N ≤ E) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T))
    {σ : DistState} (hR : K23Range N E A B σ) {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hlink : K23LinkB N f.trace) (hph : K23Ph0 plan N C f) {r t t' : Nat} (hr : r < N) (ht : t < 128)
    (ht' : t' < 128) (htt : t ≠ t') {i j : Nat} {oi oj : Occurrence} (hij : i < j)
    (hoi : f.history[i]? = some oi) (hsi : isSegOf (genAgent r 0 t) oi = Bool.true)
    (hoj : f.history[j]? = some oj) (hsj : isSegOf (genAgent r 0 t') oj = Bool.true) :
    ¬ ∃ x y p k k' m m', f.history[i]? = some x ∧ f.history[j]? = some y ∧
      x.access p k m ∧ y.access p k' m' ∧ (k.writes = Bool.true ∨ k'.writes = Bool.true) ∧
      ¬ Mode.AtomicFor x.owner y.owner m m' ∧ ¬ HB (genK23Launch plan env σ₀ N E C A T) f.history p i j := by
  rintro ⟨x, y, p, k, k', m, m', hx, hy, ha, hb, hw, -, hhb⟩
  rw [hoi, Option.some.injEq] at hx
  rw [hoj, Option.some.injEq] at hy
  subst hx hy
  rcases hph r t i oi hr ht hoi hsi p k m ha with hl | ⟨hri, hfi⟩ <;>
  rcases hph r t' j oj hr ht' hoj hsj p k' m' hb with hl' | ⟨hrj, hfj⟩
  · unfold LocT at hl hl'
    rw [hl] at hl'
    simp only [Space.local.injEq] at hl'
    exact htt hl'.2
  · have h1 := hfj.1; unfold LocT at hl; rw [hl] at h1; cases h1
  · have h1 := hfi.1; unfold LocT at hl'; rw [hl'] at h1; cases h1
  · have hj : (f.history[j]? >>= Occurrence.program?) = some (genAgent r 0 t') := by
      rw [hoj]; simp [seg_program hsj]
    rcases Nat.lt_trichotomy (k23A0 f.history r t i) (k23A0 f.history r t' j) with hlt | heq | hgt
    · obtain ⟨jr, hjr, hret⟩ := hrj (by omega)
      exact hhb (genK23_ph_hb plan env σ₀ hN hS hP hNE hro hR run hlink hr ht ht' hoi hsi hj hlt hjr hret p)
    · rw [← heq] at hfj
      exact k23PhFoot_disj htt hfi hfj hw
    · obtain ⟨jr, hjr, hret⟩ := hri (by omega)
      have := genK23_ph_ge plan env σ₀ hN hS hP hNE hro hR run hlink hr ht' (by omega) hret
        (show jr ≤ j by omega)
      omega

/-- CANDIDATE (round 95). **DRF of every pair of segments of the launch** (`genK23_noRace_segR`
without its case restriction), in every run from the int32 range whose trace satisfies
`K23LinkB`, under the CTA 0 phase obligation `K23Ph0`. Two different threads of one rank's
CTA 0: `genK23_noRace_cta0`; every other pair: `genK23_noRace_segR`. -/
theorem genK23_noRace_all {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T)
    (hP : K23Plan plan N C) (hNE : N ≤ E) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T))
    {σ : DistState} (hR : K23Range N E A B σ) {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hlink : K23LinkB N f.trace) (hph : K23Ph0 plan N C f) {r bx t r' bx' t' : Nat} (hr : r < N)
    (hbx : bx < N + 1) (ht : t < 128) (hr' : r' < N) (hbx' : bx' < N + 1) (ht' : t' < 128)
    {i j : Nat} {oi oj : Occurrence} (hij : i < j)
    (hoi : f.history[i]? = some oi) (hsi : isSegOf (genAgent r bx t) oi = Bool.true)
    (hoj : f.history[j]? = some oj) (hsj : isSegOf (genAgent r' bx' t') oj = Bool.true) :
    ¬ ∃ x y p k k' m m', f.history[i]? = some x ∧ f.history[j]? = some y ∧
      x.access p k m ∧ y.access p k' m' ∧ (k.writes = Bool.true ∨ k'.writes = Bool.true) ∧
      ¬ Mode.AtomicFor x.owner y.owner m m' ∧ ¬ HB (genK23Launch plan env σ₀ N E C A T) f.history p i j := by
  by_cases hcase : bx = 0 ∧ bx' = 0 ∧ r = r' ∧ t ≠ t'
  · obtain ⟨rfl, rfl, rfl, htt⟩ := hcase
    exact genK23_noRace_cta0 plan env σ₀ hN hS hP hNE hro hR run hlink hph hr ht ht' htt hij hoi hsi hoj hsj
  · exact genK23_noRace_segR plan env σ₀ hN hS hP hNE hro hR run hlink hr hbx ht hr' hbx' ht' hcase hij
      hoi hsi hoj hsj

/-- Round 95. The agent of a segment occurrence of a run is a thread of the launch. -/
theorem genK23_seg_agent {N E C A T : Nat} {σ : DistState} {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    {n : Nat} {a : Agent} {rd wr : Set Addr} (hn : f.history[n]? = some (.segment a rd wr)) :
    ∃ r bx t, r < N ∧ bx < N + 1 ∧ t < 128 ∧ a = genAgent r bx t := by
  obtain ⟨pc, -, -, hpc, -⟩ := (run_reach run).2 _ (List.mem_of_getElem? hn)
  obtain ⟨pc0, hs⟩ := pcReach_started hpc
  exact genK23_start_some hs

/-- CANDIDATE (round 95). **No two segment occurrences of a run form a `DataRace` pair**, in every
run from the int32 range whose trace satisfies `K23LinkB`, under `K23Ph0`: `genK23_noRace_all`
with the threads read off the segments (`genK23_seg_agent`). -/
theorem genK23_noRace_segAll {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T)
    (hP : K23Plan plan N C) (hNE : N ≤ E) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T))
    {σ : DistState} (hR : K23Range N E A B σ) {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hlink : K23LinkB N f.trace) (hph : K23Ph0 plan N C f) {i j : Nat} {a b : Agent}
    {rd wr rd' wr' : Set Addr} (hij : i < j)
    (hoi : f.history[i]? = some (.segment a rd wr)) (hoj : f.history[j]? = some (.segment b rd' wr')) :
    ¬ ∃ x y p k k' m m', f.history[i]? = some x ∧ f.history[j]? = some y ∧
      x.access p k m ∧ y.access p k' m' ∧ (k.writes = Bool.true ∨ k'.writes = Bool.true) ∧
      ¬ Mode.AtomicFor x.owner y.owner m m' ∧ ¬ HB (genK23Launch plan env σ₀ N E C A T) f.history p i j := by
  obtain ⟨r, bx, t, hr, hbx, ht, rfl⟩ := genK23_seg_agent plan env σ₀ run hoi
  obtain ⟨r', bx', t', hr', hbx', ht', rfl⟩ := genK23_seg_agent plan env σ₀ run hoj
  exact genK23_noRace_all plan env σ₀ hN hS hP hNE hro hR run hlink hph hr hbx ht hr' hbx' ht' hij
    hoi (by simp [isSegOf]) hoj (by simp [isSegOf])

end DRF

#axiomsClean k23A0_mono
#axiomsClean k23A0_cross
#axiomsClean genK23_ph_ge
#axiomsClean genK23_ph_hb
#axiomsClean k23Sh2_disj
#axiomsClean k23PhFoot_disj
#axiomsClean genK23_noRace_cta0
#axiomsClean genK23_noRace_all
#axiomsClean genK23_noRace_segAll
#axiomsClean k23_run_seg
#axiomsClean k23Ph0_of_C
#print axioms genK23_noRace_all

end VeriTile.Bench.DeepEP.GeneratedK23
