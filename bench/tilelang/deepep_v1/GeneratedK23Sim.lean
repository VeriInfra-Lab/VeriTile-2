import bench.tilelang.deepep_v1.GeneratedK23Impl2
import bench.tilelang.deepep_v1.GeneratedK23Complete

/-! # #2597 K23 round 91E: the count range, and a run in which the CTA 0 `T.sync_threads` waits fire

UNSIGNED, CANDIDATE, NO CLAIM. It states no ledger result, changes no signed statement and no
frozen definition, and changes no earlier statement: every declaration here is new, and every name
starts with `k23Sm`, `K23Sm` or `genK23Sm`.

**The count range (`K23SmCountRange`).** The generated CTA 0 post `K23ICta0Post` holds the exact sum
`∑ s' ≤ s, n s' d` in `rank_prefix_matrix[s, d]`, while the kernel stores int32 truncations
(`DD:66`) and adds them in int32 (`DD:74`–`DD:75`, an error outside int32). The named premise is
that every column total `∑ s < N, n s d` is below `2^31`. Under it every partial sum of the
truncations is the exact partial sum and lies in int32 (`k23Sm_psum_nw`). `K23ExchCounts` does not
imply it: it constrains only the exchange cells of the CTAs `bx ≥ 1`, which are local cells, and
setting every `num_tokens_per_rank` cell to `2^31` keeps it while breaking the range
(`k23Sm_exch_not_range`).

**A run in which the CTA 0 waits fire (`N = 2`, from `sigNat (itrBool oneMem)`).** It continues
round 92 C's phases (`genK23_N2_phaseB_all`, the `DD:70` arrival steps):
- phase C again (`genK23Sm_phaseC`), with the positions of the threads `tx < 2`, a bound on the
  `barrier_signal` words (`K23SmWB`), the CTA 0 agents of the trace and the `DD:66` stores;
- phase D (`genK23Sm_phaseD`): every CTA 0 thread of rank `0` fires its `DD:70` return (the
  rendezvous wait fires, the counter is `512`), its patched `73` acquire load (`tx < 2`; the word is
  a `nat` below `2^32`, so the load continuation runs) and its patched `74` arrival;
- phase F (`genK23Sm_run74`): thread `(0, 0, 2)` fires its patched `74` return (the CTA 0
  `T.sync_threads` wait fires: the phase object counts `128`) and then runs its `DD:73`–`DD:86`
  segment and fires its `DD:87` arrival.
`genK23Sm_fold74_sat` shows that this run satisfies together every premise of `genK23I2_fold74`
(rank `s = 1`, rank `r = 0`, thread `tx = 2`), including `K23LinkB`; `genK23Sm_fold74_fires`
applies it. `genK23Sm_hb74_sat` does the same for `genK23I2_hb74` (the `k = 0` case of
`genK23I2_hb0`) with `t = tx = 2`.
-/

namespace VeriTile.Bench.DeepEP.GeneratedK23
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Scale
open VeriTile.Bench.DeepEP.ReachWrap
open VeriTile.Bench.TileScaleDeepEPV1 VeriTile.Bench.TileScaleDeepEPV1Combine

/-! ## 1. The count range -/

/-- **Named premise `K23SmCountRange N n`.** Every column total of the per-rank token counts fits
int32: `∑ s < N, n s d < 2^31` for each `d < N`. It is what makes the `DD:66` int32 stores and the
`DD:74` int32 additions exact on the counts. -/
def K23SmCountRange (N : Nat) (n : Nat → Nat → Nat) : Prop :=
  ∀ d, d < N → ∑ s ∈ Finset.range N, n s d < 2^31

theorem k23Sm_psum_cast (f : Nat → Nat) : ∀ k, psum (fun j => ((f j : Nat) : Int)) k = ((∑ j ∈ Finset.range k, f j : Nat) : Int)
  | 0 => by simp [psum]
  | k + 1 => by rw [psum, k23Sm_psum_cast f k, Finset.sum_range_succ]; push_cast; ring

/-- CANDIDATE. **Under the count range the truncations change nothing**: for `d < N` and `k ≤ N`,
the int32 partial sum of the truncated counts of column `d` is the exact partial sum, and it lies in
int32. -/
theorem k23Sm_psum_nw {N : Nat} {n : Nat → Nat → Nat} (h : K23SmCountRange N n) {d : Nat} (hd : d < N) :
    ∀ k ≤ N, psum (fun j => nw ((n j d : Nat) : Int)) k = ((∑ j ∈ Finset.range k, n j d : Nat) : Int) ∧
      In32 ((∑ j ∈ Finset.range k, n j d : Nat) : Int) := by
  intro k hk
  have hT := h d hd
  have hle : ∀ k' ≤ N, ∑ j ∈ Finset.range k', n j d ≤ ∑ j ∈ Finset.range N, n j d := fun k' hk' =>
    Finset.sum_le_sum_of_subset (Finset.range_mono hk')
  have hj : ∀ j < N, nw ((n j d : Nat) : Int) = ((n j d : Nat) : Int) := fun j hj => by
    have h1 : n j d ≤ ∑ j ∈ Finset.range N, n j d :=
      Finset.single_le_sum (f := fun j => n j d) (fun _ _ => Nat.zero_le _) (Finset.mem_range.2 hj)
    exact nw_of (by omega) (by omega)
  have hps : ∀ k' ≤ N, psum (fun j => nw ((n j d : Nat) : Int)) k' = psum (fun j => ((n j d : Nat) : Int)) k' := by
    intro k' hk'
    induction k' with
    | zero => rfl
    | succ k' ih => rw [psum, psum, ih (by omega), hj k' (by omega)]
  refine ⟨(hps k hk).trans (k23Sm_psum_cast (fun j => n j d) k), ?_, ?_⟩
  · omega
  · have := hle k hk; omega

/-- The memory `σ` with every global `num_tokens_per_rank` cell set to the int32 `v`. -/
def k23SmSetNT (v : Int) (σ : DistState) : DistState :=
  {σ with cell := fun a => if a.region = ⟨"num_tokens_per_rank"⟩ then VeriTile.Triton.MemCell.of .int v else σ.cell a}

/-- CANDIDATE. **`K23ExchCounts` does not imply the count range.** For every memory `σ` with
`K23ExchCounts C T r bx σ`, the memory with every `num_tokens_per_rank` cell set to `2^31` still has
it (the exchange cells are local cells of a CTA `bx ≥ 1` thread), it holds the input counts
`n = 2^31` (`K23IInput`), and those counts break `K23SmCountRange` at every `N ≥ 1`. -/
theorem k23Sm_exch_not_range {C T r bx N : Nat} (hN : 0 < N) {σ : DistState} (hx : K23ExchCounts C T r bx σ) :
    K23ExchCounts C T r bx (k23SmSetNT (2^31) σ) ∧
      K23IInput N (fun _ _ => 2^31) (k23SmSetNT (2^31) σ) ∧ ¬ K23SmCountRange N (fun _ _ => 2^31) := by
  obtain ⟨v, hv, hT, hT31⟩ := hx
  refine ⟨⟨v, fun c hc => ?_, hT, hT31⟩, fun s d _ _ => ?_, fun h => ?_⟩
  · have hreg : (exA r bx (32 * (c % 4)) (c / 4)).region ≠ ⟨"num_tokens_per_rank"⟩ := by simp [exA]
    simp only [k23SmSetNT, if_neg hreg]
    exact hv c hc
  · simp [k23SmSetNT, Layout.numTokensPerRankAddr]
  · have h0 := h 0 hN
    have h1 : 2^31 ≤ ∑ s ∈ Finset.range N, (fun _ _ => (2^31 : Nat)) s 0 := by
      rw [Finset.sum_const, Finset.card_range, smul_eq_mul]; nlinarith
    omega

/-! ## 2. One own step with its history positions -/

/-- CANDIDATE. **`k23_own_step` with the history.** As round 92 C's `k23_own_step`; besides, the
history grows, the thread's segment occurrence is at the old history length, and the fired event is
at a later position. -/
theorem k23Sm_step (e : Dist.Launch Unit) {σ : DistState} {sched : Schedule}
    {c : Config (Except String Cursor)} (run : Run (k23L2 e) ((k23L2 e).initial σ) sched c)
    {r tx : Nat} (hr : r < 2) (htx : tx < 128) {p : Cursor}
    (hpc : c.pc (genAgent r 0 tx) = some (.ready (.ok p)))
    {x : Emission} {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor}
    (hn : ((k23L2 e).program (genAgent r 0 tx)).next (.ok p) c.mem = .emitGroup x [] k)
    (hown : x.actor.within (genAgent r 0 tx)) (hacc : x.event.AccessibleBy (k23L2 e).symm x.actor)
    (hf : ∀ s : Machine, s.trace = c.trace → s.pending = c.pending →
      (∀ q, ¬ QB q → s.mem.cell q = c.mem.cell q) →
      ∃ mem pend v, Fire (k23L2 e) s x mem pend v) :
    ∃ sched' c' v, Run (k23L2 e) ((k23L2 e).initial σ) sched' c' ∧
      c'.trace = c.trace ++ [(x.actor, x.event)] ∧ c'.pc (genAgent r 0 tx) = some (.ready (k [v])) ∧
      (∀ b, b ≠ genAgent r 0 tx → c'.pc b = c.pc b) ∧
      (∃ s : Machine, s.trace = c.trace ∧ (∀ q, ¬ QB q → s.mem.cell q = c.mem.cell q) ∧
        ∃ pend, Fire (k23L2 e) s x c'.mem pend v) ∧
      (∃ ext, c'.history = c.history ++ ext) ∧
      (c'.history[c.history.length]? >>= Occurrence.program?) = some (genAgent r 0 tx) ∧
      ∃ ia, c.history.length < ia ∧ (c'.history[ia]? >>= Occurrence.event?) = some (x.actor, x.event) := by
  have hN : (2 : Nat) < int32Limit := by unfold int32Limit; omega
  obtain ⟨c₁, st1, hp1, ht1, hpe1, ho1⟩ := genK23_segment_step k23N2Plan (k23N2Env e) k23Mem2 hN run hr
    (by omega) htx hpc hn
  have hm1 : ∀ q, ¬ QB q → c₁.mem.cell q = c.mem.cell q := fun q hq => k23_seg_frame e run st1 hpc hq
  obtain ⟨R, W, hh1⟩ := k23F_seg_hist st1 hpc
  obtain ⟨mem, pend, v, hfire⟩ := hf c₁.toMachine ht1 hpe1 hm1
  obtain ⟨c₂, st2, ht2, hm2, -, hp2, ho2⟩ := genK23_fire1_step k23N2Plan (k23N2Env e) k23Mem2 hN
    (Run.k23_snoc run st1) hp1 hown hacc hfire
  obtain ⟨ext2, hh2⟩ := st2.keeps.1
  obtain ⟨ia, hia1, hia⟩ := k23F_hist_event hh2 (by show c₂.trace = c₁.trace ++ _; exact ht2)
  refine ⟨_, c₂, v, Run.k23_snoc (Run.k23_snoc run st1) st2, by rw [ht2, ht1], hp2,
    fun b hb => (ho2 b hb).trans (ho1 b hb), ⟨c₁.toMachine, ht1, hm1, pend, by rw [hm2]; exact hfire⟩,
    ⟨[.segment (genAgent r 0 tx) R W] ++ ext2, by rw [hh2, hh1, List.append_assoc]⟩, ?_, ia, ?_, hia⟩
  · rw [hh2, hh1]
    exact k23F_bind_ext (by simp [Occurrence.program?])
  · rw [hh1, List.length_append, List.length_singleton] at hia1; omega

/-! ## 3. Counting and trace predicates -/

theorem k23Sm_val_snoc_ne (init : Counter → Nat) (tr : Trace) (x : Agent × Event) (c : Counter)
    (hx : ∀ b, x.2.bump? = some b → b.counter ≠ c) : Counter.value init (tr ++ [x]) c = Counter.value init tr c := by
  have hv : Counter.value init (tr ++ [x]) c =
      match x.2.bump? with
      | some b => if b.counter = c then b.op.apply (Counter.value init tr c) b.amount
        else Counter.value init tr c
      | none => Counter.value init tr c := by
    unfold Counter.value; rw [List.foldl_append]; rfl
  rw [hv]
  cases hb : x.2.bump? with
  | none => rfl
  | some b => simp [hx b hb]

theorem k23Sm_val_none (init : Counter → Nat) (c : Counter) :
    ∀ tr : Trace, (∀ x ∈ tr, ∀ b, x.2.bump? = some b → b.counter ≠ c) → Counter.value init tr c = init c := by
  intro tr
  induction tr using List.reverseRecOn with
  | nil => intro _; rfl
  | append_singleton tr x ih =>
    intro h
    rw [k23Sm_val_snoc_ne init tr x c (h x (by simp)), ih (fun y hy => h y (by simp [hy]))]

theorem k23Sm_val_snoc_arr74 (init : Counter → Nat) (tr : Trace) (tx : Nat) :
    Counter.value init (tr ++ [(genAgent 0 0 tx, SyncCut.half ⟨0, [0]⟩ 128 0)]) (c114 0 0) =
      Counter.value init tr (c114 0 0) + 1 := by
  simp only [Counter.value, List.foldl_append, List.foldl_cons, List.foldl_nil, half0_eq, Event.bump?]
  rw [if_pos trivial]
  rfl

/-- The trace predicate of phases C and D: every entry is by a CTA 0 thread. -/
def K23SmC0 (tr : Trace) : Prop := ∀ y ∈ tr, cta0Agent y.1 = Bool.true

/-- No entry bumps the CTA 0 phase object of rank `0`. -/
def K23SmNoPh (tr : Trace) : Prop := ∀ y ∈ tr, ∀ b, y.2.bump? = some b → b.counter ≠ c114 0 0

theorem k23Sm_c0_snoc {tr : Trace} {r tx : Nat} {ev : Event} (h : K23SmC0 tr) :
    K23SmC0 (tr ++ [(genAgent r 0 tx, ev)]) := fun y hy => by
  rcases List.mem_append.1 hy with hy | hy
  · exact h y hy
  · rw [List.mem_singleton.1 hy]; rfl

theorem k23Sm_noPh_snoc {tr : Trace} {x : Agent × Event} (h : K23SmNoPh tr)
    (hx : ∀ b, x.2.bump? = some b → b.counter ≠ c114 0 0) : K23SmNoPh (tr ++ [x]) := fun y hy => by
  rcases List.mem_append.1 hy with hy | hy
  · exact h y hy
  · rw [List.mem_singleton.1 hy]; exact hx

/-- `K23LinkB` of a trace whose entries are all by CTA 0 threads: no CTA `bx ≥ 1` thread has an
entry. -/
theorem k23Sm_linkB {tr : Trace} (h : K23SmC0 tr) (N : Nat) : K23LinkB N tr := by
  intro r bx tx _ h1 _ _
  have : ownOf (genAgent r bx tx) tr = [] := by
    unfold ownOf
    rw [List.filter_eq_nil_iff]
    intro y hy he
    have hc := h y hy
    rw [of_decide_eq_true he] at hc
    cases bx with
    | zero => omega
    | succ b => simp [genAgent, cta0Agent] at hc
  rw [this]; exact List.nil_prefix

theorem k23Sm_idx {h : History} {x : Agent × Event} (hx : x ∈ h.filterMap Occurrence.event?) :
    ∃ i : Nat, (h[i]? >>= Occurrence.event?) = some x := by
  obtain ⟨o, ho, hox⟩ := List.mem_filterMap.1 hx
  obtain ⟨k, hk, rfl⟩ := List.getElem_of_mem ho
  exact ⟨k, by rw [List.getElem?_eq_getElem hk]; exact hox⟩

/-- Bounded `barrier_signal` words: every global `barrier_signal` cell is a `nat` cell of at most
`k`. -/
def K23SmWB (k : Nat) (m : DistState) : Prop := ∀ q, ¬ QB q → ∃ n, n ≤ k ∧ m.cell q = .of .nat n

theorem k23Sm_wb_keep {k : Nat} {m m' : DistState} (h : K23SmWB k m) (hm : ∀ q, ¬ QB q → m'.cell q = m.cell q) :
    K23SmWB k m' := fun q hq => by rw [hm q hq]; exact h q hq

theorem k23Sm_wb_mono {k k' : Nat} {m : DistState} (h : K23SmWB k m) (hk : k ≤ k') : K23SmWB k' m := fun q hq => by
  obtain ⟨n, hn, e⟩ := h q hq; exact ⟨n, by omega, e⟩

/-- Shared tactic for "this event bumps no CTA 0 phase object of rank `0`". -/
macro "k23Sm_nb" : tactic => `(tactic| (intro b hb; simp [Event.bump?, BlocksCut.half, BlocksCut.wordRelease,
  BlocksCut.arrivalMode, BlocksCut.counter] at hb <;> (try subst hb) <;>
  simp [c114, SyncCut.phaseObject, BlocksCut.counter]))

/-! ## 4. Phase C with positions, word bounds and stores -/

/-- CANDIDATE. **Round 92 C's `genK23_N2_cta0_arr70_lt` with more output**: the same four steps,
with the bound of the words (one more), the trace growth (entries of the thread that bump no phase
object), the `DD:66` store in the trace and the `DD:70` return cursor. -/
theorem genK23Sm_arr70_lt (e : Dist.Launch Unit) (hsym : K23Symm e) {sched : Schedule}
    {c : Config (Except String Cursor)}
    (run : Run (k23L2 e) ((k23L2 e).initial (sigNat (itrBool oneMem))) sched c) {k : Nat} (hW : K23SmWB k c.mem)
    {r tx : Nat} (hr : r < 2) (hlt : tx < 2) {σA σB : DistState}
    (hpc : c.pc (genAgent r 0 tx) = some (.ready (.ok (q65 (factFrame 2 2 1 1 1 r tx σA none) σB)))) :
    ∃ sched' c', Run (k23L2 e) ((k23L2 e).initial (sigNat (itrBool oneMem))) sched' c' ∧ K23SmWB (k + 1) c'.mem ∧
      Counter.value (k23L2 e).initialCount c'.trace (BlocksCut.counter 0) =
        Counter.value (k23L2 e).initialCount c.trace (BlocksCut.counter 0) + 1 ∧
      (∃ σC σD : DistState, c'.pc (genAgent r 0 tx) = some (.ready (.ok (q70lt (factFrame 2 2 1 1 1 r tx σA none) σB
        σC σD (.integer (Int32.ofInt 1).toInt))))) ∧
      (∀ b, b ≠ genAgent r 0 tx → c'.pc b = c.pc b) ∧ c.trace <+: c'.trace ∧
      (∀ y ∈ c'.trace, y ∈ c.trace ∨ (y.1 = genAgent r 0 tx ∧ ∀ b, y.2.bump? = some b → b.counter ≠ c114 0 0)) ∧
      ∃ q, (genAgent r 0 tx, Event.access .store q .plain) ∈ c'.trace := by
  have htx : tx < 128 := by omega
  have hE : (2 : Nat) < 2^31 := by norm_num
  have hw1 : -2^31 < (Int32.ofInt 1).toInt := by decide
  have h3 := genK23_dd66_next k23N2Plan (k23N2Env e) k23Mem2 (E := 2) (C := 1) (A := 1) (T := 1) hr htx hlt σA σB c.mem
    (k23_nt_one e run (.inl rfl) tx)
  obtain ⟨sc1, c1, v1, run1, ht1, hp1, ho1, s1, -, hm1, pd1, hf1⟩ := k23_own_step e run hr htx hpc h3
    (by simp [genAgent, Agent.within])
    (fun _ _ _ hk => by simp [Event.accesses] at hk; rw [hk.2.1]; exact k23_acc_global e hsym _ _ _ _)
    (fun s _ _ _ => ⟨_, _, _, Fire.store (l := k23L2 e) (s := s) (genAgent r 0 tx) _ _ _⟩)
  have hW1 : K23SmWB k c1.mem := k23Sm_wb_keep hW fun q hq =>
    (k23_fire_keep hf1 (fun q hq h => by
      simp [Event.writeCells] at h; rw [h] at hq; exact hq (.inr (by simp))) hq).trans (hm1 q hq)
  have h4 := genK23_cta0_dd67_st k23N2Plan (k23N2Env e) k23Mem2 (C := 1) (A := 1) (T := 1) (z66 := 1) hr htx hlt
    (le_refl 2) hE (q65 (factFrame 2 2 1 1 1 r tx σA none) σB) rfl σA σB c.mem c1.mem
    (k23_nt_one e run1 (.inr rfl) _) hw1
  obtain ⟨sc2, c2, v2, run2, ht2, hp2, ho2, s2, -, hm2, pd2, hf2⟩ := k23_own_step e run1 hr htx hp1 h4
    (by simp [genAgent, Agent.within])
    (fun _ _ _ hk => by simp [Event.accesses] at hk; rw [hk.2.1]; exact k23_acc_global e hsym _ _ _ _)
    (fun s _ _ _ => ⟨_, _, _, Fire.store (l := k23L2 e) (s := s) (genAgent r 0 tx) _ _ _⟩)
  have hW2 : K23SmWB k c2.mem := k23Sm_wb_keep hW1 fun q hq =>
    (k23_fire_keep hf2 (fun q hq h => by
      simp [Event.writeCells] at h; rw [h] at hq; exact hq (.inr (by simp))) hq).trans (hm2 q hq)
  have h5 := genK23_dd68_last_lt k23N2Plan (k23N2Env e) k23Mem2 (C := 1) (A := 1) (T := 1) hr htx hlt hE
    σA σB c.mem c1.mem c2.mem (z66 := 1) (v := 0) (by norm_num) hw1 (Int32.toInt_lt _)
  have hqW : ¬ QB (BlocksCut.wordOn (view r "barrier_signal" [2]).base 1 r tx) := by
    simp [QB, BlocksCut.wordOn, view]
  obtain ⟨n, hnk, hn⟩ := hW2 _ hqW
  obtain ⟨sc3, c3, v3, run3, ht3, hp3, ho3, s3, hs3, hm3, pd3, hf3⟩ := k23_own_step e run2 hr htx hp2 h5
    (by simp [genAgent, Agent.within])
    (fun _ _ _ hk => by
      simp [BlocksCut.wordRelease, Event.accesses, Bump.accesses] at hk; rw [hk.2.1]
      exact k23_acc_global e hsym _ _ _ _)
    (fun s _ _ hms => ⟨_, _, _, Fire.bump (l := k23L2 e) (s := s) (genAgent r 0 tx)
      ⟨.word (BlocksCut.wordOn (view r "barrier_signal" [2]).base 1 r tx), .add, 1, .atomic .sys .release⟩ n
      (fun _ => by simp [Machine.count?, hms _ hqW, hn])⟩)
  have hW3 : K23SmWB (k + 1) c3.mem := by
    intro q hq
    by_cases hqe : q = BlocksCut.wordOn (view r "barrier_signal" [2]).base 1 r tx
    · subst hqe
      obtain ⟨old, hold, hc⟩ := k23_fire_word_cell hf3
      have hon : old = n := by
        have h' : s3.count? (k23L2 e).initialCount (.word (BlocksCut.wordOn (view r "barrier_signal" [2]).base 1 r tx)) =
            some n := by simp [Machine.count?, hm3 _ hqW, hn]
        rw [h'] at hold; exact (Option.some.inj hold).symm
      exact ⟨old + 1, by omega, hc⟩
    · rw [Fire.cell_frame hf3 (fun h => hqe (by
          simp only [BlocksCut.wordRelease, Event.writeCells, Set.mem_setOf_eq, Counter.word.injEq] at h
          exact h.symm)), hm3 q hq]
      obtain ⟨n', h1, h2⟩ := hW2 q hq
      exact ⟨n', by omega, h2⟩
  have h6 := genK23_dd70_arrive_lt k23N2Plan (k23N2Env e) k23Mem2 (E := 2) (C := 1) (A := 1) (T := 1) hr htx hlt
    σA σB c2.mem c3.mem (.integer (Int32.ofInt 1).toInt) (bx0 Bool.true).tail.tail.tail
  obtain ⟨sc4, c4, v4, run4, ht4, hp4, ho4, s4, -, hm4, pd4, hf4⟩ := k23_own_step e run3 hr htx hp3 h6
    (by simp [genAgent, Agent.within])
    (by simp [BlocksCut.half, Event.AccessibleBy, Event.accesses, Bump.accesses, BlocksCut.counter])
    (fun s _ _ _ => ⟨_, _, _, Fire.bump (l := k23L2 e) (s := s) (genAgent r 0 tx) _ _ (fun _ => rfl)⟩)
  refine ⟨sc4, c4, run4, k23Sm_wb_keep hW3 fun q hq =>
    (k23_fire_keep hf4 (fun q _ => k23_half_noWrite Bool.true 2 q) hq).trans (hm4 q hq), ?_,
    ⟨c2.mem, c3.mem, hp4⟩, fun b hb => ((ho4 b hb).trans (ho3 b hb)).trans ((ho2 b hb).trans (ho1 b hb)),
    by rw [ht4, ht3, ht2, ht1]; simp only [List.append_assoc]; exact List.prefix_append _ _, ?_, ?_⟩
  · simp only [ht4, ht3, ht2, ht1]
    simp [Counter.value, List.foldl_append, Event.bump?, BlocksCut.half, BlocksCut.wordRelease, BlocksCut.counter,
      BlocksCut.arrivalMode]
    rfl
  · intro y hy
    rw [ht4, ht3, ht2, ht1] at hy
    simp only [List.mem_append, List.mem_singleton] at hy
    rcases hy with (((hy | rfl) | rfl) | rfl) | rfl
    · exact .inl hy
    all_goals exact .inr ⟨rfl, by k23Sm_nb⟩
  · exact ⟨⟨.global tx, ⟨"per_rank_buffer"⟩, r * 2 + tx⟩, by rw [ht4, ht3, ht2, ht1]; simp⟩

/-- The phase C position of a CTA 0 thread `x` at `N = 2`: at its `DD:70` return cursor. -/
def K23SmAt70 (c : Config (Except String Cursor)) (x : Nat × Nat) : Prop :=
  (2 ≤ x.2 → ∃ σA σB σC, c.pc (genAgent x.1 0 x.2) =
    some (.ready (.ok (q70ge (factFrame 2 2 1 1 1 x.1 x.2 σA none) σB σC)))) ∧
  (x.2 < 2 → ∃ σA σB σC σD, c.pc (genAgent x.1 0 x.2) =
    some (.ready (.ok (q70lt (factFrame 2 2 1 1 1 x.1 x.2 σA none) σB σC σD (.integer (Int32.ofInt 1).toInt)))))

/-- CANDIDATE. **Phase C again** (round 92 C's `genK23_N2_phaseC`, with more output): every thread
of `zs` is at its `DD:70` return cursor (both `tx < 2` and `tx ≥ 2`), the words are bounded by
`|zs|`, the trace is by CTA 0 threads and bumps no rank-0 CTA 0 phase object, and each thread
`tx < 2` of `zs` has its `DD:66` store in the trace. -/
theorem genK23Sm_phaseC (e : Dist.Launch Unit) (hsym : K23Symm e) : ∀ zs : List (Nat × Nat), zs.Nodup →
    (∀ z ∈ zs, z.1 < 2 ∧ z.2 < 128) →
    ∃ sched c, Run (k23L2 e) ((k23L2 e).initial (sigNat (itrBool oneMem))) sched c ∧ K23SmWB zs.length c.mem ∧
      Counter.value (k23L2 e).initialCount c.trace (BlocksCut.counter 0) = 256 + zs.length ∧
      (∀ z ∈ zs, K23SmAt70 c z) ∧
      (∀ x ∈ k23All, x ∉ zs → ∃ σA σB, c.pc (genAgent x.1 0 x.2) =
        some (.ready (.ok (q65 (factFrame 2 2 1 1 1 x.1 x.2 σA none) σB)))) ∧
      K23SmC0 c.trace ∧ K23SmNoPh c.trace ∧
      ∀ z ∈ zs, z.2 < 2 → ∃ q, (genAgent z.1 0 z.2, Event.access .store q .plain) ∈ c.trace
  | [], _, _ => by
    obtain ⟨sched, c, run, htr, hq, -, hm⟩ := genK23_N2_phaseB_all e (sigNat (itrBool oneMem))
    refine ⟨sched, c, run, fun q hq => ⟨0, le_refl _, by rw [hm q hq]; simp [sigNat, qb_region hq]⟩, ?_,
      fun _ h => absurd h List.not_mem_nil,
      fun x hx _ => hq x.1 x.2 (mem_k23All.1 hx).1 (mem_k23All.1 hx).2, ?_, ?_, fun _ h => absurd h List.not_mem_nil⟩
    · rw [htr, k23_val_rets, k23_val_arrs, k23L2_init0, k23All_length]; rfl
    · intro y hy
      rw [htr] at hy
      simp only [List.mem_append, List.mem_reverse, List.mem_map] at hy
      rcases hy with ⟨x, -, rfl⟩ | ⟨x, -, rfl⟩ <;> rfl
    · intro y hy
      rw [htr] at hy
      simp only [List.mem_append, List.mem_reverse, List.mem_map] at hy
      rcases hy with ⟨x, -, rfl⟩ | ⟨x, -, rfl⟩
      · simp only [k23Arr61]; k23Sm_nb
      · simp only [k23Ret61]; k23Sm_nb
  | z :: zs, hd, hb => by
    obtain ⟨hz, hd'⟩ := List.nodup_cons.1 hd
    obtain ⟨sched, c, run, hW, hv, hq, hw, hC0, hNP, hst⟩ :=
      genK23Sm_phaseC e hsym zs hd' (fun y hy => hb y (List.mem_cons_of_mem _ hy))
    obtain ⟨hr, htx⟩ := hb z List.mem_cons_self
    obtain ⟨σA, σB, hpc⟩ := hw z (mem_k23All.2 ⟨hr, htx⟩) hz
    have hne : ∀ y : Nat × Nat, y ≠ z → genAgent y.1 0 y.2 ≠ genAgent z.1 0 z.2 := fun y hy he => by
      obtain ⟨e1, -, e3⟩ := genAgent_inj he
      exact hy (Prod.ext e1 e3)
    have key : ∃ sched' c', Run (k23L2 e) ((k23L2 e).initial (sigNat (itrBool oneMem))) sched' c' ∧
        K23SmWB (zs.length + 1) c'.mem ∧
        Counter.value (k23L2 e).initialCount c'.trace (BlocksCut.counter 0) =
          Counter.value (k23L2 e).initialCount c.trace (BlocksCut.counter 0) + 1 ∧
        K23SmAt70 c' z ∧ (∀ b, b ≠ genAgent z.1 0 z.2 → c'.pc b = c.pc b) ∧ c.trace <+: c'.trace ∧
        (∀ y ∈ c'.trace, y ∈ c.trace ∨ (y.1 = genAgent z.1 0 z.2 ∧ ∀ b, y.2.bump? = some b → b.counter ≠ c114 0 0)) ∧
        (z.2 < 2 → ∃ q, (genAgent z.1 0 z.2, Event.access .store q .plain) ∈ c'.trace) := by
      by_cases hlt : z.2 < 2
      · obtain ⟨sched', c', run', hW', hv', hp', ho', hpre, htr', hst'⟩ := genK23Sm_arr70_lt e hsym run hW hr hlt hpc
        exact ⟨sched', c', run', hW', hv', ⟨fun h => absurd h (by omega), fun _ => ⟨σA, σB, hp'⟩⟩, ho', hpre, htr',
          fun _ => hst'⟩
      · obtain ⟨sched', c', run', ht', hp', ho', hm'⟩ := genK23_N2_cta0_arr70_ge e run hr htx (by omega) hpc
        refine ⟨sched', c', run', k23Sm_wb_mono (k23Sm_wb_keep hW hm') (by omega), by rw [ht', k23_val_snoc_arr70],
          ⟨fun _ => ⟨σA, σB, c.mem, hp'⟩, fun h => absurd h hlt⟩, ho', by rw [ht']; exact List.prefix_append _ _, ?_,
          fun h => absurd h hlt⟩
        intro y hy
        rw [ht'] at hy
        rcases List.mem_append.1 hy with hy | hy
        · exact .inl hy
        · rw [List.mem_singleton.1 hy]; exact .inr ⟨rfl, by k23Sm_nb⟩
    obtain ⟨sched', c', run', hW', hv', hp', ho', hpre, htr', hst'⟩ := key
    have hpcEq : ∀ y : Nat × Nat, y ≠ z → c'.pc (genAgent y.1 0 y.2) = c.pc (genAgent y.1 0 y.2) :=
      fun y hy => ho' _ (hne y hy)
    refine ⟨sched', c', run', by simpa using hW', by rw [hv', hv, List.length_cons]; omega, ?_, ?_, ?_, ?_, ?_⟩
    · intro y hy
      rcases List.mem_cons.1 hy with rfl | hy
      · exact hp'
      · have hyz : y ≠ z := fun h => hz (h ▸ hy)
        obtain ⟨a1, a2⟩ := hq y hy
        exact ⟨fun h => by rw [hpcEq y hyz]; exact a1 h, fun h => by rw [hpcEq y hyz]; exact a2 h⟩
    · intro x hx hxn
      rw [hpcEq x (fun h => hxn (h ▸ List.mem_cons_self))]
      exact hw x hx (fun h => hxn (List.mem_cons_of_mem _ h))
    · intro y hy
      rcases htr' y hy with hy | ⟨e1, -⟩
      · exact hC0 y hy
      · rw [e1]; rfl
    · intro y hy
      rcases htr' y hy with hy | ⟨-, e2⟩
      · exact hNP y hy
      · exact e2
    · intro y hy hy2
      rcases List.mem_cons.1 hy with rfl | hy
      · exact hst' hy2
      · obtain ⟨q, hq'⟩ := hst y hy hy2
        exact ⟨q, hpre.subset hq'⟩

end VeriTile.Bench.DeepEP.GeneratedK23
