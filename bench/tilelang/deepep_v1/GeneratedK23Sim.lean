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
applies it. The proof of `genK23I2_fold74` applies `genK23I2_hb0` at `k = 0` to an arrival and the
return it finds in the run, so on this run that `hb0` instance is reached too; a separate theorem
stating the premises of `genK23I2_hb74` on this run (with the arrival position and the count of
earlier arrivals) is not given here.

**Not done here (round 91E item 1).** No step simulation: the value premises `hout`
(`K23ICta0Out`) and `hch` (`K23IChanOut`) of `k23Wrap_implementsAll_mapped` stay premises, and its
twin without them is not stated. `hch` needs a premise beyond the count range: the generated
`DD:113` store writes the int32 truncation of the elected lane's exchange cell, which no K23 step
writes, so `channel_prefix_matrix` equals the per-channel `is_token_in_rank` count only if the
exchange cells hold those counts (the value equation of DL-158 `WarpShuffle.Faithful`), which
`K23ExchCounts` does not say.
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
  BlocksCut.arrivalMode, BlocksCut.counter, SyncCut.half, ld72Ev] at hb <;> (try subst hb) <;>
  simp [c114, SyncCut.phaseObject, BlocksCut.counter]))

/-! ## 4. Phase C with positions, word bounds and stores -/

/-- Round 92 C's premise "every region is symmetric", restored here after the merge of the 89G
branch, whose round 93 C replaced it in `GeneratedK23Nv3.lean` by the weaker `K23SymmUsed` and
changed `k23_acc_global` to take the symmetry of one region. This file's statements keep it. -/
def K23Symm (e : Dist.Launch Unit) : Prop := ∀ g, e.symm g = Bool.true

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
    (fun _ _ _ hk => by simp [Event.accesses] at hk; rw [hk.2.1]; exact k23_acc_global e _ _ _ _ (hsym _))
    (fun s _ _ _ => ⟨_, _, _, Fire.store (l := k23L2 e) (s := s) (genAgent r 0 tx) _ _ _⟩)
  have hW1 : K23SmWB k c1.mem := k23Sm_wb_keep hW fun q hq =>
    (k23_fire_keep hf1 (fun q hq h => by
      simp [Event.writeCells] at h; rw [h] at hq; exact hq (.inr (by simp))) hq).trans (hm1 q hq)
  have h4 := genK23_cta0_dd67_st k23N2Plan (k23N2Env e) k23Mem2 (C := 1) (A := 1) (T := 1) (z66 := 1) hr htx hlt
    (le_refl 2) hE (q65 (factFrame 2 2 1 1 1 r tx σA none) σB) rfl σA σB c.mem c1.mem
    (k23_nt_one e run1 (.inr rfl) _) hw1
  obtain ⟨sc2, c2, v2, run2, ht2, hp2, ho2, s2, -, hm2, pd2, hf2⟩ := k23_own_step e run1 hr htx hp1 h4
    (by simp [genAgent, Agent.within])
    (fun _ _ _ hk => by simp [Event.accesses] at hk; rw [hk.2.1]; exact k23_acc_global e _ _ _ _ (hsym _))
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
      exact k23_acc_global e _ _ _ _ (hsym _))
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

/-! ## 5. Phase D: the `DD:70` returns, the patched `73` loads and the patched `74` arrivals of rank 0 -/

theorem k23Sm_fire_load {P : Type} {l : Launch P} {s : Machine} {a : Agent} {p : Addr} {m : Dist.Mode}
    {mem : DistState} {pend : List Outstanding} {v : Option VeriTile.Triton.MemCell}
    (hf : Fire l s ⟨a, .access .load p m, .noValue⟩ mem pend v) : v = some (s.mem.cell p) ∧ mem = s.mem := by
  cases hf; exact ⟨rfl, rfl⟩

/-- The patched `73` load continuation runs on a `nat` word below `2^32`. -/
theorem k23Sm_k72_nat (q : Cursor) {n : Nat} (hn : n < 2^32) :
    k72 q [some (.of .nat n)] = .ok {q with todo := asg73 (MemCut.literal (BitVec.ofNat 32 n).toInt) :: q.todo} := by
  have h1 : (VeriTile.Triton.MemCell.of .nat n).readAs .int = none := rfl
  have h2 : (VeriTile.Triton.MemCell.of .nat n).readAs .nat = some n := VeriTile.Triton.MemCell.readAs_of_same _ _
  have hv : MemCut.loadValue (.of .nat n) = .ok (MemCut.literal (BitVec.ofNat 32 n).toInt) := by
    unfold MemCut.loadValue; rw [h1, h2]; simp only []; rw [if_pos hn]
  simp only [k72, hv]; rfl

/-- The position of CTA 0 thread `tx` of rank `0` after its patched `74` arrival. -/
def K23SmAt74 (c : Config (Except String Cursor)) (tx : Nat) : Prop :=
  (2 ≤ tx → ∃ σA σB σC σ4 σ5, c.pc (genAgent 0 0 tx) = some (.ready (.ok
    (q74ge 2 2 1 1 0 tx (genLib k23N2Plan 2 2 1 1 0 0 tx) (factFrame 2 2 1 1 1 0 tx σA none) σB σC σ4 σ5)))) ∧
  (tx < 2 → ∃ σA σB σC σD : DistState, ∃ x : Expr.Scalar, ∃ σ4 σ5 : DistState, c.pc (genAgent 0 0 tx) = some (.ready (.ok
    (q74lt 2 2 1 1 0 tx (genLib k23N2Plan 2 2 1 1 0 0 tx) (factFrame 2 2 1 1 1 0 tx σA none) σB σC σD x σ4 σ5))))

/-- CANDIDATE. **One CTA 0 thread of rank `0` from its `DD:70` return cursor through its patched `74`
arrival.** With the rendezvous counter at `512`, it fires its `DD:70` return (the wait fires), for
`tx < 2` its patched `73` acquire load (the word is a `nat` of at most `256`, so the continuation
runs) and its patched `74` arrival. The phase object `c114 0 0` gains one; the counter, the words
and the other threads are unchanged. -/
theorem genK23Sm_thr74 (e : Dist.Launch Unit) (hsym : K23Symm e) {sched : Schedule}
    {c : Config (Except String Cursor)}
    (run : Run (k23L2 e) ((k23L2 e).initial (sigNat (itrBool oneMem))) sched c) (hW : K23SmWB 256 c.mem)
    (hv : Counter.value (k23L2 e).initialCount c.trace (BlocksCut.counter 0) = 512)
    {tx : Nat} (htx : tx < 128) (hat : K23SmAt70 c (0, tx)) :
    ∃ sched' c', Run (k23L2 e) ((k23L2 e).initial (sigNat (itrBool oneMem))) sched' c' ∧ K23SmWB 256 c'.mem ∧
      Counter.value (k23L2 e).initialCount c'.trace (BlocksCut.counter 0) = 512 ∧
      Counter.value (k23L2 e).initialCount c'.trace (c114 0 0) =
        Counter.value (k23L2 e).initialCount c.trace (c114 0 0) + 1 ∧
      K23SmAt74 c' tx ∧ (∀ b, b ≠ genAgent 0 0 tx → c'.pc b = c.pc b) ∧ c.trace <+: c'.trace ∧
      ∀ y ∈ c'.trace, y ∈ c.trace ∨ y.1 = genAgent 0 0 tx := by
  have hr : (0 : Nat) < 2 := by norm_num
  -- the `DD:70` return, at the cursor of either kind
  have ret : ∀ {p : Cursor} {k : List (Option VeriTile.Triton.MemCell) → Except String Cursor},
      c.pc (genAgent 0 0 tx) = some (.ready (.ok p)) →
      ((k23L2 e).program (genAgent 0 0 tx)).next (.ok p) c.mem =
        .emitGroup ⟨genAgent 0 0 tx, .wait (BlocksCut.counter 0) .ge 512 .plain, .noValue⟩ [] k →
      ∃ sched' c' v, Run (k23L2 e) ((k23L2 e).initial (sigNat (itrBool oneMem))) sched' c' ∧
        c'.trace = c.trace ++ [(genAgent 0 0 tx, .wait (BlocksCut.counter 0) .ge 512 .plain)] ∧
        c'.pc (genAgent 0 0 tx) = some (.ready (k [v])) ∧ (∀ b, b ≠ genAgent 0 0 tx → c'.pc b = c.pc b) ∧
        ∀ q, ¬ QB q → c'.mem.cell q = c.mem.cell q := by
    intro p k hpc h1
    obtain ⟨sc1, c1, v1, run1, ht1, hp1, ho1, s1, -, hm1, pd1, hf1⟩ := k23_own_step e run hr htx hpc h1
      (by simp [genAgent, Agent.within])
      (by simp [Event.AccessibleBy, Event.accesses, BlocksCut.counter])
      (fun s hts _ _ => ⟨_, _, _, Fire.wait (l := k23L2 e) (s := s) (genAgent 0 0 tx) (BlocksCut.counter 0) .ge 512
        .plain _ rfl (show 512 ≤ Counter.value (k23L2 e).initialCount s.trace (BlocksCut.counter 0) by
          rw [hts, hv])⟩)
    exact ⟨sc1, c1, v1, run1, ht1, hp1, ho1, fun q hq =>
      (k23_fire_keep hf1 (fun q _ h => by simp [Event.writeCells] at h) hq).trans (hm1 q hq)⟩
  by_cases hlt : tx < 2
  · obtain ⟨σA, σB, σC, σD, hpc⟩ := hat.2 hlt
    have h1 := genK23_dd70_return_lt k23N2Plan (k23N2Env e) k23Mem2 (N := 2) (E := 2) (C := 1) (A := 1) (T := 1)
      (r := 0) (tx := tx) hr htx σA σB σC σD c.mem (.integer (Int32.ofInt 1).toInt)
    rw [k23_half70_ret] at h1
    obtain ⟨sc1, c1, v1, run1, ht1, hp1, ho1, hm1⟩ := ret hpc h1
    have hp1' : c1.pc (genAgent 0 0 tx) = some (.ready (.ok (q71lt (factFrame 2 2 1 1 1 0 tx σA none) σB σC σD
        (.integer (Int32.ofInt 1).toInt) c.mem))) := hp1
    have hW1 : K23SmWB 256 c1.mem := k23Sm_wb_keep hW hm1
    have h2 := genK23_ld72_next k23N2Plan (k23N2Env e) k23Mem2 (N := 2) (E := 2) (C := 1) (A := 1) (T := 1)
      (r := 0) (tx := tx) hr htx hlt σA σB σC σD c.mem c1.mem (.integer (Int32.ofInt 1).toInt)
    have hqL : ¬ QB (⟨.global 0, ⟨"barrier_signal"⟩, tx⟩ : Addr) := by simp [QB]
    obtain ⟨n, hn256, hn⟩ := hW1 _ hqL
    obtain ⟨sc2, c2, v2, run2, ht2, hp2, ho2, s2, -, hm2, pd2, hf2⟩ := k23_own_step e run1 hr htx hp1' h2
      (by simp [genAgent, Agent.within])
      (fun _ _ _ hk => by simp [ld72Ev, Event.accesses] at hk; rw [hk.2.1]; exact k23_acc_global e _ _ _ _ (hsym _))
      (fun s _ _ _ => ⟨_, _, _, Fire.load (l := k23L2 e) (s := s) (genAgent 0 0 tx) _ _⟩)
    obtain ⟨hv2, hmem2⟩ := k23Sm_fire_load (p := ⟨.global 0, ⟨"barrier_signal"⟩, tx⟩) (m := .atomic .sys .acquire) hf2
    rw [hm2 _ hqL, hn] at hv2
    have hn32 : n < 2^32 := by omega
    obtain ⟨i0, i1⟩ := bv32_range (BitVec.ofNat 32 n)
    have hp2' : c2.pc (genAgent 0 0 tx) = some (.ready (.ok (q73 2 2 1 1 0 tx (genLib k23N2Plan 2 2 1 1 0 0 tx)
        (factFrame 2 2 1 1 1 0 tx σA none) σB σC σD (.integer (Int32.ofInt 1).toInt) c.mem c1.mem
        (MemCut.literal (BitVec.ofNat 32 n).toInt)))) := by
      rw [hp2, hv2, k23Sm_k72_nat _ hn32]; rfl
    have hW2 : K23SmWB 256 c2.mem := k23Sm_wb_keep hW1 fun q hq => by rw [hmem2]; exact hm2 q hq
    have h3 := genK23_sync74_arrive_lt k23N2Plan (k23N2Env e) k23Mem2 (N := 2) (E := 2) (C := 1) (A := 1) (T := 1)
      (r := 0) (tx := tx) hr htx σA σB σC σD c.mem c1.mem c2.mem (.integer (Int32.ofInt 1).toInt) i0 i1
    obtain ⟨sc3, c3, v3, run3, ht3, hp3, ho3, s3, -, hm3, pd3, hf3⟩ := k23_own_step e run2 hr htx hp2' h3
      (by simp [genAgent, Agent.within])
      (by rw [half0_eq]; simp [Event.AccessibleBy, Event.accesses, Bump.accesses, SyncCut.phaseObject])
      (fun s _ _ _ => ⟨_, _, _, Fire.bump (l := k23L2 e) (s := s) (genAgent 0 0 tx) _
        (Counter.value (k23L2 e).initialCount s.trace (c114 0 0)) (fun _ => rfl)⟩)
    refine ⟨sc3, c3, run3, k23Sm_wb_keep hW2 fun q hq =>
        (k23_fire_keep hf3 (fun q _ => k23F_half0_noWrite 0 0 q) hq).trans (hm3 q hq), ?_, ?_,
      ⟨fun h => absurd h (by omega), fun _ => ⟨σA, σB, σC, σD, _, c.mem, c1.mem, hp3⟩⟩,
      fun b hb => (ho3 b hb).trans ((ho2 b hb).trans (ho1 b hb)), ?_, ?_⟩
    · rw [ht3, ht2, ht1, k23Sm_val_snoc_ne _ _ _ _ (by k23Sm_nb), k23Sm_val_snoc_ne _ _ _ _ (by k23Sm_nb),
        k23Sm_val_snoc_ne _ _ _ _ (by k23Sm_nb), hv]
    · rw [ht3, ht2, ht1, k23Sm_val_snoc_arr74, k23Sm_val_snoc_ne _ _ _ _ (by k23Sm_nb),
        k23Sm_val_snoc_ne _ _ _ _ (by k23Sm_nb)]
    · rw [ht3, ht2, ht1]; simp only [List.append_assoc]; exact List.prefix_append _ _
    · intro y hy
      rw [ht3, ht2, ht1] at hy
      simp only [List.mem_append, List.mem_singleton] at hy
      rcases hy with ((hy | rfl) | rfl) | rfl
      · exact .inl hy
      all_goals exact .inr rfl
  · obtain ⟨σA, σB, σC, hpc⟩ := hat.1 (by omega)
    have h1 := genK23_dd70_return_ge k23N2Plan (k23N2Env e) k23Mem2 (N := 2) (E := 2) (C := 1) (A := 1) (T := 1)
      (r := 0) (tx := tx) hr htx σA σB σC c.mem
    rw [k23_half70_ret] at h1
    obtain ⟨sc1, c1, v1, run1, ht1, hp1, ho1, hm1⟩ := ret hpc h1
    have hp1' : c1.pc (genAgent 0 0 tx) = some (.ready (.ok (q71ge (factFrame 2 2 1 1 1 0 tx σA none) σB σC c.mem))) := hp1
    have h3 := genK23_sync74_arrive_ge k23N2Plan (k23N2Env e) k23Mem2 (N := 2) (E := 2) (C := 1) (A := 1) (T := 1)
      (r := 0) (tx := tx) hr htx (by omega) σA σB σC c.mem c1.mem
    obtain ⟨sc3, c3, v3, run3, ht3, hp3, ho3, s3, -, hm3, pd3, hf3⟩ := k23_own_step e run1 hr htx hp1' h3
      (by simp [genAgent, Agent.within])
      (by rw [half0_eq]; simp [Event.AccessibleBy, Event.accesses, Bump.accesses, SyncCut.phaseObject])
      (fun s _ _ _ => ⟨_, _, _, Fire.bump (l := k23L2 e) (s := s) (genAgent 0 0 tx) _
        (Counter.value (k23L2 e).initialCount s.trace (c114 0 0)) (fun _ => rfl)⟩)
    refine ⟨sc3, c3, run3, k23Sm_wb_keep (k23Sm_wb_keep hW hm1) fun q hq =>
        (k23_fire_keep hf3 (fun q _ => k23F_half0_noWrite 0 0 q) hq).trans (hm3 q hq), ?_, ?_,
      ⟨fun _ => ⟨σA, σB, σC, c.mem, c1.mem, hp3⟩, fun h => absurd h hlt⟩,
      fun b hb => (ho3 b hb).trans (ho1 b hb), ?_, ?_⟩
    · rw [ht3, ht1, k23Sm_val_snoc_ne _ _ _ _ (by k23Sm_nb), k23Sm_val_snoc_ne _ _ _ _ (by k23Sm_nb), hv]
    · rw [ht3, ht1, k23Sm_val_snoc_arr74, k23Sm_val_snoc_ne _ _ _ _ (by k23Sm_nb)]
    · rw [ht3, ht1]; simp only [List.append_assoc]; exact List.prefix_append _ _
    · intro y hy
      rw [ht3, ht1] at hy
      simp only [List.mem_append, List.mem_singleton] at hy
      rcases hy with (hy | rfl) | rfl
      · exact .inl hy
      all_goals exact .inr rfl

/-- CANDIDATE. **Phase D.** From `sigNat (itrBool oneMem)`, with every region symmetric, for every
list `ts` of distinct CTA 0 threads of rank `0`, a run takes all 256 CTA 0 threads through phase C
and each thread of `ts` through its `DD:70` return, its patched `73` load (`tx < 2`) and its
patched `74` arrival. The phase object `c114 0 0` counts `|ts|`; the other rank-0 threads are still
at their `DD:70` return cursors; the trace is by CTA 0 threads and holds the `DD:66` store of
thread `(1, 0, 0)`. -/
theorem genK23Sm_phaseD (e : Dist.Launch Unit) (hsym : K23Symm e) : ∀ ts : List Nat, ts.Nodup → (∀ t ∈ ts, t < 128) →
    ∃ sched c, Run (k23L2 e) ((k23L2 e).initial (sigNat (itrBool oneMem))) sched c ∧ K23SmWB 256 c.mem ∧
      Counter.value (k23L2 e).initialCount c.trace (BlocksCut.counter 0) = 512 ∧
      Counter.value (k23L2 e).initialCount c.trace (c114 0 0) = ts.length ∧
      (∀ t ∈ ts, K23SmAt74 c t) ∧ (∀ t, t < 128 → t ∉ ts → K23SmAt70 c (0, t)) ∧ K23SmC0 c.trace ∧
      ∃ q, (genAgent 1 0 0, Event.access .store q .plain) ∈ c.trace
  | [], _, _ => by
    obtain ⟨sched, c, run, hW, hv, hq, -, hC0, hNP, hst⟩ :=
      genK23Sm_phaseC e hsym k23All k23All_nodup (fun x hx => mem_k23All.1 hx)
    refine ⟨sched, c, run, by rw [k23All_length] at hW; exact hW, by rw [hv, k23All_length], ?_,
      fun _ h => absurd h List.not_mem_nil, fun t ht _ => hq (0, t) (mem_k23All.2 ⟨by norm_num, ht⟩), hC0,
      hst (1, 0) (mem_k23All.2 ⟨by norm_num, by norm_num⟩) (by norm_num)⟩
    rw [k23Sm_val_none _ _ _ hNP, k23F_init0 e (by norm_num) (by norm_num)]; rfl
  | t :: ts, hd, hb => by
    obtain ⟨ht, hd'⟩ := List.nodup_cons.1 hd
    obtain ⟨sched, c, run, hW, hv, h114, hq, hw, hC0, hst⟩ :=
      genK23Sm_phaseD e hsym ts hd' (fun y hy => hb y (List.mem_cons_of_mem _ hy))
    have htx := hb t List.mem_cons_self
    obtain ⟨sched', c', run', hW', hv', h114', hat', ho', hpre, htr'⟩ :=
      genK23Sm_thr74 e hsym run hW hv htx (hw t htx ht)
    have hne : ∀ u, u ≠ t → genAgent 0 0 u ≠ genAgent 0 0 t := fun u hu he => hu (genAgent_inj he).2.2
    refine ⟨sched', c', run', hW', hv', by rw [h114', h114, List.length_cons], ?_, ?_, ?_, ?_⟩
    · intro u hu
      rcases List.mem_cons.1 hu with rfl | hu
      · exact hat'
      · have hut : u ≠ t := fun h => ht (h ▸ hu)
        obtain ⟨a1, a2⟩ := hq u hu
        exact ⟨fun h => by rw [ho' _ (hne u hut)]; exact a1 h, fun h => by rw [ho' _ (hne u hut)]; exact a2 h⟩
    · intro u hu hun
      have hut : u ≠ t := fun h => hun (h ▸ List.mem_cons_self)
      obtain ⟨a1, a2⟩ := hw u hu (fun h => hun (List.mem_cons_of_mem _ h))
      exact ⟨fun h => by rw [ho' _ (hne u hut)]; exact a1 h, fun h => by rw [ho' _ (hne u hut)]; exact a2 h⟩
    · intro y hy
      rcases htr' y hy with hy | e1
      · exact hC0 y hy
      · rw [e1]; rfl
    · obtain ⟨q, hq'⟩ := hst
      exact ⟨q, hpre.subset hq'⟩

/-! ## 6. Phase F: the patched `74` return of thread `(0, 0, 2)` and its next step -/

/-- CANDIDATE. **A run in which a CTA 0 `T.sync_threads` wait fires.** From `sigNat (itrBool
oneMem)` on the two-rank launch state, with every region symmetric: after phase D for all 128
threads of rank `0`, thread `(0, 0, 2)` fires its patched `74` return (the phase object counts
`128`), then runs its `DD:73`–`DD:86` segment and fires its `DD:87` arrival. The trace is by CTA 0
threads and holds the `DD:66` store of thread `(1, 0, 0)`; the return is at history position `jr`,
and the segment of the next step at a later position `j`. -/
theorem genK23Sm_run74 (e : Dist.Launch Unit) (hsym : K23Symm e) :
    ∃ sched f, Run (k23L2 e) ((k23L2 e).initial (sigNat (itrBool oneMem))) sched f ∧ K23SmC0 f.trace ∧
      (∃ q, (genAgent 1 0 0, Event.access .store q .plain) ∈ f.trace) ∧
      ∃ jr j : Nat, jr < j ∧
        (f.history[jr]? >>= Occurrence.event?) = some (genAgent 0 0 2, SyncCut.half ⟨0, [0]⟩ 128 1) ∧
        (f.history[j]? >>= Occurrence.program?) = some (genAgent 0 0 2) := by
  obtain ⟨sched, c, run, -, -, h114, hq, -, hC0, hst⟩ :=
    genK23Sm_phaseD e hsym (List.range 128) List.nodup_range (fun t ht => List.mem_range.1 ht)
  rw [List.length_range] at h114
  obtain ⟨σA, σB, σC, σ4, σ5, hpc⟩ := (hq 2 (List.mem_range.2 (by norm_num))).1 (le_refl 2)
  have hr : (0 : Nat) < 2 := by norm_num
  have h1 := genK23_sync74_return_ge k23N2Plan (k23N2Env e) k23Mem2 (N := 2) (E := 2) (C := 1) (A := 1) (T := 1)
    (r := 0) (tx := 2) hr (by norm_num) σA σB σC σ4 σ5 c.mem
  rw [half1_eq] at h1
  obtain ⟨sc1, c1, v1, run1, ht1, hp1, -, -, ⟨ext1, hh1⟩, -, ia, -, hia⟩ := k23Sm_step e run hr (by norm_num) hpc h1
    (by simp [genAgent, Agent.within])
    (by simp [Event.AccessibleBy, Event.accesses, SyncCut.phaseObject])
    (fun s hts _ _ => ⟨_, _, _, Fire.wait (l := k23L2 e) (s := s) (genAgent 0 0 2) (c114 0 0) .ge 128
      (.atomic .cta .acquire) _ rfl (show 128 ≤ Counter.value (k23L2 e).initialCount s.trace (c114 0 0) by
        rw [hts, h114])⟩)
  have hp1' : c1.pc (genAgent 0 0 2) = some (.ready (.ok (p74ge 2 2 1 1 1 0 2 (genLib k23N2Plan 2 2 1 1 0 0 2)
      σA σB σC σ4 σ5 c.mem))) := hp1
  have hsn := segNames_ge k23N2Plan (N := 2) (E := 2) (C := 1) (A := 1) (T := 1) (r := 0) (tx := 2)
    σA σB σC σ4 σ5 c.mem
  have h2 := genK23_sync87_arrive k23N2Plan (k23N2Env e) k23Mem2 (C := 1) (T := 1) hr (by norm_num)
    (by norm_num : (2 : Nat) < 2^31) _ rfl rfl rfl rfl hsn.1 hsn.2 rfl c1.mem
    ⟨fun h => absurd h (by norm_num), fun h => absurd h (by norm_num)⟩
  obtain ⟨sc2, c2, v2, run2, ht2, -, -, -, ⟨ext2, hh2⟩, hj, -⟩ := k23Sm_step e run1 hr (by norm_num) hp1' h2
    (by simp [genAgent, Agent.within])
    (by simp [SyncCut.half, Event.AccessibleBy, Event.accesses, Bump.accesses, SyncCut.phaseObject])
    (fun s _ _ _ => ⟨_, _, _, Fire.bump (l := k23L2 e) (s := s) (genAgent 0 0 2) _
      (Counter.value (k23L2 e).initialCount s.trace (c114 0 0)) (fun _ => rfl)⟩)
  refine ⟨_, c2, run2, ?_, ?_, ia, c1.history.length, k23F_pos_lt hia, ?_, hj⟩
  · rw [ht2, ht1]; exact k23Sm_c0_snoc (k23Sm_c0_snoc hC0)
  · obtain ⟨q, hq'⟩ := hst
    exact ⟨q, by rw [ht2, ht1]; simp [hq']⟩
  · rw [hh2]; exact k23F_bind_ext hia

/-- CANDIDATE. **The acquire fold `genK23I2_fold74` is not vacuous.** For every base environment
whose regions are all symmetric, there is a run of the `N = 2` launch on `k23Mem2`, from
`sigNat (itrBool oneMem)`, that satisfies together every premise of `genK23I2_fold74` at rank
`s = 1`, rank `r = 0` and thread `tx = 2`: `K23LinkB` of its trace, a `DD:66` store of thread
`(1, 0, 0)` at position `i`, the patched `74` return of thread `(0, 0, 2)` at position `jr`, and an
occurrence of that thread at a position `j > jr`. -/
theorem genK23Sm_fold74_sat (e : Dist.Launch Unit) (hsym : K23Symm e) :
    ∃ sched f, Run (genK23Launch k23N2Plan (k23N2Env e) k23Mem2 2 2 1 1 1)
        ((genK23Launch k23N2Plan (k23N2Env e) k23Mem2 2 2 1 1 1).initial (sigNat (itrBool oneMem))) sched f ∧
      K23LinkB 2 f.trace ∧
      ∃ (i jr j : Nat) (q : Addr),
        (f.history[i]? >>= Occurrence.event?) = some (genAgent 1 0 0, .access .store q .plain) ∧
        (f.history[jr]? >>= Occurrence.event?) = some (genAgent 0 0 2, SyncCut.half ⟨0, [0]⟩ 128 1) ∧
        (f.history[j]? >>= Occurrence.program?) = some (genAgent 0 0 2) ∧ jr < j := by
  obtain ⟨sched, f, run, hC0, ⟨q, hq⟩, jr, j, hjj, hjr, hj⟩ := genK23Sm_run74 e hsym
  obtain ⟨i, hi⟩ := k23Sm_idx (h := f.history) hq
  exact ⟨sched, f, run, k23Sm_linkB hC0 2, i, jr, j, q, hi, hjr, hj, hjj⟩

/-- CANDIDATE. **The fold applied on that run**: the `DD:66` store of thread `(1, 0, 0)` happens
before (`HB`, at every cell) the occurrence of thread `(0, 0, 2)` after its patched `74` return,
by `genK23I2_fold74` with all its premises discharged at `N = 2`. -/
theorem genK23Sm_fold74_fires (e : Dist.Launch Unit) (hsym : K23Symm e) :
    ∃ sched f, Run (genK23Launch k23N2Plan (k23N2Env e) k23Mem2 2 2 1 1 1)
        ((genK23Launch k23N2Plan (k23N2Env e) k23Mem2 2 2 1 1 1).initial (sigNat (itrBool oneMem))) sched f ∧
      ∃ (i j : Nat) (q : Addr), (f.history[i]? >>= Occurrence.event?) = some (genAgent 1 0 0, .access .store q .plain) ∧
        (f.history[j]? >>= Occurrence.program?) = some (genAgent 0 0 2) ∧
        ∀ p, HB (genK23Launch k23N2Plan (k23N2Env e) k23Mem2 2 2 1 1 1) f.history p i j := by
  obtain ⟨sched, f, run, hl, i, jr, j, q, hi, hjr, hj, hjj⟩ := genK23Sm_fold74_sat e hsym
  exact ⟨sched, f, run, i, j, q, hi, hj, fun p => genK23I2_fold74 k23N2Plan (k23N2Env e) k23Mem2 k23N2_hN
    k23N2_sizes (k23Plan_sat 2 1 1) (le_refl 2) (k23N2_roster_sat e k23Mem2) k23N2_sigOneRange run hl
    (by norm_num) (s := 1) (r := 0) (tx := 2) (by norm_num) (by norm_num) (by norm_num) hi hjr hj hjj p⟩

/-! ## Axioms -/

#axiomsClean k23Sm_psum_cast
#axiomsClean k23Sm_psum_nw
#axiomsClean k23Sm_exch_not_range
#axiomsClean k23Sm_step
#axiomsClean k23Sm_val_snoc_ne
#axiomsClean k23Sm_val_none
#axiomsClean k23Sm_val_snoc_arr74
#axiomsClean k23Sm_c0_snoc
#axiomsClean k23Sm_noPh_snoc
#axiomsClean k23Sm_linkB
#axiomsClean k23Sm_idx
#axiomsClean k23Sm_wb_keep
#axiomsClean k23Sm_wb_mono
#axiomsClean genK23Sm_arr70_lt
#axiomsClean genK23Sm_phaseC
#axiomsClean k23Sm_fire_load
#axiomsClean k23Sm_k72_nat
#axiomsClean genK23Sm_thr74
#axiomsClean genK23Sm_phaseD
#axiomsClean genK23Sm_run74
#axiomsClean genK23Sm_fold74_sat
#axiomsClean genK23Sm_fold74_fires
#print axioms k23Sm_psum_nw
#print axioms k23Sm_exch_not_range
#print axioms genK23Sm_phaseD
#print axioms genK23Sm_run74
#print axioms genK23Sm_fold74_sat
#print axioms genK23Sm_fold74_fires

end VeriTile.Bench.DeepEP.GeneratedK23
