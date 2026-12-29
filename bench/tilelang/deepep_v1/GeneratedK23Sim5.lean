import bench.tilelang.deepep_v1.GeneratedK23Sim4

/-! # #2597 K23 round 95E: the `DD:72` words, the finished CTA 0 threads, and the CTA 0 post

UNSIGNED, CANDIDATE, NO CLAIM. It states no ledger result, changes no signed statement and no
frozen definition, and changes no earlier statement: every declaration here is new, and every name
starts with `k23S5`, `K23S5` or `genK23S5`. It imports round 94E (`GeneratedK23Sim4`).

**§1. The `barrier_signal` words.** `genK23S5_word`: in every run from the int32 range, word `[t]`
on rank `d` holds its initial `nat` plus the number of word releases of thread `(t, 0, d)` in the
trace. `genK23S5_word_read`: from `K23WordInit` (no new premise), every such word stays a `nat`
below `2^32`, since a thread releases into it twice (`k23S5_own5_count`); so both `ld72Ev` loads
read an int32.

**§2. The walk pinned at the `DD:72` load.** `genK23S5_walk` (a copy of 93E's `tx < N` walk with
the clause `K23S5Pin`): the cursor at walked rest `k23S5L` emits the load alone with continuation
`k72 q`, and every int32 result leads to an emitted group.

**§3. No stop at the `DD:72` load.** `genK23S5_ld` (run invariant `K23S5Ld`) and
`genK23S5_complete_lt`: for `σ₀.numRanks = N` and `K23WordInit`, every CTA 0 thread `tx < N` of a
complete run ran its `DD:91` segment.

**§4. `tx ≥ N` and `hdone`.** `genK23S5_none` (93E's `genK23S3_none` for every `tx < 128`),
`genK23S5_complete_ge` (no own entry excluded by `genK23S4_start`, `|k23Own3| - 2` by the CTA 0
barrier, `genK23I2_order0` with `k = 0`), `genK23S5_done` (`hdone`) and `genK23S5_post_vals` (the
2nd and 3rd conjuncts of `K23ICta0Post` in every complete run).

**§5. The number of ranks, `hout` and the twin.** `K23ICta0Out` leaves `σI` free, so
`σI.numRanks = N` is named (`hσI`). Runs keep `numRanks` only if the environment's cell writes do
(`genK23S5_numRanks` under the NEW premise `K23S5CellsNR env`, reported for an owner decision);
`genK23S5_out` (`hout`) and `genK23S5_implementsAll_mapped` (the twin without `hout`) depend on it.
-/

set_option linter.unusedSimpArgs false

namespace VeriTile.Bench.DeepEP.GeneratedK23
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.DeepEP.ReachWrap
open VeriTile.Bench.TileScaleDeepEPV1 VeriTile.Bench.TileScaleDeepEPV1Combine

/-! ## 1. The `barrier_signal` words along every run -/

/-- Word `[t]` of `barrier_signal` on rank `d`. -/
def k23S5W (d t : Nat) : Addr := ⟨.global d, ⟨"barrier_signal"⟩, t⟩

/-- The word release of CTA 0 thread `d` of rank `t` (`DD:70` and `DD:99`): it bumps `k23S5W d t`. -/
def k23S5Rel (N t d : Nat) : Agent × Event :=
  (genAgent t 0 d, BlocksCut.wordRelease (view t "barrier_signal" [N]).base 1 t d)

/-- The word invariant: word `[t]` on rank `d` holds its initial `nat` plus the number of releases
of thread `(t, 0, d)` in the trace. -/
def K23S5Word (N : Nat) (σ : DistState) (c : Config (Except String Cursor)) : Prop :=
  ∀ d t n, d < N → t < N → σ.cell (k23S5W d t) = .of .nat n →
    c.mem.cell (k23S5W d t) = .of .nat (n + c.trace.count (k23S5Rel N t d))

theorem k23S5_rel_cells (N t d : Nat) :
    (k23S5Rel N t d).2.writeCells = {k23S5W d t} := by
  ext p; simp [k23S5Rel, k23I2_rel_word, Event.writeCells, k23S5W, eq_comm]

theorem k23S5_bh_wc (b : Bool) (key c k : Nat) (p : Addr) : p ∉ (BlocksCut.half b key c k).writeCells := by
  unfold BlocksCut.half; split <;> simp [Event.writeCells, BlocksCut.counter]

theorem k23S5_sh_wc (c : Cta) (n k : Nat) (p : Addr) : p ∉ (SyncCut.half c n k).writeCells := by
  unfold SyncCut.half; split <;> simp [Event.writeCells, SyncCut.phaseObject]

/-- The events of `k23Own5` that write a `barrier_signal` cell are the thread's word releases. -/
theorem k23S5_own5_bs {N E r t : Nat} {y : Agent × Event} (hy : y ∈ k23Own5 N E r t) {p : Addr}
    (hp : p ∈ y.2.writeCells) (hreg : p.region = ⟨"barrier_signal"⟩) :
    y = k23S5Rel N r t ∧ p = k23S5W t r := by
  suffices H : ∀ y ∈ k23Own5 N E r t, ∀ p, p ∈ y.2.writeCells → p.region = ⟨"barrier_signal"⟩ →
      y = k23S5Rel N r t ∧ p = k23S5W t r from H y hy p hp hreg
  rw [k23I_own5_eq]
  unfold k23Mid k23Sync3 k23Seg87 k23Seg99 k23IArr k23IRet1
  by_cases h : t < N <;>
  simp only [h, ↓reduceIte, List.forall_mem_append, List.forall_mem_cons, List.forall_mem_map,
    List.mem_range, List.forall_mem_nil, k23S5_bh_wc, k23S5_sh_wc, IsEmpty.forall_iff, implies_true,
    and_true, true_and, false_implies] <;>
  and_intros <;>
  first
    | (intro p hp _; change p ∈ (k23S5Rel N r t).2.writeCells at hp; rw [k23S5_rel_cells] at hp; exact ⟨rfl, hp⟩)
    | (intro p hp _; simp [ld72Ev, Event.writeCells] at hp; done)
    | (intro p hp hreg; simp [Event.writeCells] at hp; subst hp; simp at hreg)
    | (intro v _ p hp hreg; simp [st68Tr, Event.writeCells] at hp; subst hp; simp at hreg)

open private bumpMem from VeriTile.Dist.Exec in
/-- A fired word release adds one to a `nat` word. -/
theorem k23S5_fire_rel {P : Type} {l : Launch P} {s : Machine} {x : Emission} {mem : DistState}
    {pend : List Outstanding} {v : Option VeriTile.Triton.MemCell} (hf : Fire l s x mem pend v)
    {p : Addr} {m : Dist.Mode} (hx : x.event = .bump ⟨.word p, .add, 1, m⟩) {n : Nat}
    (hc : s.mem.cell p = .of .nat n) : mem.cell p = .of .nat (n + 1) := by
  have hr : s.count? l.initialCount (.word p) = some n := by
    simp [Machine.count?, hc, VeriTile.Triton.MemCell.readAs_of_same]
  cases hf with
  | bump a b old read =>
    cases hx
    cases (read rfl).symm.trans hr
    unfold_private VeriTile.Dist.Exec VeriTile.Dist.bumpMem
    exact l.cells.read_same _ _ _
  | discardAdd a q k m' old read =>
    cases hx
    cases read.symm.trans hr
    exact l.cells.read_same _ _ _
  | load => cases hx
  | store => cases hx
  | update => cases hx
  | fence => cases hx
  | wait => cases hx
  | initiate => cases hx

/-- A fired group in which every member writing the word `p` is the entry `y`, a release of `p`,
adds to `p` the number of its members equal to `y`. -/
theorem k23S5_group {P : Type} {l : Launch P} {b : Agent} {s final : Machine} {es : List Emission}
    {vs : List (Option VeriTile.Triton.MemCell)} (g : FireGroup l b s es final vs) {p : Addr}
    {y : Agent × Event} {m : Dist.Mode} (hy : y.2 = .bump ⟨.word p, .add, 1, m⟩)
    (hw : ∀ x ∈ es, p ∈ x.event.writeCells → (x.actor, x.event) = y) {n : Nat}
    (hc : s.mem.cell p = .of .nat n) :
    final.mem.cell p = .of .nat (n + (es.map fun x => (x.actor, x.event)).count y) := by
  induction g generalizing n with
  | nil => simpa using hc
  | @cons s x mem pending v xs final vs _ _ _ fire _ ih =>
    by_cases hx : (x.actor, x.event) = y
    · have h1 := k23S5_fire_rel fire (by rw [← hy, ← hx]) hc
      rw [ih (fun z hz => hw z (.tail _ hz)) h1]
      rw [List.map_cons, List.count_cons, if_pos (by simp [hx])]
      rw [Nat.add_assoc, Nat.add_comm 1 _]
    · have h1 : mem.cell p = s.mem.cell p := fire.cell_frame (fun h => hx (hw x (.head _) h))
      rw [ih (fun z hz => hw z (.tail _ hz)) (h1.trans hc)]
      simp [List.map_cons, List.count_cons, hx]

section Word
variable (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)

/-- CANDIDATE. **The word invariant.** In every run from the int32 range, word `[t]` of
`barrier_signal` on rank `d` (`d, t < N`) holds its initial `nat` plus the number of word releases
of thread `(t, 0, d)` in the trace. Segments write no `barrier_signal` cell (`genK23J_bsWrite`);
an event writing it is a word release of the CTA 0 thread whose `k23Own5` holds it
(`genK23DR_evAcc`, `genK23_cta0_link5R0`, `k23S5_own5_bs`), and each adds one (`k23S5_fire_rel`). -/
theorem genK23S5_word {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T)
    (hP : K23Plan plan N C) (hNE : N ≤ E) {σ : DistState} (hR : K23Range N E A B σ) :
    ∀ sched c, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      K23S5Word N σ c := by
  have hstep : ∀ {xs s t ch}, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) xs s →
      step (genK23Launch plan env σ₀ N E C A T) s ch t → K23S5Word N σ s → K23S5Word N σ t := by
    intro xs s t ch r0 st hI d tt n hd ht hn
    have r1 := k23Run_snoc r0 st
    cases st with
    | @segment a pc seg mem atPC code owner access success =>
      have e0 : Machine.trace ⟨mem, s.history ++ [Occurrence.segment a (seg.reads s.mem) (seg.writes s.mem)], s.pending⟩ =
          s.trace := k23S3_trace_seg _ _ rfl
      change mem.cell _ = .of .nat (n + (Machine.trace ⟨mem, _, s.pending⟩).count _)
      rw [e0, ← hI d tt n hd ht hn]
      subst code
      refine (genK23_footReach_all plan env σ₀ N E C A T _ _ ((run_reach r0).1 _ _ atPC)).frame _ _ success _
        (fun hw => ?_)
      have := (genK23J_bsWrite plan env σ₀ hN hS hP hNE hR r1 _
        (List.mem_append_right _ (List.mem_singleton_self _)) (k23S5W d tt) .store .plain hw rfl rfl ⟨d, rfl⟩).1
      cases this
    | @fire b h tl k final values atPC owned events =>
      obtain ⟨hh, -⟩ := FireGroup.k23Shape events
      have htr : Machine.trace final = s.trace ++ (h :: tl).map (fun x => (x.actor, x.event)) := by
        rw [Machine.trace, hh, List.filterMap_append]
        simp [Machine.trace, Occurrence.event?, List.filterMap_map]
      change final.mem.cell _ = .of .nat (n + (Machine.trace final).count _)
      rw [htr, List.count_append, ← Nat.add_assoc]
      refine k23S5_group events (y := k23S5Rel N tt d) (by simp [k23S5Rel, k23I2_rel_word, k23S5W]; rfl)
        (fun x hx hw => ?_) (hI d tt n hd ht hn)
      have ho : Occurrence.issued b x ∈ final.history := by
        rw [hh]; exact List.mem_append_right _ (List.mem_map.2 ⟨x, hx, rfl⟩)
      obtain ⟨k', m', hk⟩ := k23_writeCells_acc hw
      obtain ⟨r', t', hr', ht', -, hprog, -⟩ := genK23DR_evAcc plan env σ₀ hN hS hP hNE hR r1
        (genK23J_linkB plan env σ₀ hS r1) ho (fun _ _ _ e => by cases e) hk
      have hb : b = genAgent r' 0 t' := by simpa [Occurrence.program?] using hprog
      have hact : x.actor = b := genK23_issued_actor plan env σ₀ r1 b x ho
      have hmem : (x.actor, x.event) ∈ ownOf (genAgent r' 0 t') (Machine.trace final) := by
        rw [htr]
        exact List.mem_filter.2 ⟨List.mem_append_right _ (List.mem_map.2 ⟨x, hx, rfl⟩), by simp [hact, hb]⟩
      obtain ⟨e1, e2⟩ := k23S5_own5_bs ((genK23_cta0_link5R0 plan env σ₀ hS hP hr' ht' hNE r1).subset hmem) hw rfl
      simp only [k23S5W, Addr.mk.injEq, Space.global.injEq, true_and] at e2
      obtain ⟨rfl, rfl⟩ := e2
      exact e1
    | deliver outstanding =>
      rw [genK23_pending_nil plan env σ₀ (genK23_grpNT plan env σ₀ hN) r0] at outstanding; simp at outstanding
  have H : ∀ {s ys f}, Run (genK23Launch plan env σ₀ N E C A T) s ys f → ∀ xs,
      Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) xs s →
      K23S5Word N σ s → K23S5Word N σ f := by
    intro s ys f run
    induction run with
    | nil => exact fun _ _ h => h
    | cons st _ ih => exact fun xs r0 h0 => ih (xs ++ [_]) (k23Run_snoc r0 st) (hstep r0 st h0)
  intro sched c run
  exact H run [] (.nil _) (fun d t n _ _ h => by simpa [Launch.initial, Machine.trace] using h)

/-- The word releases of thread `(t, 0, d)` in its own walked trace: two, `DD:70` and `DD:99`. -/
theorem k23S5_own5_count (N E t d : Nat) (hd : d < N) : (k23Own5 N E t d).count (k23S5Rel N t d) = 2 := by
  rw [k23I_own5_eq]
  unfold k23Mid k23Sync3 k23Seg87 k23Seg99 k23IArr k23IRet1
  have h0 : ((List.range (E / N)).map (st68Tr N E t d)).count (k23S5Rel N t d) = 0 :=
    List.count_eq_zero.2 (fun h => by
      obtain ⟨v, -, hv⟩ := List.mem_map.1 h
      simp [st68Tr, k23S5Rel, k23I2_rel_word] at hv)
  simp only [hd, ↓reduceIte, List.cons_append, List.nil_append, List.append_assoc, List.count_append,
    List.count_cons, List.count_nil, h0]
  simp [k23S5Rel, k23I2_rel_word, BlocksCut.half, BlocksCut.counter, SyncCut.half, SyncCut.phaseObject, ld72Ev]

end Word

section Word2
variable (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)

/-- CANDIDATE. **Item 1: the `barrier_signal` words stay readable.** In every run from the int32
range whose initial words meet `K23WordInit`, word `[t]` on rank `d` (`d, t < N`) is a `nat` below
`2^32`: its initial `nat` is below `2^32 - 2` and thread `(t, 0, d)` releases into it at most twice
(`k23S5_own5_count`). So both `DD:72`-type loads of the word (`ld72Ev`, in `k23Sync3` and
`k23Seg99`) read an int32 (`k23Sm_k72_nat`). -/
theorem genK23S5_word_read {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T)
    (hP : K23Plan plan N C) (hNE : N ≤ E) {σ : DistState} (hR : K23Range N E A B σ)
    (hWI : K23WordInit N σ) :
    ∀ sched c, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      ∀ d t, d < N → t < N → ∃ n, c.mem.cell (k23S5W d t) = .of .nat n ∧ n < 2^32 := by
  intro sched c run d t hd ht
  obtain ⟨n0, h0⟩ := hWI.1 d t hd ht
  have hb := hWI.2 d t n0 hd ht h0
  refine ⟨_, genK23S5_word plan env σ₀ hN hS hP hNE hR sched c run d t n0 hd ht h0, ?_⟩
  have hc : c.trace.count (k23S5Rel N t d) ≤ 2 := by
    rcases Nat.lt_or_ge d 128 with h128 | h128
    · have e : (ownOf (genAgent t 0 d) c.trace).count (k23S5Rel N t d) = c.trace.count (k23S5Rel N t d) :=
        List.count_filter (by simp [k23S5Rel])
      rw [← e]
      exact ((genK23_cta0_link5R0 plan env σ₀ hS hP ht h128 hNE run).sublist.count_le _).trans
        (k23S5_own5_count N E t d hd).le
    · rw [List.count_eq_zero.2 (fun hm => ?_)]
      · omega
      obtain ⟨r', bx', t', -, -, ht', hy1⟩ := genK23_trace_agent plan env σ₀ hN run _ hm
      have := (genAgent_inj hy1).2.2
      omega
  show n0 + c.trace.count (k23S5Rel N t d) < 2^32
  have h32 : (2:Nat)^32 = 4294967296 := by norm_num
  rw [h32]; rw [h32] at hb; omega

end Word2

/-! ## 2. The walk pinned at the `DD:72` load -/

/-- The walked rest at the `DD:72` load of a thread `tx < N`. -/
def k23S5L (N r tx : Nat) : Nat := (k23Sync3 N r tx ++ (k23Seg87 r tx ++ k23Seg99 N r tx)).length + 1

/-- After the `DD:72` load returned any int32, the cursor emits a group. -/
def K23S5After (l : Dist.Launch (Except String Cursor)) (r tx : Nat) (q : Cursor) : Prop :=
  ∀ i : Int, -2^31 ≤ i → i < 2^31 → ∀ σ, ∃ e k,
    (l.program (genAgent r 0 tx)).next (.ok {q with todo := asg73 (MemCut.literal i) :: q.todo}) σ = .emitGroup e [] k

/-- The cursor before the `DD:72` load: it emits the load alone, with continuation `k72 q`. -/
def K23S5At72 (l : Dist.Launch (Except String Cursor)) (r tx : Nat) (pc : Except String Cursor) : Prop :=
  ∀ σ, ∃ q, (l.program (genAgent r 0 tx)).next pc σ = .emitGroup ⟨genAgent r 0 tx, ld72Ev r tx, .noValue⟩ [] (k72 q) ∧
    K23S5After l r tx q

/-- The pin at the `DD:72` load. -/
def K23S5Pin (l : Dist.Launch (Except String Cursor)) (N r tx : Nat) (w : Trace) (pc : Except String Cursor) : Prop :=
  w.length = k23S5L N r tx → K23S5At72 l r tx pc

theorem k23S5_cons {l : Dist.Launch (Except String Cursor)} {G : DistState → Prop} {N r tx : Nat}
    {pc : Except String Cursor} {y : Agent × Event} {tr : Trace} (hq : (y :: tr).length ≠ k23S5L N r tx)
    (hni : ∀ t, y.2 ≠ .initiate t)
    (h : ∀ σ, G σ → ∃ e k, (l.program (genAgent r 0 tx)).next pc σ = .emitGroup e [] k ∧ e.actor = genAgent r 0 tx ∧
      (e.actor, e.event) = y)
    (tail : ∀ σ e k vs, G σ → (l.program (genAgent r 0 tx)).next pc σ = .emitGroup e [] k →
      UWalkQ l (genAgent r 0 tx) G (K23S5Pin l N r tx) (k vs) tr) :
    UWalkQ l (genAgent r 0 tx) G (K23S5Pin l N r tx) pc (y :: tr) :=
  .cons (fun e => absurd e hq) hni h tail

macro "k23p5" : tactic => `(tactic| (simp only [List.cons_append, List.length_cons,
  List.length_append, List.length_map, List.length_tail, List.length_range, List.nil_append, List.append_eq,
  List.length_singleton, List.length_nil] at *; omega))

theorem genK23S5_uwalk_iters (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} [Fact (N < int32Limit)] {G : DistState → Prop}
    (hGC : ∀ σ, G σ → K23CellsInt N E r tx σ) (hr : r < N) (htx : tx < 128) (hlt : tx < N) (hE : E < 2^31)
    (σ σ' σ'' : DistState) (z66 : Int) {R : List Statement} {tl : Trace}
    (htl : k23S5L N r tx ≤ tl.length)
    (hk : ∀ vl wl σl, vl < E / N → -2^31 < wl → wl < 2^31 →
      UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23S5Pin (genK23Launch plan env σ₀ N E C A T) N r tx)
        (.ok (cIt (F67 (factFrame N E C A T r tx σ none) σ' σ'' z66 σl) vl [rb68 wl] [] R)) tl) :
    ∀ (vs : List Nat) (v : Nat) (w : Int) (σa : DistState), v < E / N → -2^31 < w → w < 2^31 →
      (∀ v' ∈ vs, v' < E / N) →
      UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23S5Pin (genK23Launch plan env σ₀ N E C A T) N r tx)
        (.ok (cIt (F67 (factFrame N E C A T r tx σ none) σ' σ'' z66 σa) v [rb68 w] vs R))
        (vs.map (st68Tr N E r tx) ++ tl)
  | [], v, w, σa, hv, hw0, hw1, _ => hk v w σa hv hw0 hw1
  | v' :: vs, v, w, σa, hv, hw0, hw1, hvs => by
    have hv' : v' < E / N := hvs v' (List.mem_cons_self ..)
    refine k23S5_cons (by simp only [List.map_cons, List.cons_append, List.length_cons,
      List.length_append, List.length_map, List.append_eq] at htl ⊢; omega) (fun _ h => by cases h) (fun σ₁ hG => ?_)
      (fun σ₁ e k _ hG hn => ?_)
    · obtain ⟨z, hz, hw⟩ := (hGC _ hG hlt).2 v' hv'
      exact ⟨_, _, genK23_dd68_next_cell plan env σ₀ hr htx hlt hE σ σ' σ'' σa σ₁ hv hv' hw0 hw1 hz hw, rfl, rfl⟩
    · obtain ⟨z, hz, hw⟩ := (hGC _ hG hlt).2 v' hv'
      rw [genK23_dd68_next_cell plan env σ₀ hr htx hlt hE σ σ' σ'' σa σ₁ hv hv' hw0 hw1 hz hw] at hn
      cases hn
      exact genK23S5_uwalk_iters plan env σ₀ hGC hr htx hlt hE σ σ' σ'' z66 htl hk vs v' _ σ₁ hv' hw (Int32.toInt_lt _)
        (fun x hx => hvs x (List.mem_cons_of_mem _ hx))

theorem genK23S5_uwalk_lt_tl (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} [Fact (N < int32Limit)] {G : DistState → Prop}
    (hGC : ∀ σ, G σ → K23CellsInt N E r tx σ) (hS : K23Sizes N E C A T) (hr : r < N) (htx : tx < 128) (hlt : tx < N)
    (hNE : N ≤ E) {p : Cursor}
    (hs : (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some (.ok p))
    (tl : Trace) (htl : k23S5L N r tx ≤ tl.length)
    (hk : ∀ σ σ' σ₂ σ₃ σ₄ x, UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx)
      G (K23S5Pin (genK23Launch plan env σ₀ N E C A T) N r tx) (.ok (q71lt (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄)) tl) :
    UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23S5Pin (genK23Launch plan env σ₀ N E C A T) N r tx) (.ok p)
      (k23Own N r tx (k23Mid N E r tx) ++ tl) := by
  have hE : E < 2^31 := hS.2.2.1
  have hk0 : 0 < E / N := Nat.div_pos hNE hS.1
  have e : k23Own N r tx (k23Mid N E r tx) ++ tl =
      (genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 0) ::
      (genAgent r 0 tx, BlocksCut.half Bool.false 0 (128 * N) 1) ::
      (genAgent r 0 tx, .access .store ⟨.global tx, ⟨"per_rank_buffer"⟩, r * N + tx⟩ .plain) ::
      st68Tr N E r tx 0 :: ((List.range (E / N)).tail.map (st68Tr N E r tx) ++
        ((genAgent r 0 tx, BlocksCut.wordRelease (view r "barrier_signal" [N]).base 1 r tx) ::
         (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 2) ::
         (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 3) :: tl)) := by
    rw [k23Own, k23Mid, if_pos hlt, range_cons hk0]
    simp
  rw [e]
  have hc := fun σ σ' => genK23_cta0_chain k23ScalarPin plan env σ₀ hS hr htx hs σ σ' σ'
  refine k23S5_cons (by k23p5) (fun _ h => by simp [BlocksCut.half] at h) (fun σ _ => ⟨_, _, (hc σ σ).1, rfl, rfl⟩)
    (fun σ e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ).1)
  refine k23S5_cons (by k23p5) (fun _ h => by simp [BlocksCut.half] at h) (fun σ' _ => ⟨_, _, (hc σ σ').2.1, rfl, rfl⟩)
    (fun σ' e k _ _ hn => ?_)
  cases hn.symm.trans ((hc σ σ').2.1)
  refine k23S5_cons (by k23p5) (fun _ h => by cases h) (fun σ'' hG => ?_) (fun σ'' e k _ hG hn => ?_)
  · obtain ⟨z, hz⟩ := (hGC _ hG hlt).1
    exact ⟨_, _, genK23_dd66_next plan env σ₀ hr htx hlt σ σ' σ'' hz, rfl, rfl⟩
  obtain ⟨z66, hz66⟩ := (hGC _ hG hlt).1
  cases hn.symm.trans (genK23_dd66_next plan env σ₀ hr htx hlt σ σ' σ'' hz66)
  have h0 : ∀ σ₁ : DistState, G σ₁ → ∃ z,
      (σ₁.cell ⟨.global r, ⟨"num_tokens_per_expert"⟩, tx * (E / N)⟩).readAs .int = some z ∧
        -2^31 < (Int32.ofInt z).toInt := fun σ₁ hG => by
    obtain ⟨z, hz, hw⟩ := (hGC _ hG hlt).2 0 hk0
    exact ⟨z, by simpa using hz, hw⟩
  refine k23S5_cons (by k23p5) (fun _ h => by cases h) (fun σ₁ hG => ?_) (fun σ₁ e k _ hG hn => ?_)
  · obtain ⟨z, hz, hw⟩ := h0 σ₁ hG
    exact ⟨_, _, genK23_cta0_dd67_st plan env σ₀ (C := C) (A := A) (T := T) (z66 := z66) hr htx hlt hNE hE
      (q65 (factFrame N E C A T r tx σ none) σ') rfl σ σ' σ'' σ₁ hz hw, rfl, rfl⟩
  obtain ⟨z, hz, hw⟩ := h0 σ₁ hG
  rw [genK23_cta0_dd67_st plan env σ₀ (C := C) (A := A) (T := T) (z66 := z66) hr htx hlt hNE hE
      (q65 (factFrame N E C A T r tx σ none) σ') rfl σ σ' σ'' σ₁ hz hw] at hn
  cases hn
  have htl' : k23S5L N r tx ≤
      ((genAgent r 0 tx, BlocksCut.wordRelease (view r "barrier_signal" [N]).base 1 r tx) ::
         (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 2) ::
         (genAgent r 0 tx, BlocksCut.half Bool.true 0 (128 * N) 3) :: tl).length := by
    simp only [List.length_cons]; omega
  refine genK23S5_uwalk_iters plan env σ₀ hGC hr htx hlt hE σ σ' σ'' z66 htl' (fun vl wl σl hvl hwl0 hwl1 => ?_)
    (List.range (E / N)).tail 0 _ σ₁ hk0 hw (Int32.toInt_lt _)
    (fun x hx => List.mem_range.1 (List.mem_of_mem_tail hx))
  have h5 := fun σr => genK23_dd68_last_lt plan env σ₀ (C := C) (A := A) (T := T) hr htx hlt hE σ σ' σ'' σl σr
    hvl hwl0 hwl1 (z66 := z66)
  refine k23S5_cons (by k23p5) (fun _ h => by simp [BlocksCut.wordRelease] at h) (fun σr _ => ⟨_, _, h5 σr, rfl, rfl⟩)
    (fun σr e k _ _ hn => ?_)
  cases hn.symm.trans (h5 σr)
  have h6 := fun σa => genK23_dd70_arrive_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hlt σ σ' σl σa
    (.integer (Int32.ofInt z66).toInt) (bx0 Bool.true).tail.tail.tail
  refine k23S5_cons (by k23p5) (fun _ h => by simp [BlocksCut.half] at h) (fun σa _ => ⟨_, _, h6 σa, rfl, rfl⟩)
    (fun σa e k _ _ hn => ?_)
  cases hn.symm.trans (h6 σa)
  have h7 := fun σb => genK23_dd70_return_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx σ σ' σl σa σb
    (.integer (Int32.ofInt z66).toInt)
  exact k23S5_cons (by k23p5) (fun _ h => by simp [BlocksCut.half] at h) (fun σb _ => ⟨_, _, h7 σb, rfl, rfl⟩)
    (fun σb e k _ _ hn => by cases hn.symm.trans (h7 σb); exact hk σ σ' σl σa σb _)

/-- The `DD:72` node of the pinned walk: a copy of the head of `genK23S3_uwalk71_lt5` with the
clause `K23S5Pin`, continued by its tail. -/
theorem genK23S5_node72 (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} [Fact (N < int32Limit)] (hr : r < N) (htx : tx < 128) (hlt : tx < N) (hN : N < 2^31)
    (hP : K23Plan plan N C) {G : DistState → Prop} (hGS : ∀ σ, G σ → K23SumsInt N E A r tx σ)
    (σ σ' σ₂ σ₃ σ₄ : DistState) (x : Expr.Scalar) (z0 : Agent × Event) :
    UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) G (K23S5Pin (genK23Launch plan env σ₀ N E C A T) N r tx)
      (.ok (q71lt (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄))
      (k23Sync3 N r tx ++ (k23Seg87 r tx ++ (k23Seg99 N r tx ++ [z0]))) := by
  have hcl : K23S5At72 (genK23Launch plan env σ₀ N E C A T) r tx (.ok (q71lt (factFrame N E C A T r tx σ none) σ' σ₂ σ₃ x σ₄)) :=
    fun σ₅ => ⟨_, genK23_ld72_next plan env σ₀ hr htx hlt σ σ' σ₂ σ₃ σ₄ σ₅ x, fun i h0 h1 σ₆ =>
      ⟨_, _, genK23_sync74_arrive_lt plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx σ σ' σ₂ σ₃ σ₄ σ₅ σ₆ x h0 h1⟩⟩
  have W := genK23S3_uwalk71_lt5 plan env σ₀ (E := E) (C := C) (A := A) (T := T) hr htx hlt hN hP hGS σ σ' σ₂ σ₃ σ₄ x z0
  have hl : (k23Sync3 N r tx ++ (k23Seg87 r tx ++ (k23Seg99 N r tx ++ [z0]))).length = k23S5L N r tx := by
    simp only [k23S5L, List.length_append, List.length_singleton]; omega
  revert hl W
  generalize k23Sync3 N r tx ++ (k23Seg87 r tx ++ (k23Seg99 N r tx ++ [z0])) = tr
  intro W hl
  cases W with
  | nil => exact .nil _
  | cons hq hni hh tail =>
    refine .cons (fun _ => hcl) hni hh (fun σ e k vs hG hn => k23S3_wle (tail σ e k vs hG hn) (fun w' pc' hw e' => ?_))
    simp only [List.length_cons] at hl
    omega
  | stop hq hf => exact .stop (fun _ => hcl) hf

/-- CANDIDATE. **The walk pinned at the `DD:72` load** of a CTA 0 thread `tx < N`: every start walks
`k23Own5 ++ [z0]` under `K23G4`, and the cursor at walked rest `k23S5L` emits the `DD:72` load alone
with continuation `k72 q`, after which every int32 result leads to an emitted group. -/
theorem genK23S5_walk (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)
    {N E C A T r tx : Nat} (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hr : r < N) (htx : tx < 128)
    (hlt : tx < N) (hNE : N ≤ E) (z0 : Agent × Event) :
    ∀ pc, (genK23Launch plan env σ₀ N E C A T).start (genAgent r 0 tx) = some pc →
      UWalkQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23G4 N E A r tx)
        (K23S5Pin (genK23Launch plan env σ₀ N E C A T) N r tx) pc (k23Own5 N E r tx ++ [z0]) := by
  haveI : Fact (N < int32Limit) := ⟨by have := hS.2.1; unfold int32Limit; omega⟩
  have hN : N < 2^31 := by have := hS.2.1; omega
  intro pc hs
  cases pc with
  | error e => exact .stop (fun e' => absurd e' (by
      simp only [k23S5L, k23Own5, k23Own4, k23Own3, k23Own, List.length_append, List.length_cons,
        List.length_singleton, List.length_nil]; omega)) fun σ _ => genK23_next_error plan env σ₀ hr htx e σ
  | ok p =>
    simp only [k23Own5, k23Own4, k23Own3, List.append_assoc]
    exact genK23S5_uwalk_lt_tl plan env σ₀ (fun _ h => h.1) hS hr htx hlt hNE hs _
      (by simp only [k23S5L, List.length_append, List.length_singleton]; omega)
      (fun σ σ' σ₂ σ₃ σ₄ x => genK23S5_node72 plan env σ₀ hr htx hlt hN hP (fun _ h => h.2) σ σ' σ₂ σ₃ σ₄ x z0)


/-! ## 3. No CTA 0 thread stops at the `DD:72` load -/

section Ld
variable (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)

/-- The link of the walk pinned at the `DD:72` load, along every run from the int32 range. -/
theorem genK23S5_link {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T)
    (hP : K23Plan plan N C) (hNE : N ≤ E) {σ : DistState} (hR : K23Range N E A B σ)
    {sched : Schedule} {c : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c)
    {r tx : Nat} (hr : r < N) (htx : tx < 128) (hlt : tx < N) :
    LinkInvQ (genK23Launch plan env σ₀ N E C A T) (genAgent r 0 tx) (K23G4 N E A r tx)
      (K23S5Pin (genK23Launch plan env σ₀ N E C A T) N r tx) (k23Own5 N E r tx ++ [(genAgent r 0 tx, k23Arr r)]) c :=
  Run.k23_linkQ (genK23_threads plan env σ₀ N E C A T) (genK23S5_walk plan env σ₀ hS hP hr htx hlt hNE _)
    (genK23_hG_range_closed plan env σ₀ hN hS hP hNE hR r tx hr htx) run

/-- The `DD:72` load invariant of CTA 0 thread `(r, 0, tx)`: with `|k23Own3| - 3` own entries a
waiting thread waits on the `DD:72` load alone, with continuation `k72 q`; with `|k23Own3| - 2`
own entries (the load fired) it has not finished, and a ready cursor emits a group. -/
def K23S5Ld (l : Dist.Launch (Except String Cursor)) (N E r tx : Nat) (c : Config (Except String Cursor)) : Prop :=
  ((ownOf (genAgent r 0 tx) c.trace).length + 3 = (k23Own3 N E r tx).length →
    ∀ h tl k, c.pc (genAgent r 0 tx) = some (.waiting h tl k) →
      tl = [] ∧ h = ⟨genAgent r 0 tx, ld72Ev r tx, .noValue⟩ ∧ ∃ q, k = k72 q ∧ K23S5After l r tx q) ∧
  ((ownOf (genAgent r 0 tx) c.trace).length + 2 = (k23Own3 N E r tx).length →
    c.pc (genAgent r 0 tx) ≠ none ∧ ∀ pc, c.pc (genAgent r 0 tx) = some (.ready pc) →
      ∀ σ, ∃ e k, (l.program (genAgent r 0 tx)).next pc σ = .emitGroup e [] k)

theorem k23S5_ld_congr {l : Dist.Launch (Except String Cursor)} {N E r tx : Nat} {s t : Config (Except String Cursor)}
    (hp : t.pc (genAgent r 0 tx) = s.pc (genAgent r 0 tx))
    (ho : ownOf (genAgent r 0 tx) t.trace = ownOf (genAgent r 0 tx) s.trace) (h : K23S5Ld l N E r tx s) :
    K23S5Ld l N E r tx t := by
  unfold K23S5Ld; rw [hp, ho]; exact h

theorem k23S5_len {N E r tx : Nat} (hlt : tx < N) {done rest : Trace} {y z : Agent × Event}
    (e1 : k23Own5 N E r tx ++ [z] = done ++ y :: rest) (hl : done.length + 3 = (k23Own3 N E r tx).length) :
    (y :: rest).length = k23S5L N r tx := by
  have hlen := congrArg List.length e1
  have h3 : (k23Sync3 N r tx).length = 3 := by simp [k23Sync3, hlt]
  simp only [k23S5L, k23Own5, k23Own4, List.length_append, List.length_cons, List.length_singleton,
    List.length_nil] at hlen hl ⊢
  omega

/-- CANDIDATE. **No CTA 0 thread `tx < N` stops at the `DD:72` load.** In every run from the int32
range whose initial words meet `K23WordInit`, `K23S5Ld` holds. The cursor before the load emits it
alone with continuation `k72 q` (the pin `K23S5Pin`, through `genK23S5_link`); the load reads a
`nat` word below `2^32` (`genK23S5_word_read`), so `k72 q` runs (`k23Sm_k72_nat`) and the next
cursor emits the patched `74` arrival. -/
theorem genK23S5_ld {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T)
    (hP : K23Plan plan N C) (hNE : N ≤ E) {σ : DistState} (hR : K23Range N E A B σ)
    (hWI : K23WordInit N σ) {r tx : Nat} (hr : r < N) (htx : tx < 128) (hlt : tx < N) :
    ∀ sched c, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      K23S5Ld (genK23Launch plan env σ₀ N E C A T) N E r tx c := by
  have hstep : ∀ {xs s t ch}, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) xs s →
      step (genK23Launch plan env σ₀ N E C A T) s ch t → K23S5Ld (genK23Launch plan env σ₀ N E C A T) N E r tx s →
      K23S5Ld (genK23Launch plan env σ₀ N E C A T) N E r tx t := by
    intro xs s t ch r0 st hI
    obtain ⟨hA, hB⟩ := hI
    cases st with
    | @segment a pc seg mem atPC code owner access success =>
      subst code
      have e0 : Machine.trace ⟨mem, s.history ++ [Occurrence.segment a (((genK23Launch plan env σ₀ N E C A T).program a).segment pc |>.reads s.mem)
          (((genK23Launch plan env σ₀ N E C A T).program a).segment pc |>.writes s.mem)], s.pending⟩ = s.trace :=
        k23S3_trace_seg _ _ rfl
      by_cases ea : a = genAgent r 0 tx
      · subst ea
        refine ⟨fun hl h tl k hp => ?_, fun hl => ?_⟩
        · change (ownOf _ (Machine.trace ⟨mem, _, _⟩)).length + 3 = _ at hl
          rw [e0] at hl
          obtain ⟨-, -, main⟩ := genK23S5_link plan env σ₀ hN hS hP hNE hR r0 hr htx hlt
          rcases main with hpre | ⟨done, y, rest, e1, e2, -, hcase⟩
          · have := (hpre.trans (genK23_cta0_link5R0 plan env σ₀ hS hP hr htx hNE r0)).length_le
            simp at this
          rcases hcase with ⟨pc', h1, w⟩ | ⟨h', k', h1, -⟩ | h1 <;> rw [atPC] at h1 <;> cases h1
          rw [e2] at hl
          obtain ⟨q, hq, hA'⟩ := w.head (k23S5_len hlt e1 hl) s.mem
          change Function.update s.pc _ (((genK23Launch plan env σ₀ N E C A T).program _).next _ s.mem).cursor _ = _ at hp
          rw [Function.update_self, hq] at hp
          simp only [Next.cursor, Option.some.injEq, Cursor.waiting.injEq] at hp
          obtain ⟨rfl, rfl, rfl⟩ := hp
          exact ⟨rfl, rfl, q, rfl, hA'⟩
        · change (ownOf _ (Machine.trace ⟨mem, _, _⟩)).length + 2 = _ at hl
          rw [e0] at hl
          obtain ⟨e, k, he⟩ := (hB hl).2 pc atPC s.mem
          refine ⟨?_, fun pc' hp => ?_⟩
          · change Function.update s.pc _ (((genK23Launch plan env σ₀ N E C A T).program _).next _ s.mem).cursor _ ≠ _
            rw [Function.update_self, he]; simp [Next.cursor]
          · change Function.update s.pc _ (((genK23Launch plan env σ₀ N E C A T).program _).next _ s.mem).cursor _ = _ at hp
            rw [Function.update_self, he] at hp; simp [Next.cursor] at hp
      · exact k23S5_ld_congr (Function.update_of_ne (Ne.symm ea) _ _) (by rw [← e0]) ⟨hA, hB⟩
    | @fire b h tl k final values atPC owned events =>
      obtain ⟨hh, -⟩ := FireGroup.k23Shape events
      have htr : Machine.trace final = s.trace ++ (h :: tl).map (fun x => (x.actor, x.event)) := by
        rw [Machine.trace, hh, List.filterMap_append]
        simp [Machine.trace, Occurrence.event?, List.filterMap_map]
      by_cases eb : b = genAgent r 0 tx
      · subst eb
        obtain ⟨-, -, main⟩ := genK23S5_link plan env σ₀ hN hS hP hNE hR r0 hr htx hlt
        rcases main with hpre | ⟨done, y, rest, e1, e2, -, hcase⟩
        · have := (hpre.trans (genK23_cta0_link5R0 plan env σ₀ hS hP hr htx hNE r0)).length_le
          simp at this
        rcases hcase with ⟨pc', h1, -⟩ | ⟨h', k', h1, h2, h3, -⟩ | h1 <;> rw [atPC] at h1 <;> cases h1
        have hnew : ownOf (genAgent r 0 tx) (Machine.trace final) = done ++ [y] := by
          rw [htr, ownOf_append, e2]; simp [ownOf, h2, ← h3]
        refine ⟨fun hl h2' tl2 k2 hp => ?_, fun hl => ?_⟩
        · change Function.update s.pc _ _ _ = _ at hp
          rw [Function.update_self] at hp; cases hp
        · change (ownOf _ (Machine.trace final)).length + 2 = _ at hl
          rw [hnew, List.length_append, List.length_singleton] at hl
          obtain ⟨-, rfl, q, rfl, hAf⟩ := hA (by rw [e2]; omega) _ _ _ atPC
          cases events with
          | cons _ _ _ fire rest =>
            cases rest
            obtain ⟨hv, -⟩ := k23Sm_fire_load fire
            subst hv
            obtain ⟨n, hn, hn32⟩ := genK23S5_word_read plan env σ₀ hN hS hP hNE hR hWI _ _ r0 r tx hr hlt
            have hk : k72 q [some (s.mem.cell ⟨.global r, ⟨"barrier_signal"⟩, tx⟩)] =
                .ok {q with todo := asg73 (MemCut.literal (BitVec.ofNat 32 n).toInt) :: q.todo} := by
              change k72 q [some (s.mem.cell (k23S5W r tx))] = _
              rw [hn]; exact k23Sm_k72_nat q hn32
            refine ⟨?_, fun pc' hp σ' => ?_⟩
            · change Function.update s.pc _ _ _ ≠ _
              rw [Function.update_self]; simp
            · change Function.update s.pc _ _ _ = _ at hp
              rw [Function.update_self, hk] at hp
              cases hp
              exact hAf _ (bv32_range _).1 (bv32_range _).2 σ'
      · refine k23S5_ld_congr (Function.update_of_ne (Ne.symm eb) _ _) ?_ ⟨hA, hB⟩
        change ownOf _ (Machine.trace final) = _
        obtain ⟨cc, g, t'', rfl⟩ := genK23_threads plan env σ₀ N E C A T _
          (by obtain ⟨pc0, hs⟩ := pcReach_started ((run_reach r0).1 _ _ atPC); rw [hs]; rfl)
        have hact : ∀ x ∈ h :: tl, x.actor = .thread cc g t'' := fun x hx => by
          have := owned x hx; simpa [Agent.within] using this
        rw [htr, ownOf_append]
        have hnew : ownOf (genAgent r 0 tx) ((h :: tl).map fun x => (x.actor, x.event)) = [] := by
          simp only [ownOf, List.filter_eq_nil_iff]
          intro y hy
          obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hy
          simp [hact x hx, eb]
        rw [hnew, List.append_nil]
    | deliver outstanding =>
      rw [genK23_pending_nil plan env σ₀ (genK23_grpNT plan env σ₀ hN) r0] at outstanding; simp at outstanding
  have H : ∀ {s ys f}, Run (genK23Launch plan env σ₀ N E C A T) s ys f → ∀ xs,
      Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) xs s →
      K23S5Ld (genK23Launch plan env σ₀ N E C A T) N E r tx s → K23S5Ld (genK23Launch plan env σ₀ N E C A T) N E r tx f := by
    intro s ys f run
    induction run with
    | nil => exact fun _ _ h => h
    | cons st _ ih => exact fun xs r0 h0 => ih (xs ++ [_]) (k23Run_snoc r0 st) (hstep r0 st h0)
  intro sched c run
  have hL : 4 ≤ (k23Own3 N E r tx).length := by
    simp only [k23Own3, k23Own, List.length_append, List.length_cons]; omega
  refine H run [] (.nil _) ⟨fun hl => ?_, fun hl => ?_⟩ <;>
  · change (ownOf _ (Machine.trace ⟨σ, [], []⟩)).length + _ = _ at hl
    simp [Machine.trace, ownOf] at hl <;> omega

/-- CANDIDATE. **Step (d) closed for `tx < N`.** For a launch state with `N` ranks and initial words
meeting `K23WordInit`, every CTA 0 thread `tx < N` of a complete run from the int32 range ran its
`DD:91`–`DD:97` segment: 94E's `genK23S4_complete` without its `DD:72` case (`genK23S5_ld`). -/
theorem genK23S5_complete_lt {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T)
    (hP : K23Plan plan N C) (hNE : N ≤ E) (hσ : σ₀.numRanks = N) {σ : DistState} (hR : K23Range N E A B σ)
    (hWI : K23WordInit N σ) {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hc : Complete f) {r tx : Nat} (hr : r < N) (htx : tx < 128) (hlt : tx < N) :
    (k23Own4 N E r tx).length < (ownOf (genAgent r 0 tx) f.trace).length := by
  rcases genK23S4_complete plan env σ₀ hN hS hP hNE hσ hR run hc hr htx hlt with h | h
  · exact absurd (hc.1 _) ((genK23S5_ld plan env σ₀ hN hS hP hNE hR hWI hr htx hlt _ _ run).2 h).1
  · exact h

end Ld

/-! ## 4. The CTA 0 threads `tx ≥ N`, and `hdone` -/

section Ge
variable (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)

/-- CANDIDATE. 93E's `genK23S3_none` for every CTA 0 thread `tx < 128`, on 94E's pinned walk
(`genK23S4_split`): a finished thread has no own entries, `|k23Own3| - 2`, or more than `|k23Own4|`. -/
theorem genK23S5_none {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T)
    (hP : K23Plan plan N C) (hNE : N ≤ E) {σ : DistState} (hR : K23Range N E A B σ)
    {r tx : Nat} (hr : r < N) (htx : tx < 128) :
    ∀ sched c, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      c.pc (genAgent r 0 tx) = none →
      (ownOf (genAgent r 0 tx) c.trace).length = 0 ∨
      (ownOf (genAgent r 0 tx) c.trace).length + 2 = (k23Own3 N E r tx).length ∨
      (k23Own4 N E r tx).length < (ownOf (genAgent r 0 tx) c.trace).length := by
  let I : Config (Except String Cursor) → Prop := fun c => c.pc (genAgent r 0 tx) = none →
      (ownOf (genAgent r 0 tx) c.trace).length = 0 ∨
      (ownOf (genAgent r 0 tx) c.trace).length + 2 = (k23Own3 N E r tx).length ∨
      (k23Own4 N E r tx).length < (ownOf (genAgent r 0 tx) c.trace).length
  have hstep : ∀ {xs s t ch}, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) xs s →
      step (genK23Launch plan env σ₀ N E C A T) s ch t → I s → I t := by
    intro xs s t ch r0 st hI hnone
    cases st with
    | @segment a pc seg mem atPC code owner access success =>
      subst code
      rw [k23S3_trace_seg (s := s) mem (Occurrence.segment _ _ _) rfl]
      by_cases ea : a = genAgent r 0 tx
      · subst ea
        have hfin := k23S3_cursor_none (by simpa using hnone)
        obtain ⟨done, y, rest, e1, e2, hcase⟩ := genK23S4_split plan env σ₀ hN hS hP hNE hR r0 hr htx
        rcases hcase with ⟨pc', h1, w⟩ | ⟨h, k, h1, -⟩ | h1 <;> rw [atPC] at h1 <;> cases h1
        have hG := genK23_hG_range plan env σ₀ hS hP hNE hR (genK23_restCol _ _ _ hN) (genK23_restColG _ _ _ hN)
          r tx hr htx _ _ r0
        cases w with
        | cons hq hni hh tail =>
          obtain ⟨e, k, he, -⟩ := hh s.mem hG; rw [he] at hfin; cases hfin
        | stop hq hf =>
          have hlen := congrArg List.length e1
          rw [e2]
          have h2 : (k23Seg87 r tx).length = 2 := rfl
          simp only [k23Own5, k23Own4, List.length_append, List.length_cons, List.length_singleton,
            List.length_nil, h2] at hlen hq ⊢
          rcases hq.2 s.mem hG hfin with h1 | h1 | h1 <;>
            simp only [k23Own5, k23Own4, List.length_append, List.length_cons, List.length_singleton,
              List.length_nil, h2] at h1 <;> omega
      · exact hI (by simpa [Function.update_of_ne (Ne.symm ea)] using hnone)
    | @fire b h tl k final values atPC owned events =>
      by_cases ea : b = genAgent r 0 tx
      · subst ea; simp at hnone
      · obtain ⟨hh, -⟩ := FireGroup.k23Shape events
        obtain ⟨cc, g, t'', rfl⟩ := genK23_threads plan env σ₀ N E C A T _
          (by obtain ⟨pc0, hs⟩ := pcReach_started ((run_reach r0).1 _ _ atPC); rw [hs]; rfl)
        have hact : ∀ x ∈ h :: tl, x.actor = .thread cc g t'' := fun x hx => by
          have := owned x hx; simpa [Agent.within] using this
        have htr : Machine.trace final = s.trace ++ (h :: tl).map (fun x => (x.actor, x.event)) := by
          rw [Machine.trace, hh, List.filterMap_append]
          simp [Machine.trace, Occurrence.event?, List.filterMap_map]
        have hnew : ownOf (genAgent r 0 tx) ((h :: tl).map fun x => (x.actor, x.event)) = [] := by
          simp only [ownOf, List.filter_eq_nil_iff]
          intro y hy
          obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hy
          simp [hact x hx, ea]
        change (ownOf _ (Machine.trace final)).length = 0 ∨ _
        rw [htr, ownOf_append, hnew, List.append_nil]
        exact hI (by simpa [Function.update_of_ne (Ne.symm ea)] using hnone)
    | deliver outstanding =>
      rw [genK23_pending_nil plan env σ₀ (genK23_grpNT plan env σ₀ hN) r0] at outstanding; simp at outstanding
  have H : ∀ {s ys f}, Run (genK23Launch plan env σ₀ N E C A T) s ys f → ∀ xs,
      Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) xs s →
      I s → I f := by
    intro s ys f run
    induction run with
    | nil => exact fun _ _ h => h
    | cons st _ ih => exact fun xs r0 h0 => ih (xs ++ [_]) (k23Run_snoc r0 st) (hstep r0 st h0)
  intro sched c run
  exact H run [] (.nil _) (fun _ => .inl (by simp [Launch.initial, Machine.trace, ownOf]))

theorem k23S5_arr_own (tr : Trace) (a : Agent) (c : Counter) :
    Trace.arrivals tr a c = Trace.arrivals (ownOf a tr) a c := by
  unfold Trace.arrivals ownOf
  rw [List.countP_filter]
  apply List.countP_congr
  intro x _
  simp only [Bool.and_eq_true, decide_eq_true_eq]
  tauto

/-- For `tx ≥ N` the first `|k23Own3| - 2` own entries (`DD:61`, `DD:70`) arrive on no CTA 0 barrier. -/
theorem k23S5_arr_ge {N E r tx : Nat} (hge : N ≤ tx) :
    Trace.arrivals (k23Own N r tx (k23Mid N E r tx)) (genAgent r 0 tx) (c114 r 0) = 0 := by
  have : ¬ tx < N := by omega
  simp [Trace.arrivals, k23Own, k23Mid, this, BlocksCut.half, BlocksCut.counter, Event.bump?, c114,
    SyncCut.phaseObject]

/-- CANDIDATE. **`tx ≥ N` in a complete run.** For a launch state with `N` ranks and initial words
meeting `K23WordInit`, every CTA 0 thread `N ≤ tx < 128` of a complete run from the int32 range ran
its `DD:91` segment. No own entry is excluded by `genK23S4_start`; `|k23Own3| - 2` own entries (no
patched `74` arrival) by the CTA 0 barrier: thread `(r, 0, 0)` ran its `DD:91` segment
(`genK23S5_complete_lt`), so its patched `74` return is in the trace, and every thread of the CTA
arrived before it (`genK23I2_order0`, `k = 0`). -/
theorem genK23S5_complete_ge {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T)
    (hP : K23Plan plan N C) (hNE : N ≤ E) (hσ : σ₀.numRanks = N)
    (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState} (hR : K23Range N E A B σ)
    (hWI : K23WordInit N σ) {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hc : Complete f) {r tx : Nat} (hr : r < N) (htx : tx < 128) (hge : N ≤ tx) :
    (k23Own4 N E r tx).length < (ownOf (genAgent r 0 tx) f.trace).length := by
  have hN0 : 0 < N := hS.1
  rcases genK23S5_none plan env σ₀ hN hS hP hNE hR hr htx _ _ run (hc.1 _) with h | h | h
  · exfalso
    rcases genK23S4_start plan env σ₀ hN hS hσ hR hr htx _ _ run (List.length_eq_zero_iff.1 h) with
      ⟨p, -, hp⟩ | ⟨h', tl, k, hp⟩ <;> rw [hc.1] at hp <;> cases hp
  · exfalso
    have h0 := genK23S5_complete_lt plan env σ₀ hN hS hP hNE hσ hR hWI run hc hr (by omega : 0 < 128) hN0
    have hpre0 := genK23_cta0_link5R0 plan env σ₀ hS hP hr (by omega : 0 < 128) hNE run
    have hret : (genAgent r 0 0, SyncCut.half ⟨r, [0]⟩ 128 (2 * 0 + 1)) ∈ ownOf (genAgent r 0 0) f.trace := by
      have hp3 : k23Own3 N E r 0 <+: k23Own5 N E r 0 := ⟨k23Seg87 r 0 ++ k23Seg99 N r 0, by simp [k23Own5, k23Own4]⟩
      have h3 : k23Own3 N E r 0 <+: ownOf (genAgent r 0 0) f.trace :=
        List.prefix_of_prefix_length_le hp3 hpre0 (by simp only [k23Own4, List.length_append] at h0; omega)
      exact h3.subset (by simp [k23Own3, k23Sync3, hN0])
    obtain ⟨pre, post, e⟩ := List.append_of_mem (List.mem_of_mem_filter hret)
    have ho := genK23I2_order0 plan env σ₀ hN hS hP hNE hro hR run (genK23J_linkB plan env σ₀ hS run) hr e tx htx
    have hle : Trace.arrivals pre (genAgent r 0 tx) (c114 r 0) ≤ Trace.arrivals f.trace (genAgent r 0 tx) (c114 r 0) := by
      rw [e]; unfold Trace.arrivals; rw [List.countP_append]; omega
    rw [k23S5_arr_own f.trace] at hle
    have hpre := genK23_cta0_link5R0 plan env σ₀ hS hP hr htx hNE run
    have hown : ownOf (genAgent r 0 tx) f.trace = k23Own N r tx (k23Mid N E r tx) := by
      rw [List.prefix_iff_eq_take.1 hpre]
      have hl : (ownOf (genAgent r 0 tx) f.trace).length = (k23Own N r tx (k23Mid N E r tx)).length := by
        have : (k23Own3 N E r tx).length = (k23Own N r tx (k23Mid N E r tx)).length + 2 := by
          simp [k23Own3, k23Sync3, show ¬ tx < N by omega]
        omega
      rw [hl, k23Own5, k23Own4, k23Own3, List.append_assoc, List.append_assoc, List.take_left']
      rfl
    rw [hown, k23S5_arr_ge hge] at hle
    omega
  · exact h

/-- CANDIDATE. **`hdone`**: in a complete run, every CTA 0 thread has at least `|k23Own4|` own entries. -/
theorem genK23S5_done {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T)
    (hP : K23Plan plan N C) (hNE : N ≤ E) (hσ : σ₀.numRanks = N)
    (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) {σ : DistState} (hR : K23Range N E A B σ)
    (hWI : K23WordInit N σ) {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hc : Complete f) :
    ∀ r t, r < N → t < 128 → (k23Own4 N E r t).length ≤ (ownOf (genAgent r 0 t) f.trace).length := by
  intro r t hr ht
  rcases Nat.lt_or_ge t N with h | h
  · exact (genK23S5_complete_lt plan env σ₀ hN hS hP hNE hσ hR hWI run hc hr ht h).le
  · exact (genK23S5_complete_ge plan env σ₀ hN hS hP hNE hσ hro hR hWI run hc hr ht h).le

/-- CANDIDATE. **The 2nd and 3rd conjuncts of `K23ICta0Post` in every complete run**: 94E's
`genK23S4_post_vals` with `hdone` discharged (`genK23S5_done`), for a launch state with `N` ranks
and initial words meeting `K23WordInit`. -/
theorem genK23S5_post_vals {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T)
    (hP : K23Plan plan N C) (hNE : N ≤ E) (hσ : σ₀.numRanks = N)
    (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) (h128 : K23RanksLe128 N) {σ : DistState}
    (hR : K23Range N E A B σ) (hWI : K23WordInit N σ) {n : Nat → Nat → Nat}
    (hin : K23IInput N n σ) (hcr : K23SmCountRange N n) {sched : Schedule} {f : Config (Except String Cursor)}
    (run : Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched f)
    (hc : Complete f) :
    (∀ s d, s < N → d < N → f.mem.cell (MemoryRoutedK23K25.rowMajorRankPrefixAddr N s d) =
      .of .int (((∑ s' ∈ Finset.range (s + 1), n s' d : Nat)) : Int)) ∧
    (∀ reg ∈ k23ICtrlRegs, ∀ c s d, c < C → s < N → d < N → f.mem.cell (k23ICtrlG N reg d c s) = k23IZero) :=
  genK23S4_post_vals plan env σ₀ hN hS hP hNE hro h128 hR hin hcr run hc
    (genK23S5_done plan env σ₀ hN hS hP hNE hσ hro hR hWI run hc)

end Ge

/-! ## 5. The number of ranks, the post, and the twin of `k23Wrap_implementsAll_mapped` -/

/-- **Named premise (NEW, round 95E; owner decision needed, see the hand-back).** The cell writes of
the launch environment keep the number of ranks. The generated launch takes its `cells` from `env`
unchanged, and every event store, update and word bump writes through `env.cells.put`, which
`CellWrites` does not constrain on `numRanks`. -/
def K23S5CellsNR (env : Dist.Launch Unit) : Prop := ∀ s p v, (env.cells.put s p v).numRanks = s.numRanks

theorem k23S5_setView_nr (σ : DistState) (a : Agent) (b : VeriTile.Triton.BlockState) : (σ.setView a b).numRanks = σ.numRanks := by
  cases a <;> rfl

open private bumpMem from VeriTile.Dist.Exec in
theorem k23S5_fire_nr {P : Type} {l : Launch P} (hc : ∀ s p v, (l.cells.put s p v).numRanks = s.numRanks)
    {s : Machine} {x : Emission} {mem : DistState} {pend : List Outstanding} {v : Option VeriTile.Triton.MemCell}
    (hf : Fire l s x mem pend v) : mem.numRanks = s.mem.numRanks := by
  cases hf with
  | bump a b old read =>
    unfold_private VeriTile.Dist.Exec VeriTile.Dist.bumpMem
    split
    · exact hc _ _ _
    · rfl
  | store => exact hc _ _ _
  | update => exact hc _ _ _
  | discardAdd => exact hc _ _ _
  | load => rfl
  | fence => rfl
  | wait => rfl
  | initiate => rfl

theorem k23S5_group_nr {P : Type} {l : Launch P} (hc : ∀ s p v, (l.cells.put s p v).numRanks = s.numRanks)
    {b : Agent} {s final : Machine} {es : List Emission} {vs : List (Option VeriTile.Triton.MemCell)}
    (g : FireGroup l b s es final vs) : final.mem.numRanks = s.mem.numRanks := by
  induction g with
  | nil => rfl
  | cons _ _ _ fire _ ih => exact ih.trans (k23S5_fire_nr hc fire)

section Out
variable (plan : Ops.FillPlan) (env : Dist.Launch Unit) (σ₀ : DistState)

/-- CANDIDATE. **Runs keep the number of ranks**, under `K23S5CellsNR`: a segment writes back an
agent's view (`FootprintSound.confined`, `setView`), and an event writes through `env.cells.put`. -/
theorem genK23S5_numRanks {N E C A T : Nat} (hN : N < int32Limit) (hcl : K23S5CellsNR env) {σ : DistState} :
    ∀ sched c, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) sched c →
      c.mem.numRanks = σ.numRanks := by
  have hstep : ∀ {xs s t ch}, Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) xs s →
      step (genK23Launch plan env σ₀ N E C A T) s ch t → s.mem.numRanks = σ.numRanks → t.mem.numRanks = σ.numRanks := by
    intro xs s t ch r0 st hI
    cases st with
    | @segment a pc seg mem atPC code owner access success =>
      subst code
      obtain ⟨⟨bv, hb⟩, -⟩ := (genK23_footReach_all plan env σ₀ N E C A T _ _ ((run_reach r0).1 _ _ atPC)).confined _ _ success
      change mem.numRanks = _
      rw [hb, k23S5_setView_nr]; exact hI
    | @fire b h tl k final values atPC owned events =>
      change final.mem.numRanks = _
      exact (k23S5_group_nr (l := genK23Launch plan env σ₀ N E C A T) (fun s p v => hcl s p v) events).trans hI
    | deliver outstanding =>
      rw [genK23_pending_nil plan env σ₀ (genK23_grpNT plan env σ₀ hN) r0] at outstanding; simp at outstanding
  have H : ∀ {s ys f}, Run (genK23Launch plan env σ₀ N E C A T) s ys f → ∀ xs,
      Run (genK23Launch plan env σ₀ N E C A T) ((genK23Launch plan env σ₀ N E C A T).initial σ) xs s →
      s.mem.numRanks = σ.numRanks → f.mem.numRanks = σ.numRanks := by
    intro s ys f run
    induction run with
    | nil => exact fun _ _ h => h
    | cons st _ ih => exact fun xs r0 h0 => ih (xs ++ [_]) (k23Run_snoc r0 st) (hstep r0 st h0)
  intro sched c run
  exact H run [] (.nil _) rfl

/-- CANDIDATE, CONDITIONAL on the new premise `K23S5CellsNR` (not accepted; see the hand-back).
**`hout`: the named premise `K23ICta0Out` holds**, for a launch state with `N` ranks, an initial
memory with `N` ranks (`hσI`, the configuration premise of the coordinator decision on 94E) in the
int32 range whose words meet `K23WordInit`, under `K23Roster`, `K23RanksLe128` and
`K23SmCountRange`. -/
theorem genK23S5_out {N E C A T B : Nat} (hN : N < int32Limit) (hS : K23Sizes N E C A T)
    (hP : K23Plan plan N C) (hNE : N ≤ E) (hσ : σ₀.numRanks = N)
    (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) (h128 : K23RanksLe128 N) {σI : DistState}
    (hR : K23Range N E A B σI) (hWI : K23WordInit N σI) (hσI : σI.numRanks = N) (hcl : K23S5CellsNR env)
    {n : Nat → Nat → Nat} (hcr : K23SmCountRange N n) :
    K23ICta0Out plan env σ₀ N E C A T n σI := by
  intro hin sched f run hc
  obtain ⟨h2, h3⟩ := genK23S5_post_vals plan env σ₀ hN hS hP hNE hσ hro h128 hR hWI hin hcr run hc
  exact ⟨(genK23S5_numRanks plan env σ₀ hN hcl _ _ run).trans hσI, h2, h3⟩

/-- CANDIDATE, NO CLAIM, CONDITIONAL on the new premise `K23S5CellsNR` (not accepted). **The twin of
`k23Wrap_implementsAll_mapped` without `hout`**: `hout` is `genK23S5_out`. -/
theorem genK23S5_implementsAll_mapped {N E C A T B : Nat} (R : MoERouting N T) (hC : 0 < C) {σI : DistState}
    (hg : K23GridRank env N)
    (hros : ∀ s sched f, Run (genK23Launch plan env σ₀ N E C A T)
      ((genK23Launch plan env σ₀ N E C A T).initial s) sched f →
      RosterDiscipline (genK23Launch plan env σ₀ N E C A T) f.trace)
    (hd : DRF (genK23Launch plan env σ₀ N E C A T) σI)
    (hf : ∀ sched f, Run (genK23Launch plan env σ₀ N E C A T)
      ((genK23Launch plan env σ₀ N E C A T).initial σI) sched f →
      ¬ Fault (genK23Launch plan env σ₀ N E C A T) f)
    (hin : K23IInput N (k23ICount R) σI)
    (hch : K23IChanOut plan env σ₀ N E C A T σI)
    (hN : N < int32Limit) (hS : K23Sizes N E C A T) (hP : K23Plan plan N C) (hNE : N ≤ E)
    (hσ : σ₀.numRanks = N) (hro : K23Roster N (genK23Launch plan env σ₀ N E C A T)) (h128 : K23RanksLe128 N)
    (hR : K23Range N E A B σI) (hWI : K23WordInit N σI) (hσI : σI.numRanks = N) (hcl : K23S5CellsNR env)
    (hcr : K23SmCountRange N (k23ICount R)) :
    ImplementsAll (k23WrapLaunch plan env σ₀ N E C A T) σI (fun f =>
      NotifyRepairContract.AfterNotifyDispatchState N T R (k23IView (k23IAddr N C) f.mem) ∧
      ∀ (c : Fin C) (s d : Fin N),
        (k23IView (MemoryRoutedK23K25.deepepChainAddrMap N C) f.mem).cell
            (MemoryRoutedK23K25.chPrefixAddr s.val d.val c.val) =
          .of .nat (MemoryRoutedK23K25.memK23ChPrefixSum
            (k23IView (MemoryRoutedK23K25.deepepChainAddrMap N C) σI) C T s.val d.val c.val)) :=
  k23Wrap_implementsAll_mapped plan env σ₀ R hC hg hros hd hf hin
    (genK23S5_out plan env σ₀ hN hS hP hNE hσ hro h128 hR hWI hσI hcl hcr) hch

end Out

/-! ## Axioms -/

#axiomsClean k23S5_rel_cells
#axiomsClean k23S5_bh_wc
#axiomsClean k23S5_sh_wc
#axiomsClean k23S5_own5_bs
#axiomsClean k23S5_fire_rel
#axiomsClean k23S5_group
#axiomsClean genK23S5_word
#axiomsClean k23S5_own5_count
#axiomsClean genK23S5_word_read
#axiomsClean k23S5_cons
#axiomsClean genK23S5_uwalk_iters
#axiomsClean genK23S5_uwalk_lt_tl
#axiomsClean genK23S5_node72
#axiomsClean genK23S5_walk
#axiomsClean genK23S5_link
#axiomsClean k23S5_ld_congr
#axiomsClean k23S5_len
#axiomsClean genK23S5_ld
#axiomsClean genK23S5_complete_lt
#axiomsClean genK23S5_none
#axiomsClean k23S5_arr_own
#axiomsClean k23S5_arr_ge
#axiomsClean genK23S5_complete_ge
#axiomsClean genK23S5_done
#axiomsClean genK23S5_post_vals
#axiomsClean k23S5_setView_nr
#axiomsClean k23S5_fire_nr
#axiomsClean k23S5_group_nr
#axiomsClean genK23S5_numRanks
#axiomsClean genK23S5_out
#axiomsClean genK23S5_implementsAll_mapped
#print axioms genK23S5_word_read
#print axioms genK23S5_ld
#print axioms genK23S5_done
#print axioms genK23S5_out
#print axioms genK23S5_implementsAll_mapped

end VeriTile.Bench.DeepEP.GeneratedK23
