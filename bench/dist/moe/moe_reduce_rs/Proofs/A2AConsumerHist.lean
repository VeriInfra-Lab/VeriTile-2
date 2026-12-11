-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/moe_reduce_rs.py:243-246,573-619
-- Licence: MIT
-- Changes: the history-position invariant of the launch and its happens-before chains
import bench.dist.moe.moe_reduce_rs.Proofs.A2AConsumerEvents

/-! Step 2 of the source-level D4 consumer obligations (#187), part 2, item 2 (DRF),
fourth step: where the synchronizing occurrences sit in the history.

`HInv`, preserved by every step (`hinv_step`) from the launch state under `CounterZero`
and `ReadyClear`, per rank `r`:
- every occurrence is a segment inside the footprint of a stage of its agent, or an event
  of a group of its agent (`OccOk`);
- each producer's `input` store comes before its counter RMW, and each producer has at
  most one RMW;
- the ready store and the counter reset of a producer come after its RMW, and that RMW
  comes after the other producer's RMW with no counter reset in between (`LastAt`);
- each producer stores the ready word at most once;
- the consumer's wait comes after a ready store of its rank, and the consumer's loads of
  `input` come after its wait.

**Named premise `ReadyClear`:** neither ready word reads 1 (the fired value) in the launch
state. Like `CounterZero`, it holds on the host's zero after the int32 install
(`readyClear_install`).
-/

namespace VeriTile.Bench.MoeReduceRS.A2AConsumerHist
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Dist.Frontend.RegionHandoff
open VeriTile.Bench.MoeReduceRS VeriTile.Bench.MoeReduceRS.A2AConsumer
open VeriTile.Bench.MoeReduceRS.A2AConsumerRun VeriTile.Bench.MoeReduceRS.A2AConsumerCta
open VeriTile.Bench.MoeReduceRS.A2AConsumerCuts VeriTile.Bench.MoeReduceRS.A2AConsumerLaunch
open VeriTile.Bench.MoeReduceRS.A2AConsumerProducer VeriTile.Bench.MoeReduceRS.A2AConsumerSound
open VeriTile.Bench.MoeReduceRS.A2AConsumerGuards VeriTile.Bench.MoeReduceRS.A2AConsumerCounter
open VeriTile.Bench.MoeReduceRS.A2AConsumerDRF VeriTile.Bench.MoeReduceRS.A2AConsumerFoot
open VeriTile.Bench.MoeReduceRS.A2AConsumerEvents
open private bumpMem from VeriTile.Dist.Exec
noncomputable section

/-! ### The occurrences that synchronize -/

/-- The last producer's ready store (pin 245). -/
def readyEvent (keep : Bool) (r : Nat) : Event :=
  .access .store (readyAddr r) (.atomic (if keep then .sys else .gpu) .release)

/-- Producer `j` of rank `r`'s counter RMW. -/
def IsRmw (r j : Fin 2) (o : Occurrence) : Prop := ∃ v, o = .issued (prodAgent r j) ⟨prodAgent r j, rmwEvent r, v⟩
/-- Producer `j` of rank `r`'s ready store. -/
def IsRdy (keep : Bool) (r j : Fin 2) (o : Occurrence) : Prop :=
  ∃ v, o = .issued (prodAgent r j) ⟨prodAgent r j, readyEvent keep r, v⟩
/-- The consumer of rank `r`'s chunk-ready wait. -/
def IsWait (r : Fin 2) (o : Occurrence) : Prop := o = .issued (ctaAgent r) ⟨ctaAgent r, readyWait r, .noValue⟩
/-- A segment of producer `j` of rank `r` that writes an `input` cell. -/
def IsInW (r j : Fin 2) (o : Occurrence) : Prop :=
  ∃ R W, o = .segment (prodAgent r j) R W ∧ ∃ q ∈ W, q.region = "input"
/-- A segment of producer `j` of rank `r` that writes its rank's counter. -/
def IsReset (r j : Fin 2) (o : Occurrence) : Prop := ∃ R W, o = .segment (prodAgent r j) R W ∧ counterAddr r ∈ W
/-- A segment of the consumer of rank `r` that reads an `input` cell. -/
def IsCtaB (r : Fin 2) (o : Occurrence) : Prop := ∃ R W, o = .segment (ctaAgent r) R W ∧ ∃ q ∈ R, q.region = "input"

/-- The occurrence at position `i` satisfies `P`. -/
def At (h : History) (i : Nat) (P : Occurrence → Prop) : Prop := ∃ o, h[i]? = some o ∧ P o

theorem At.lt {h : History} {i : Nat} {P : Occurrence → Prop} (a : At h i P) : i < h.length := by
  obtain ⟨o, ho, -⟩ := a
  exact (List.getElem?_eq_some_iff.mp ho).1

theorem At.append {h : History} {i : Nat} {P : Occurrence → Prop} (a : At h i P) (l : History) : At (h ++ l) i P := by
  have hl := a.lt
  obtain ⟨o, ho, hp⟩ := a
  exact ⟨o, by rw [List.getElem?_append_left hl, ho], hp⟩

/-- A position of `h ++ l` is a position of `h`, or of `l` past `h`. -/
theorem At.split {h l : History} {i : Nat} {P : Occurrence → Prop} (a : At (h ++ l) i P) :
    At h i P ∨ (h.length ≤ i ∧ ∃ o ∈ l, P o) := by
  obtain ⟨o, ho, hp⟩ := a
  by_cases hi : i < h.length
  · exact .inl ⟨o, by rwa [List.getElem?_append_left hi] at ho, hp⟩
  · refine .inr ⟨by omega, o, ?_, hp⟩
    rw [List.getElem?_append_right (by omega)] at ho
    exact List.mem_of_getElem? ho

/-- A position past `h` in `h ++ [o]` is `o`'s. -/
theorem At.split1 {h : History} {o : Occurrence} {i : Nat} {P : Occurrence → Prop} (a : At (h ++ [o]) i P) :
    At h i P ∨ (i = h.length ∧ P o) := by
  obtain ⟨o', ho, hp⟩ := a
  by_cases hi : i < h.length
  · exact .inl ⟨o', by rwa [List.getElem?_append_left hi] at ho, hp⟩
  · rw [List.getElem?_append_right (by omega)] at ho
    have hlt : i - h.length < 1 := by
      by_contra hn
      rw [List.getElem?_eq_none (by simp; omega)] at ho
      cases ho
    have e : i - h.length = 0 := by omega
    rw [e] at ho
    obtain rfl : o = o' := by simpa using ho
    exact .inr ⟨by omega, hp⟩

/-- Producer `j` of rank `r` read 1 at position `q < z`: its RMW comes after the other
producer's, with no counter reset of rank `r` in between. -/
def LastAt (h : History) (r j : Fin 2) (z : Nat) : Prop :=
  ∃ q < z, At h q (IsRmw r j) ∧ ∀ j', j' ≠ j → ∃ q' < q, At h q' (IsRmw r j') ∧
    ∀ k, q' < k → k < q → ∀ j'', ¬ At h k (IsReset r j'')

theorem LastAt.append {h : History} {r j : Fin 2} {z : Nat} (a : LastAt h r j z) (l : History) :
    LastAt (h ++ l) r j z := by
  obtain ⟨q, hqz, hq, ho⟩ := a
  refine ⟨q, hqz, hq.append l, fun j' hj => ?_⟩
  obtain ⟨q', hq', ha, hc⟩ := ho j' hj
  refine ⟨q', hq', ha.append l, fun k h1 h2 j'' hk => ?_⟩
  rcases hk.split with hk | ⟨hk, -⟩
  · exact hc k h1 h2 j'' hk
  · have := hq.lt; omega

theorem LastAt.mono {h : History} {r j : Fin 2} {z z' : Nat} (a : LastAt h r j z) (hz : z ≤ z') : LastAt h r j z' := by
  obtain ⟨q, hqz, rest⟩ := a
  exact ⟨q, by omega, rest⟩

/-- The producer's next group is its ready store. -/
def ReadyNext (keep : Bool) (r j : Fin 2) : Option (Cursor PC) → Prop
  | some (.ready (.prod (.rmw Bool.true))) => True
  | some (.waiting h t _) => grpOf keep (.prod r j) (.prod (.rmw Bool.true)) = some (h, t)
  | _ => False

/-- The consumer has not fired its chunk-ready wait. -/
def CtaPre (r : Fin 2) : Option (Cursor PC) → Prop
  | some (.ready (.cta .start)) => True
  | some (.waiting h t _) => h = ⟨ctaAgent r, readyWait r, .noValue⟩ ∧ t = []
  | _ => False

/-- An occurrence is a segment inside the footprint of a stage of its agent, or an event
of a group of its agent. -/
def OccOk (keep : Bool) (o : Occurrence) : Prop :=
  (∃ x p R W, o = .segment x.agent R W ∧ (∀ q ∈ R, footR x p q = Bool.true) ∧ ∀ q ∈ W, footW x p q = Bool.true) ∨
  (∃ x p h t e, o = .issued x.agent e ∧ grpOf keep x p = some (h, t) ∧ e ∈ h :: t)

/-- The history-position invariant. -/
structure HInv (keep : Bool) (s : Config PC) : Prop where
  occ : ∀ o ∈ s.history, OccOk keep o
  inw_rmw : ∀ r j i q, At s.history i (IsInW r j) → At s.history q (IsRmw r j) → i < q
  rmw_uniq : ∀ r j q q', At s.history q (IsRmw r j) → At s.history q' (IsRmw r j) → q = q'
  last : ∀ r j z, At s.history z (IsRdy keep r j) ∨ At s.history z (IsReset r j) → LastAt s.history r j z
  wait_rdy : ∀ r w, At s.history w (IsWait r) → ∃ j z, z < w ∧ At s.history z (IsRdy keep r j)
  rdy_uniq : ∀ r j z z', At s.history z (IsRdy keep r j) → At s.history z' (IsRdy keep r j) → z = z'
  ctab_wait : ∀ r k, At s.history k (IsCtaB r) → ∃ w < k, At s.history w (IsWait r)
  pend_none : ∀ r j, Pending keep s r j → ∀ q, ¬ At s.history q (IsRmw r j)
  fired : ∀ r j, ¬ Pending keep s r j → ∃ q, At s.history q (IsRmw r j)
  last_pc : ∀ r j, LastC keep r j (s.pc (prodAgent r j)) → LastAt s.history r j s.history.length
  pend_noreset : ∀ r, (∃ j, Pending keep s r j) → ∀ j k, ¬ At s.history k (IsReset r j)
  next_rdy : ∀ r j, ReadyNext keep r j (s.pc (prodAgent r j)) → ∀ z, ¬ At s.history z (IsRdy keep r j)
  cta_wait : ∀ r, ¬ CtaPre r (s.pc (ctaAgent r)) → ∃ w, At s.history w (IsWait r)
  clear : ∀ r, (∀ j z, ¬ At s.history z (IsRdy keep r j)) → (s.mem.cell (readyAddr r)).readAs .nat ≠ some 1

/-- **Named premise `ReadyClear`:** neither ready word reads 1, the value the consumer's
wait fires on, in the launch state. -/
def ReadyClear (init : DistState) : Prop := ∀ r : Fin 2, (init.cell (readyAddr r)).readAs .nat ≠ some 1

/-- **`ReadyClear` is the host's zero.** Installing a state whose ready words hold the
host's signed zero `.of .int 0` through the producers' int32 reading (#897) is exactly the
state with both ready words set to `.of .nat 0`; every other cell is as it was. -/
theorem readyClear_install (s : DistState) (h0 : s.cell (readyAddr 0) = .of .int 0)
    (h1 : s.cell (readyAddr 1) = .of .int 0) :
    ((Frontend.SignalRegion.Reading.int32.install "ready" s (readyAddr 0)).bind fun s₀ =>
      Frontend.SignalRegion.Reading.int32.install "ready" s₀ (readyAddr 1)) =
        .ok ((s.putCell (readyAddr 0) (.of .nat 0)).putCell (readyAddr 1) (.of .nat 0)) ∧
      ReadyClear ((s.putCell (readyAddr 0) (.of .nat 0)).putCell (readyAddr 1) (.of .nat 0)) := by
  have hne : readyAddr 1 ≠ readyAddr 0 := by simp [readyAddr]
  have h1' : (s.putCell (readyAddr 0) (.of .nat 0)).cell (readyAddr 1) = .of .int 0 := by
    rw [DistState.cell_putCell_ne _ hne]; exact h1
  refine ⟨?_, ?_⟩
  · have inst : ∀ (t : DistState) (a : Addr), t.cell a = .of .int 0 →
        Frontend.SignalRegion.Reading.int32.install "ready" t a = .ok (t.putCell a (.of .nat 0)) := by
      intro t a h; unfold Frontend.SignalRegion.Reading.install; rw [h]; rfl
    rw [inst s _ h0]; exact inst _ _ h1'
  · have z : (MemCell.of .nat 0).readAs .nat ≠ some 1 := by decide
    intro r
    fin_cases r
    · change (((s.putCell (readyAddr 0) _).putCell (readyAddr 1) _).cell (readyAddr 0)).readAs .nat ≠ _
      rw [DistState.cell_putCell_ne _ hne.symm, DistState.cell_putCell]; exact z
    · change (((s.putCell (readyAddr 0) _).putCell (readyAddr 1) _).cell (readyAddr 1)).readAs .nat ≠ _
      rw [DistState.cell_putCell]; exact z

/-- The producers read both ready words with the int32 reading of #897. -/
theorem ready_reading (r j r' : Nat) : (prodArgs r j).signalRegion (readyAddr r') = some .int32 := by
  simp [prodArgs, readyAddr]

theorem hinv_init (keep : Bool) (w : CellWrites) (init : DistState) (hr : ReadyClear init) :
    HInv keep ((launch keep w).initial init) := by
  have hpc : ∀ x : Who, ((launch keep w).initial init).pc x.agent = some (.ready (startOf x)) := by
    intro x; simp only [Launch.initial, launch, who?_agent, Option.map_some]
  have hP : ∀ r j : Fin 2, Pending keep ((launch keep w).initial init) r j := by
    intro r j
    change PendC keep r j (((launch keep w).initial init).pc (Who.prod r j).agent)
    rw [hpc (.prod r j)]; trivial
  have hnil : ∀ i P, ¬ At ((launch keep w).initial init).history i P := by
    intro i P ⟨o, ho, _⟩; simp [Launch.initial] at ho
  refine ⟨fun o ho => by simp [Launch.initial] at ho, fun _ _ i _ hi => (hnil i _ hi).elim,
    fun _ _ q _ hq => (hnil q _ hq).elim, fun _ _ z hz => ?_, fun _ w hw => (hnil w _ hw).elim,
    fun _ _ z _ hz => (hnil z _ hz).elim, fun _ k hk => (hnil k _ hk).elim, fun _ _ _ q hq => hnil q _ hq,
    fun r j hn => (hn (hP r j)).elim, fun r j hl => ?_, fun _ _ _ k hk => hnil k _ hk,
    fun _ _ _ z hz => hnil z _ hz, fun r hc => ?_, fun r _ => hr r⟩
  · rcases hz with hz | hz <;> exact (hnil z _ hz).elim
  · change LastC keep r j (((launch keep w).initial init).pc (Who.prod r j).agent) at hl
    rw [hpc (.prod r j)] at hl; exact hl.elim
  · change ¬ CtaPre r (((launch keep w).initial init).pc (Who.cta r).agent) at hc
    rw [hpc (.cta r)] at hc; exact (hc trivial).elim

/-! ### Which stage touches what -/

theorem footW_input {x : Who} {p : PC} {q : Addr} (h : footW x p q = Bool.true) (hq : q.region = "input") :
    ∃ r j, x = .prod r j ∧ p = .prod .start := by
  rcases x with r | ⟨r, t⟩ | ⟨r, j⟩ <;> rcases p with s | i | s <;> (try cases s) <;>
    simp [footW, ctaW, prodW, resetW, counterAddr, hq] at h ⊢
  all_goals (subst h; simp at hq)

theorem footW_counter {x : Who} {p : PC} {r : Fin 2} (h : footW x p (counterAddr r) = Bool.true) :
    ∃ j, x = .prod r j ∧ p = .prod .ready := by
  rcases x with r' | ⟨r', t⟩ | ⟨r', j⟩ <;> rcases p with s | i | s <;> (try cases s) <;>
    simp [footW, ctaW, prodW, resetW, counterAddr] at h ⊢
  exact Fin.ext h.symm

theorem footR_input {x : Who} {p : PC} {q : Addr} (h : footR x p q = Bool.true) (hq : q.region = "input") :
    ∃ r, x = .cta r ∧ p = .cta .afterReady := by
  rcases x with r | ⟨r, t⟩ | ⟨r, j⟩ <;> rcases p with s | i | s <;> (try cases s) <;>
    simp [footR, ctaR, prodR, hq] at h ⊢

theorem footW_ready {x : Who} {p : PC} (r : Nat) : footW x p (readyAddr r) = Bool.false := by
  rcases x with r' | ⟨r', t⟩ | ⟨r', j⟩ <;> rcases p with s | i | s <;> (try cases s) <;>
    simp [footW, ctaW, prodW, resetW, counterAddr, readyAddr]

/-! ### Groups leave cells they do not access as they were -/

theorem fire_cell {P : Type} {l : Launch P} {s : Machine} {x : Emission} {mem : DistState}
    {pend : List Outstanding} {v : Option MemCell} (fire : Fire l s x mem pend v) {p : Addr}
    (hx : ∀ k m, (k, p, m) ∉ x.event.accesses) : mem.cell p = s.mem.cell p := by
  cases fire with
  | load => rfl
  | store a q m v =>
    exact l.cells.read_other _ _ _ _ (fun e => hx .store m (by subst e; simp [Event.accesses]))
  | update a q m f =>
    exact l.cells.read_other _ _ _ _ (fun e => hx .update m (by subst e; simp [Event.accesses]))
  | fence => rfl
  | wait => rfl
  | bump a b old _ =>
    unfold bumpMem
    split
    · rename_i q hq
      exact l.cells.read_other _ _ _ _ (fun e => hx b.op.kind b.mode (by
        subst e; simp [Event.accesses, Bump.accesses, hq]))
    · rfl
  | discardAdd a q n m old _ =>
    exact l.cells.read_other _ _ _ _ (fun e => hx SignalOp.add.kind m (by subst e; simp [Event.accesses, Bump.accesses]))
  | initiate => rfl

theorem fireGroup_cell {P : Type} {l : Launch P} {a : Agent} {m final : Machine} {xs : List Emission}
    {vs : List (Option MemCell)} (g : FireGroup l a m xs final vs) {p : Addr}
    (hx : ∀ x ∈ xs, ∀ k md, (k, p, md) ∉ x.event.accesses) : final.mem.cell p = m.mem.cell p := by
  induction g with
  | nil => rfl
  | cons _ _ _ fire _ ih =>
    rw [ih (fun x hx' => hx x (List.mem_cons_of_mem _ hx'))]
    exact fire_cell fire (hx _ (by simp))

/-- An emission whose accesses pass `segFree` touches neither the counter nor the ready
word, so it is none of the synchronizing occurrences. -/
theorem free_noacc {e : Emission} (he : emFree e = Bool.true) {p : Addr}
    (hp : p.region = "counter" ∨ p.region = "ready") : ∀ k m, (k, p, m) ∉ e.event.accesses := by
  intro k m hm
  have := List.all_eq_true.mp he _ hm
  rcases hp with hp | hp <;> simp [segFree, hp] at this

theorem free_not_rmw {e : Emission} {a : Agent} (he : emFree e = Bool.true) {r j : Fin 2} :
    ¬ IsRmw r j (.issued a e) := by
  rintro ⟨v, hv⟩; cases hv
  exact free_noacc he (p := counterAddr r) (.inl rfl) .update (.atomic .gpu .acqRel) (by simp [rmwEvent, Event.accesses])

theorem free_not_rdy {e : Emission} {a : Agent} (he : emFree e = Bool.true) {keep : Bool} {r j : Fin 2} :
    ¬ IsRdy keep r j (.issued a e) := by
  rintro ⟨v, hv⟩; cases hv
  exact free_noacc he (p := readyAddr r) (.inr rfl) .store (.atomic (if keep then .sys else .gpu) .release)
    (by simp [readyEvent, Event.accesses])

theorem free_not_wait {e : Emission} {a : Agent} (he : emFree e = Bool.true) {r : Fin 2} :
    ¬ IsWait r (.issued a e) := by
  intro hv; cases hv
  exact free_noacc he (p := readyAddr r) (.inr rfl) .load (.atomic .gpu .acquire) (by simp [readyWait, Event.accesses])

/-! ### Steps that move no producer -/

/-- None of the synchronizing occurrences, except possibly a consumer load of `input`. -/
def Plain (keep : Bool) (o : Occurrence) : Prop :=
  (∀ r j, ¬ IsRmw r j o) ∧ (∀ r j, ¬ IsRdy keep r j o) ∧ (∀ r, ¬ IsWait r o) ∧ (∀ r j, ¬ IsInW r j o) ∧
    ∀ r j, ¬ IsReset r j o

/-- A step that appends plain occurrences (consumer loads of `input` only after the
consumer's wait), moves no producer, sends no consumer back before its wait, and leaves
the ready words as they were keeps `HInv`. -/
theorem hinv_frame {keep : Bool} {s u : Config PC} (hh : HInv keep s) (L : History)
    (hist : u.history = s.history ++ L)
    (hL : ∀ o ∈ L, OccOk keep o ∧ Plain keep o ∧ ∀ r, IsCtaB r o → ∃ w, At s.history w (IsWait r))
    (hprod : ∀ r j : Fin 2, u.pc (prodAgent r j) = s.pc (prodAgent r j))
    (hcta : ∀ r, ¬ CtaPre r (u.pc (ctaAgent r)) → ¬ CtaPre r (s.pc (ctaAgent r)))
    (hmem : ∀ r : Fin 2, u.mem.cell (readyAddr r) = s.mem.cell (readyAddr r)) : HInv keep u := by
  have hP : ∀ r j, Pending keep u r j ↔ Pending keep s r j := fun r j => by
    simp only [Pending]; rw [hprod]
  have old : ∀ {i : Nat} {P : Occurrence → Prop}, (∀ o ∈ L, ¬ P o) → At u.history i P → At s.history i P := by
    intro i P hn a
    rw [hist] at a
    rcases a.split with a | ⟨-, o, ho, hp⟩
    · exact a
    · exact (hn o ho hp).elim
  have nR : ∀ r j o, o ∈ L → ¬ IsRmw r j o := fun r j o ho => (hL o ho).2.1.1 r j
  have nD : ∀ r j o, o ∈ L → ¬ IsRdy keep r j o := fun r j o ho => (hL o ho).2.1.2.1 r j
  have nW : ∀ r o, o ∈ L → ¬ IsWait r o := fun r o ho => (hL o ho).2.1.2.2.1 r
  have nI : ∀ r j o, o ∈ L → ¬ IsInW r j o := fun r j o ho => (hL o ho).2.1.2.2.2.1 r j
  have nS : ∀ r j o, o ∈ L → ¬ IsReset r j o := fun r j o ho => (hL o ho).2.1.2.2.2.2 r j
  have up : ∀ {i : Nat} {P : Occurrence → Prop}, At s.history i P → At u.history i P := fun a => by
    rw [hist]; exact a.append L
  have upL : ∀ {r j z}, LastAt s.history r j z → LastAt u.history r j z := fun a => by
    rw [hist]; exact a.append L
  have hlen : s.history.length ≤ u.history.length := by rw [hist]; simp
  refine ⟨fun o ho => ?_, fun r j i q hi hq => hh.inw_rmw r j i q (old (nI r j) hi) (old (nR r j) hq),
    fun r j q q' a b => hh.rmw_uniq r j q q' (old (nR r j) a) (old (nR r j) b),
    fun r j z hz => upL (hh.last r j z (hz.imp (old (nD r j)) (old (nS r j)))),
    fun r w hw => ?_, fun r j z z' a b => hh.rdy_uniq r j z z' (old (nD r j) a) (old (nD r j) b),
    fun r k hk => ?_, fun r j hp q hq => hh.pend_none r j ((hP r j).1 hp) q (old (nR r j) hq),
    fun r j hp => ?_, fun r j hl => ?_, fun r ⟨j, hj⟩ j' k hk => hh.pend_noreset r ⟨j, (hP r j).1 hj⟩ j' k (old (nS r j') hk),
    fun r j hn z hz => hh.next_rdy r j (by rw [← hprod]; exact hn) z (old (nD r j) hz),
    fun r hc => ?_, fun r hn => ?_⟩
  · rw [hist] at ho
    rcases List.mem_append.mp ho with ho | ho
    · exact hh.occ o ho
    · exact (hL o ho).1
  · obtain ⟨j, z, hz, a⟩ := hh.wait_rdy r w (old (nW r) hw)
    exact ⟨j, z, hz, up a⟩
  · rw [hist] at hk
    rcases hk.split with hk | ⟨hk, o, ho, hb⟩
    · obtain ⟨w, hw, a⟩ := hh.ctab_wait r k hk
      exact ⟨w, hw, up a⟩
    · obtain ⟨w, a⟩ := (hL o ho).2.2 r hb
      exact ⟨w, by have := a.lt; omega, up a⟩
  · obtain ⟨q, a⟩ := hh.fired r j (fun h => hp ((hP r j).2 h))
    exact ⟨q, up a⟩
  · rw [hprod] at hl
    exact (upL (hh.last_pc r j hl)).mono hlen
  · obtain ⟨w, a⟩ := hh.cta_wait r (hcta r hc)
    exact ⟨w, up a⟩
  · rw [hmem r]
    exact hh.clear r (fun j z hz => hn j z (up hz))

/-! ### Preservation -/

theorem upd_who (f : Agent → Option (Cursor PC)) (x y : Who) (c : Option (Cursor PC)) (h : x ≠ y) :
    Function.update f x.agent c y.agent = f y.agent :=
  Function.update_of_ne (fun e => h (Who.agent_inj e).symm) _ _

theorem seg_notRmw {r j : Fin 2} {a : Agent} {R W : Set Addr} : ¬ IsRmw r j (.segment a R W) := by
  rintro ⟨v, h⟩; cases h
theorem seg_notRdy {keep : Bool} {r j : Fin 2} {a : Agent} {R W : Set Addr} : ¬ IsRdy keep r j (.segment a R W) := by
  rintro ⟨v, h⟩; cases h
theorem seg_notWait {r : Fin 2} {a : Agent} {R W : Set Addr} : ¬ IsWait r (.segment a R W) := by
  intro h; cases h

/-- A segment occurrence of agent `x` at stage `p` that writes `input` is producer `j`'s
start stage; one that writes rank `r`'s counter is the reset; one that reads `input` is the
consumer's peer-store stage. -/
theorem seg_kind {x : Who} {p : PC} {R W : Set Addr} (hR : ∀ q ∈ R, footR x p q = Bool.true)
    (hW : ∀ q ∈ W, footW x p q = Bool.true) :
    (∀ r j, IsInW r j (.segment x.agent R W) → x = .prod r j ∧ p = .prod .start) ∧
    (∀ r j, IsReset r j (.segment x.agent R W) → x = .prod r j ∧ p = .prod .ready) ∧
    (∀ r, IsCtaB r (.segment x.agent R W) → x = .cta r ∧ p = .cta .afterReady) := by
  refine ⟨fun r j ⟨R', W', e, q, hq, hi⟩ => ?_, fun r j ⟨R', W', e, hc⟩ => ?_, fun r ⟨R', W', e, q, hq, hi⟩ => ?_⟩ <;>
    obtain ⟨he, rfl, rfl⟩ := Occurrence.segment.inj e
  · obtain ⟨r', j', rfl, rfl⟩ := footW_input (hW q hq) hi
    obtain ⟨rfl, rfl⟩ := prodAgent_inj he
    exact ⟨rfl, rfl⟩
  · obtain ⟨j', rfl, rfl⟩ := footW_counter (hW _ hc)
    obtain ⟨-, rfl⟩ := prodAgent_inj he
    exact ⟨rfl, rfl⟩
  · obtain ⟨r', rfl, rfl⟩ := footR_input (hR q hq) hi
    exact ⟨Who.agent_inj he, rfl⟩

/-- The producer's ready-next status after a segment comes from its stage. -/
theorem seg_rn (keep : Bool) (r j : Fin 2) (s0 : PPC) :
    ReadyNext keep r j (fixedNext ((prodPC keep r j).cont (.prod s0)) (grpOf keep (.prod r j) (.prod s0))).cursor →
      s0 = .rmw Bool.true := by
  have G := prod_groups keep r j
  cases s0 with
  | start =>
    obtain ⟨f, hf, -⟩ := rmw_group keep r j
    rw [hf]; intro h
    exact (start_ne_last hf h).elim
  | rmw last =>
    cases last
    · have e : grpOf keep (.prod r j) (.prod (.rmw Bool.false)) = none := G.2.2.1
      rw [e]; intro h; exact h.elim
    · intro _; rfl
  | ready =>
    have e : grpOf keep (.prod r j) (.prod .ready) = none := G.2.2.2.1
    rw [e]; intro h; exact h.elim
  | stuck =>
    have e : grpOf keep (.prod r j) (.prod .stuck) = none := G.2.2.2.2
    rw [e]; intro h; exact h.elim

/-- With one producer pending, a count of 1 means the other has fired. -/
theorem other_fired {keep : Bool} {s : Config PC} {r j0 : Fin 2} (h0 : Pending keep s r j0)
    (h1 : done keep s r = 1) : ∀ j, j ≠ j0 → ¬ Pending keep s r j := by
  intro j hj hp
  rcases fin2_cases j0 with rfl | rfl <;> rcases fin2_cases j with rfl | rfl
  · exact hj rfl
  · simp [done, h0, hp] at h1
  · simp [done, h0, hp] at h1
  · exact hj rfl

/-- **The segment step.** -/
theorem hinv_seg {keep : Bool} {s : Config PC} {x : Who} {p : PC} {mem : DistState}
    (hh : HInv keep s) (hc : CInv keep s) (atPC : s.pc x.agent = some (.ready p))
    (hI : Inv keep x p (s.mem.view x.agent))
    (success : ((stagesOf keep x).program.segment p).run s.mem = some mem) :
    HInv keep { s with
      mem := mem
      history := s.history ++ [.segment x.agent (((stagesOf keep x).program.segment p).reads s.mem)
        (((stagesOf keep x).program.segment p).writes s.mem)]
      pc := Function.update s.pc x.agent (fixedNext ((stagesOf keep x).cont p) (grpOf keep x p)).cursor } := by
  obtain ⟨hFR, hFW⟩ := seg_foot keep x p s.mem hI
  generalize ((stagesOf keep x).program.segment p).reads s.mem = R at hFR ⊢
  generalize hWdef : ((stagesOf keep x).program.segment p).writes s.mem = W at hFW ⊢
  obtain ⟨kI, kS, kB⟩ := seg_kind hFR hFW
  have hfr : (stagesOf keep x).program.segment p |>.FootprintSound := (stagesOf_good keep x).footprints p
  have hmem : ∀ r : Fin 2, mem.cell (readyAddr r) = s.mem.cell (readyAddr r) := fun r =>
    hfr.frame _ _ success _ (fun hq => by rw [hWdef] at hq; have := hFW _ hq; rw [footW_ready] at this; cases this)
  set o : Occurrence := .segment x.agent R W with ho
  by_cases hxp : ∃ r0 j0, x = .prod r0 j0
  · -- a producer's segment
    obtain ⟨r0, j0, rfl⟩ := hxp
    obtain ⟨s0, rfl⟩ : ∃ s0, p = .prod s0 := by
      cases p with
      | prod s0 => exact ⟨s0, rfl⟩
      | _ => exact hI.elim
    have hs0 : s0 ≠ .stuck := by rintro rfl; exact hI
    have SP := seg_prod_pc keep r0 j0 s0 hs0
    set c' := (fixedNext ((stagesOf keep (.prod r0 j0)).cont (.prod s0)) (grpOf keep (.prod r0 j0) (.prod s0))).cursor
    have pcU : ∀ r j : Fin 2, Function.update s.pc (prodAgent r0 j0) c' (prodAgent r j) =
        if r = r0 ∧ j = j0 then c' else s.pc (prodAgent r j) := by
      intro r j
      split
      · obtain ⟨rfl, rfl⟩ := ‹r = r0 ∧ j = j0›; exact Function.update_self _ _ _
      · exact upd_prod2 _ _ r0 j0 r j (fun e => by cases e; simp at *)
    have hP : ∀ r j : Fin 2, PendC keep r j (Function.update s.pc (prodAgent r0 j0) c' (prodAgent r j)) ↔
        Pending keep s r j := by
      intro r j
      simp only [Pending]; rw [pcU]
      split
      · obtain ⟨rfl, rfl⟩ := ‹r = r0 ∧ j = j0›
        change _ ↔ PendC keep r j (s.pc (Who.prod r j).agent); rw [atPC]; exact SP.1
      · rfl
    have nR : ∀ r j, ¬ IsRmw r j o := fun r j => seg_notRmw
    have nD : ∀ r j, ¬ IsRdy keep r j o := fun r j => seg_notRdy
    have nW : ∀ r, ¬ IsWait r o := fun r => seg_notWait
    have nB : ∀ r, ¬ IsCtaB r o := fun r hb => by cases (kB r hb).1
    have old : ∀ {i : Nat} {P : Occurrence → Prop}, ¬ P o → At (s.history ++ [o]) i P → At s.history i P := by
      intro i P hn a
      rcases a.split1 with a | ⟨-, hp⟩
      · exact a
      · exact (hn hp).elim
    have hlen : s.history.length ≤ (s.history ++ [o]).length := by simp
    refine ⟨fun o' ho' => ?_, fun r j i q hi hq => ?_,
      fun r j q q' a b => hh.rmw_uniq r j q q' (old (nR r j) a) (old (nR r j) b),
      fun r j z hz => ?_, fun r w' hw => ?_, fun r j z z' a b => hh.rdy_uniq r j z z' (old (nD r j) a) (old (nD r j) b),
      fun r k hk => ?_, fun r j hp q hq => hh.pend_none r j ((hP r j).1 hp) q (old (nR r j) hq),
      fun r j hp => ?_, fun r j hl => ?_, fun r ⟨j, hj⟩ j' k hk => ?_, fun r j hn z hz => ?_,
      fun r hcw => ?_, fun r hn => ?_⟩
    · rcases List.mem_append.mp ho' with ho' | ho'
      · exact hh.occ o' ho'
      · rw [List.mem_singleton] at ho'; subst ho'
        exact .inl ⟨.prod r0 j0, .prod s0, R, W, rfl, hFR, hFW⟩
    · have hq' := old (nR r j) hq
      rcases hi.split1 with hi | ⟨rfl, hb⟩
      · exact hh.inw_rmw r j i q hi hq'
      · obtain ⟨e, e'⟩ := kI r j hb
        cases e; cases e'
        have hpend : Pending keep s r0 j0 := by
          change PendC keep r0 j0 (s.pc (Who.prod r0 j0).agent); rw [atPC]; trivial
        exact (hh.pend_none r0 j0 hpend q hq').elim
    · rcases hz with hz | hz
      · exact (hh.last r j z (.inl (old (nD r j) hz))).append _
      · rcases hz.split1 with hz | ⟨rfl, hb⟩
        · exact (hh.last r j z (.inr hz)).append _
        · obtain ⟨e, e'⟩ := kS r j hb
          cases e; cases e'
          have hl : LastC keep r0 j0 (s.pc (prodAgent r0 j0)) := by
            change LastC keep r0 j0 (s.pc (Who.prod r0 j0).agent); rw [atPC]; trivial
          exact (hh.last_pc r0 j0 hl).append _
    · obtain ⟨j, z, hz, a⟩ := hh.wait_rdy r w' (old (nW r) hw)
      exact ⟨j, z, hz, a.append _⟩
    · obtain ⟨w', hw, a⟩ := hh.ctab_wait r k (old (nB r) hk)
      exact ⟨w', hw, a.append _⟩
    · obtain ⟨q, a⟩ := hh.fired r j (fun h => hp ((hP r j).2 h))
      exact ⟨q, a.append _⟩
    · change LastC keep r j (Function.update s.pc (prodAgent r0 j0) c' (prodAgent r j)) at hl
      rw [pcU] at hl
      split at hl
      · obtain ⟨rfl, rfl⟩ := ‹r = r0 ∧ j = j0›
        have hl' := SP.2 hl
        rw [← atPC] at hl'
        exact ((hh.last_pc r j hl').append _).mono hlen
      · exact ((hh.last_pc r j hl).append _).mono hlen
    · have hj' := (hP r j).1 hj
      rcases hk.split1 with hk | ⟨rfl, hb⟩
      · exact hh.pend_noreset r ⟨j, hj'⟩ j' k hk
      · obtain ⟨e, e'⟩ := kS r j' hb
        cases e; cases e'
        have hl : LastC keep r0 j0 (s.pc (prodAgent r0 j0)) := by
          change LastC keep r0 j0 (s.pc (Who.prod r0 j0).agent); rw [atPC]; trivial
        exact hc.2.1 r0 j0 hl j hj'
    · change ReadyNext keep r j (Function.update s.pc (prodAgent r0 j0) c' (prodAgent r j)) at hn
      rw [pcU] at hn
      have hz' := old (nD r j) hz
      split at hn
      · obtain ⟨rfl, rfl⟩ := ‹r = r0 ∧ j = j0›
        have e := seg_rn keep r j s0 hn
        subst e
        exact hh.next_rdy r j (by change ReadyNext keep r j (s.pc (Who.prod r j).agent); rw [atPC]; trivial) z hz'
      · exact hh.next_rdy r j hn z hz'
    · have hcw' : ¬ CtaPre r (s.pc (ctaAgent r)) := by
        have e : Function.update s.pc (prodAgent r0 j0) c' (ctaAgent r) = s.pc (ctaAgent r) :=
          upd_who s.pc (.prod r0 j0) (.cta r) c' (by simp)
        change ¬ CtaPre r (Function.update s.pc (prodAgent r0 j0) c' (ctaAgent r)) at hcw
        rw [e] at hcw; exact hcw
      obtain ⟨w', a⟩ := hh.cta_wait r hcw'
      exact ⟨w', a.append _⟩
    · change (mem.cell (readyAddr r)).readAs .nat ≠ some 1
      rw [hmem r]
      exact hh.clear r (fun j z hz => hn j z (hz.append _))
  · -- a consumer CTA or lane: no producer moves
    have hnp : ∀ r j, x ≠ .prod r j := fun r j e => hxp ⟨r, j, e⟩
    refine hinv_frame hh [o] rfl (fun o' ho' => ?_) (fun (r j : Fin 2) => upd_who _ x (.prod r j) _ (hnp r j))
      (fun r hcw => ?_) hmem
    · rw [List.mem_singleton] at ho'; subst ho'
      refine ⟨.inl ⟨x, p, R, W, rfl, hFR, hFW⟩, ⟨fun r j => seg_notRmw, fun r j => seg_notRdy, fun r => seg_notWait,
        fun r j hb => hnp r j (kI r j hb).1, fun r j hb => hnp r j (kS r j hb).1⟩, fun r hb => ?_⟩
      obtain ⟨rfl, rfl⟩ := kB r hb
      refine hh.cta_wait r ?_
      change ¬ CtaPre r (s.pc (Who.cta r).agent); rw [atPC]; exact id
    · by_cases e : x = .cta r
      · subst e
        intro hpre
        change CtaPre r (s.pc (Who.cta r).agent) at hpre
        rw [atPC] at hpre
        obtain ⟨s0, rfl⟩ : ∃ s0, p = .cta s0 := by
          cases p with
          | cta s0 => exact ⟨s0, rfl⟩
          | _ => exact hI.elim
        cases s0 <;> try exact hpre.elim
        apply hcw
        change CtaPre r (Function.update s.pc (Who.cta r).agent _ (Who.cta r).agent)
        rw [Function.update_self]
        exact ⟨rfl, rfl⟩
      · change ¬ CtaPre r (Function.update s.pc x.agent _ (Who.cta r).agent) at hcw
        rwa [upd_who _ x (.cta r) _ e] at hcw

theorem issued_notInW {r j : Fin 2} {a : Agent} {e : Emission} : ¬ IsInW r j (.issued a e) := by
  rintro ⟨R, W, h, -⟩; cases h
theorem issued_notReset {r j : Fin 2} {a : Agent} {e : Emission} : ¬ IsReset r j (.issued a e) := by
  rintro ⟨R, W, h, -⟩; cases h
theorem issued_notCtaB {r : Fin 2} {a : Agent} {e : Emission} : ¬ IsCtaB r (.issued a e) := by
  rintro ⟨R, W, h, -⟩; cases h

theorem issued_event {a b : Agent} {e e' : Emission} (h : Occurrence.issued a e = .issued b e') :
    e.event = e'.event := by cases h; rfl

theorem acc_single {k k' : AccessKind} {p q : Addr} {m m' : Mode} (h : (k, p, m) ∈ [(k', q, m')]) : p = q := by
  simp only [List.mem_singleton, Prod.mk.injEq] at h; exact h.2.1

theorem readyWait_inj {r r' : Fin 2} (h : readyWait (r : Nat) = readyWait (r' : Nat)) : r = r' := by
  simp only [readyWait, readyAddr, Event.wait.injEq, Counter.word.injEq, Addr.mk.injEq, Space.global.injEq] at h
  exact Fin.ext h.1.1

theorem start_not_pend {keep : Bool} {r j : Fin 2} (vs : List (Option MemCell)) :
    ¬ PendC keep r j (some (.ready (.prod (prodCont .start vs)))) := by
  simp only [prodCont]; split_ifs <;> exact id

theorem readyAddr_inj {r r' : Fin 2} (h : readyAddr r = readyAddr r') : r = r' := by
  simp only [readyAddr, Addr.mk.injEq, Space.global.injEq, and_true] at h
  exact Fin.ext h

/-- **The fire step.** -/
theorem hinv_fire {keep : Bool} {w : CellWrites} {s : Config PC} {a : Agent} {h : Emission} {t : List Emission}
    {k : List (Option MemCell) → PC} {final : Machine} {vs : List (Option MemCell)}
    (hh : HInv keep s) (hu : UInv keep w s) (hcu : CInv keep { final with pc := Function.update s.pc a (some (.ready (k vs))) })
    (atPC : s.pc a = some (.waiting h t k)) (events : FireGroup (launch keep w) a s.toMachine (h :: t) final vs) :
    HInv keep { final with pc := Function.update s.pc a (some (.ready (k vs))) } := by
  obtain ⟨_, hdom, _, _, harr⟩ := hu
  obtain ⟨x, rfl⟩ := hdom _ (by rw [atPC]; exact Option.some_ne_none _)
  have hx := harr x
  rw [atPC] at hx
  obtain ⟨p, hgp, rfl, -⟩ := hx
  have hist := fireGroup_history events
  set u : Config PC := { final with pc := Function.update s.pc x.agent (some (.ready ((stagesOf keep x).cont p vs))) }
  have huh : u.history = s.history ++ (h :: t).map (.issued x.agent) := hist
  have hpo : ∀ y : Who, y ≠ x → u.pc y.agent = s.pc y.agent := fun y hy => upd_who _ x y _ (Ne.symm hy)
  by_cases hsp : Special x p
  · rcases x with r0 | ⟨r0, t0⟩ | ⟨r0, j0⟩ <;> rcases p with s0 | i | s0 <;> (try exact hsp.elim) <;>
      (try cases s0) <;> (try exact hsp.elim)
    · -- the consumer's chunk-ready wait
      change cpcGroup r0 .start = _ at hgp
      simp only [cpcGroup, oneEvent, Option.some.injEq, Prod.mk.injEq] at hgp
      obtain ⟨rfl, rfl⟩ := hgp
      have hread : (s.mem.cell (readyAddr r0)).readAs .nat = some 1 := by
        cases events with
        | cons _ _ _ fire rest =>
          cases fire with
          | wait _ _ _ _ _ old read enabled =>
            cases enabled; exact read
      have hrdy : ∃ j z, At s.history z (IsRdy keep r0 j) := by
        by_contra hn; push Not at hn
        exact hh.clear r0 (fun j z hz => hn j z hz) hread
      obtain ⟨j1, z1, hz1⟩ := hrdy
      have o0 : IsWait r0 (.issued (Who.cta r0).agent ⟨ctaAgent r0, readyWait r0, .noValue⟩) := rfl
      set o := Occurrence.issued (Who.cta r0).agent ⟨ctaAgent r0, readyWait r0, .noValue⟩
      have huh' : u.history = s.history ++ [o] := by rw [huh]; rfl
      have old : ∀ {i : Nat} {P : Occurrence → Prop}, ¬ P o → At u.history i P → At s.history i P := by
        intro i P hn a; rw [huh'] at a
        rcases a.split1 with a | ⟨-, hp⟩
        · exact a
        · exact (hn hp).elim
      have up : ∀ {i : Nat} {P : Occurrence → Prop}, At s.history i P → At u.history i P := fun a => by
        rw [huh']; exact a.append _
      have upL : ∀ {r j z}, LastAt s.history r j z → LastAt u.history r j z := fun a => by
        rw [huh']; exact a.append _
      have hpoW : ∀ r j : Fin 2, u.pc (prodAgent r j) = s.pc (prodAgent r j) := fun r j => hpo (.prod r j) (by simp)
      have nR : ∀ r j, ¬ IsRmw r j o := fun r j ⟨v, e⟩ => by have := issued_event e; simp [rmwEvent, readyWait] at this
      have nD : ∀ r j, ¬ IsRdy keep r j o := fun r j ⟨v, e⟩ => by have := issued_event e; simp [readyEvent, readyWait] at this
      have hP : ∀ r j, Pending keep u r j ↔ Pending keep s r j := fun r j => by
        simp only [Pending]; rw [hpoW r j]
      have hlen : s.history.length ≤ u.history.length := by rw [huh']; simp
      refine ⟨fun o' ho' => ?_, fun r j i q hi hq => hh.inw_rmw r j i q (old issued_notInW hi) (old (nR r j) hq),
        fun r j q q' a b => hh.rmw_uniq r j q q' (old (nR r j) a) (old (nR r j) b),
        fun r j z hz => upL (hh.last r j z (hz.imp (old (nD r j)) (old issued_notReset))),
        fun r w' hw => ?_, fun r j z z' a b => hh.rdy_uniq r j z z' (old (nD r j) a) (old (nD r j) b),
        fun r k' hk => ?_, fun r j hp q hq => hh.pend_none r j ((hP r j).1 hp) q (old (nR r j) hq),
        fun r j hp => ?_, fun r j hl => ?_,
        fun r ⟨j, hj⟩ j' k' hk => hh.pend_noreset r ⟨j, (hP r j).1 hj⟩ j' k' (old issued_notReset hk),
        fun r j hn z hz => hh.next_rdy r j (by rw [← hpoW r j]; exact hn) z (old (nD r j) hz),
        fun r hcw => ?_, fun r hn => ?_⟩
      · rw [huh'] at ho'
        rcases List.mem_append.mp ho' with ho' | ho'
        · exact hh.occ o' ho'
        · rw [List.mem_singleton] at ho'; subst ho'
          exact .inr ⟨.cta r0, .cta .start, _, [], _, rfl, rfl, List.mem_singleton_self _⟩
      · rw [huh'] at hw
        rcases hw.split1 with hw | ⟨rfl, hb⟩
        · obtain ⟨j, z, hz, a⟩ := hh.wait_rdy r w' hw
          exact ⟨j, z, hz, up a⟩
        · have e : r = r0 := (readyWait_inj (issued_event hb)).symm
          rw [e]
          exact ⟨j1, z1, hz1.lt, up hz1⟩
      · obtain ⟨w', hw, a⟩ := hh.ctab_wait r k' (old issued_notCtaB hk)
        exact ⟨w', hw, up a⟩
      · obtain ⟨q, a⟩ := hh.fired r j (fun h => hp ((hP r j).2 h))
        exact ⟨q, up a⟩
      · rw [hpoW r j] at hl
        exact (upL (hh.last_pc r j hl)).mono hlen
      · by_cases e : r = r0
        · subst e; exact ⟨s.history.length, ⟨o, by rw [huh']; simp, o0⟩⟩
        · have e' := hpo (.cta r) (fun h => e (by cases h; rfl))
          change ¬ CtaPre r (u.pc (Who.cta r).agent) at hcw
          rw [e'] at hcw
          obtain ⟨w', a⟩ := hh.cta_wait r hcw
          exact ⟨w', up a⟩
      · by_cases e : r = r0
        · subst e; exact (hn j1 z1 (up hz1)).elim
        · change (final.mem.cell (readyAddr r)).readAs .nat ≠ some 1
          rw [fireGroup_cell events (fun x hx k md hk => by
            simp only [List.mem_singleton] at hx; subst hx
            exact e (readyAddr_inj (acc_single hk)))]
          exact hh.clear r (fun j z hz => hn j z (up hz))
    · -- a producer's counter RMW
      obtain ⟨f, hf, -, -⟩ := rmw_group keep r0 j0
      rw [hf] at hgp
      obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj hgp)
      have hp0 : Pending keep s r0 j0 := by
        change PendC keep r0 j0 (s.pc (Who.prod r0 j0).agent); rw [atPC]; exact hf
      set o := Occurrence.issued (Who.prod r0 j0).agent ⟨prodAgent r0 j0, rmwEvent r0, .update f⟩ with ho
      have o0 : IsRmw r0 j0 o := ⟨_, rfl⟩
      have huh' : u.history = s.history ++ [o] := by rw [huh]; rfl
      have old : ∀ {i : Nat} {P : Occurrence → Prop}, ¬ P o → At u.history i P → At s.history i P := by
        intro i P hn a; rw [huh'] at a
        rcases a.split1 with a | ⟨-, hp⟩
        · exact a
        · exact (hn hp).elim
      have up : ∀ {i : Nat} {P : Occurrence → Prop}, At s.history i P → At u.history i P := fun a => by
        rw [huh']; exact a.append _
      have upL : ∀ {r j z}, LastAt s.history r j z → LastAt u.history r j z := fun a => by
        rw [huh']; exact a.append _
      have hlen : u.history.length = s.history.length + 1 := by rw [huh']; simp
      have nD : ∀ r j, ¬ IsRdy keep r j o := fun r j ⟨v, e⟩ => by have := issued_event e; simp [rmwEvent, readyEvent] at this
      have nW : ∀ r, ¬ IsWait r o := fun r e => by have := issued_event e; simp [rmwEvent, readyWait] at this
      have nRo : ∀ r j, IsRmw r j o → r = r0 ∧ j = j0 := fun r j ⟨v, e⟩ =>
        (prodAgent_inj (Occurrence.issued.inj e).1).imp Eq.symm Eq.symm
      have hpo' : ∀ r j, ¬ (r = r0 ∧ j = j0) → u.pc (prodAgent r j) = s.pc (prodAgent r j) := fun r j e =>
        hpo (.prod r j) (fun h => by cases h; exact e ⟨rfl, rfl⟩)
      have hUp : u.pc (prodAgent r0 j0) = some (.ready (.prod (prodCont .start vs))) := by
        change Function.update s.pc (Who.prod r0 j0).agent _ (Who.prod r0 j0).agent = _
        rw [Function.update_self]; rfl
      have hPu : ∀ r j, Pending keep u r j ↔ (Pending keep s r j ∧ ¬ (r = r0 ∧ j = j0)) := by
        intro r j
        by_cases e : r = r0 ∧ j = j0
        · obtain ⟨rfl, rfl⟩ := e
          simp only [Pending]; rw [hUp]
          exact ⟨fun h => (start_not_pend vs h).elim, fun h => (h.2 (by simp)).elim⟩
        · simp only [Pending]; rw [hpo' r j e]; exact ⟨fun h => ⟨h, e⟩, fun h => h.1⟩
      have noOld : ∀ q, ¬ At s.history q (IsRmw r0 j0) := hh.pend_none r0 j0 hp0
      refine ⟨fun o' ho' => ?_, fun r j i q hi hq => ?_, fun r j q q' a b => ?_,
        fun r j z hz => upL (hh.last r j z (hz.imp (old (nD r j)) (old issued_notReset))),
        fun r w' hw => ?_, fun r j z z' a b => hh.rdy_uniq r j z z' (old (nD r j) a) (old (nD r j) b),
        fun r k' hk => ?_, fun r j hp q hq => ?_, fun r j hp => ?_, fun r j hl => ?_,
        fun r ⟨j, hj⟩ j' k' hk => hh.pend_noreset r ⟨j, ((hPu r j).1 hj).1⟩ j' k' (old issued_notReset hk),
        fun r j hn z hz => ?_, fun r hcw => ?_, fun r hn => ?_⟩
      · rw [huh'] at ho'
        rcases List.mem_append.mp ho' with ho' | ho'
        · exact hh.occ o' ho'
        · rw [List.mem_singleton] at ho'; subst ho'
          exact .inr ⟨.prod r0 j0, .prod .start, _, [], _, rfl, hf, List.mem_singleton_self _⟩
      · have hi' := old issued_notInW hi
        rw [huh'] at hq
        rcases hq.split1 with hq | ⟨rfl, -⟩
        · exact hh.inw_rmw r j i q hi' hq
        · exact hi'.lt
      · rw [huh'] at a b
        rcases a.split1 with a' | ⟨rfl, ha⟩ <;> rcases b.split1 with b' | ⟨rfl, hb⟩
        · exact hh.rmw_uniq r j q q' a' b'
        · obtain ⟨rfl, rfl⟩ := nRo r j hb; exact (noOld q a').elim
        · obtain ⟨rfl, rfl⟩ := nRo r j ha; exact (noOld q' b').elim
        · rfl
      · obtain ⟨j, z, hz, a⟩ := hh.wait_rdy r w' (old (nW r) hw)
        exact ⟨j, z, hz, up a⟩
      · obtain ⟨w', hw, a⟩ := hh.ctab_wait r k' (old issued_notCtaB hk)
        exact ⟨w', hw, up a⟩
      · obtain ⟨hp, hne⟩ := (hPu r j).1 hp
        rw [huh'] at hq
        rcases hq.split1 with hq | ⟨-, hb⟩
        · exact hh.pend_none r j hp q hq
        · exact hne (nRo r j hb)
      · by_cases e : r = r0 ∧ j = j0
        · obtain ⟨rfl, rfl⟩ := e; exact ⟨s.history.length, o, by rw [huh']; simp, o0⟩
        · obtain ⟨q, a⟩ := hh.fired r j (fun h => hp ((hPu r j).2 ⟨h, e⟩))
          exact ⟨q, up a⟩
      · by_cases e : r = r0 ∧ j = j0
        · obtain ⟨rfl, rfl⟩ := e
          have hn := hcu.2.1 r j hl
          refine ⟨s.history.length, by omega, ⟨o, by rw [huh']; simp, o0⟩, fun j' hj' => ?_⟩
          have hs' : ¬ Pending keep s r j' := fun h => hn j' ((hPu r j').2 ⟨h, fun e => hj' e.2⟩)
          obtain ⟨q', a⟩ := hh.fired r j' hs'
          refine ⟨q', a.lt, up a, fun k' _ hk' j'' hr => ?_⟩
          exact hh.pend_noreset r ⟨j, hp0⟩ j'' k' (old issued_notReset hr)
        · rw [hpo' r j e] at hl
          exact (upL (hh.last_pc r j hl)).mono (by omega)
      · have hz' := old (nD r j) hz
        by_cases e : r = r0 ∧ j = j0
        · obtain ⟨rfl, rfl⟩ := e
          obtain ⟨q, -, a, -⟩ := hh.last r j z (.inl hz')
          exact noOld q a
        · rw [hpo' r j e] at hn
          exact hh.next_rdy r j hn z hz'
      · change ¬ CtaPre r (u.pc (Who.cta r).agent) at hcw
        rw [hpo (.cta r) (by simp)] at hcw
        obtain ⟨w', a⟩ := hh.cta_wait r hcw
        exact ⟨w', up a⟩
      · change (final.mem.cell (readyAddr r)).readAs .nat ≠ some 1
        rw [(rmw_fire events).2.2 _ (by simp [readyAddr, counterAddr])]
        exact hh.clear r (fun j z hz => hn j z (up hz))
    · -- a producer's ready store
      rename_i last
      cases last
      · exact hsp.elim
      have hgp0 := hgp
      have G := (prod_groups keep r0 j0).2.1
      change prodGroup keep r0 j0 (.rmw Bool.true) = _ at hgp
      rw [hgp] at G
      simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at G
      obtain ⟨ha, he, rfl⟩ := G
      rcases h with ⟨ha', ev, v⟩
      simp only at ha he
      subst ha he
      set o := Occurrence.issued (Who.prod r0 j0).agent ⟨prodAgent r0 j0, readyEvent keep r0, v⟩ with ho
      have o0 : IsRdy keep r0 j0 o := ⟨v, rfl⟩
      have huh' : u.history = s.history ++ [o] := by rw [huh]; rfl
      have old : ∀ {i : Nat} {P : Occurrence → Prop}, ¬ P o → At u.history i P → At s.history i P := by
        intro i P hn a; rw [huh'] at a
        rcases a.split1 with a | ⟨-, hp⟩
        · exact a
        · exact (hn hp).elim
      have up : ∀ {i : Nat} {P : Occurrence → Prop}, At s.history i P → At u.history i P := fun a => by
        rw [huh']; exact a.append _
      have upL : ∀ {r j z}, LastAt s.history r j z → LastAt u.history r j z := fun a => by
        rw [huh']; exact a.append _
      have hlen : u.history.length = s.history.length + 1 := by rw [huh']; simp
      have nR : ∀ r j, ¬ IsRmw r j o := fun r j ⟨v, e⟩ => by have := issued_event e; simp [rmwEvent, readyEvent] at this
      have nW : ∀ r, ¬ IsWait r o := fun r e => by have := issued_event e; simp [readyEvent, readyWait] at this
      have nDo : ∀ r j, IsRdy keep r j o → r = r0 ∧ j = j0 := fun r j ⟨v, e⟩ =>
        (prodAgent_inj (Occurrence.issued.inj e).1).imp Eq.symm Eq.symm
      have hpo' : ∀ r j, ¬ (r = r0 ∧ j = j0) → u.pc (prodAgent r j) = s.pc (prodAgent r j) := fun r j e =>
        hpo (.prod r j) (fun h => by cases h; exact e ⟨rfl, rfl⟩)
      have hUp : u.pc (prodAgent r0 j0) = some (.ready (.prod .ready)) := by
        change Function.update s.pc (Who.prod r0 j0).agent _ (Who.prod r0 j0).agent = _
        rw [Function.update_self]; rfl
      have hS : LastC keep r0 j0 (s.pc (prodAgent r0 j0)) := by
        change LastC keep r0 j0 (s.pc (Who.prod r0 j0).agent); rw [atPC]; exact hgp0
      have hRN : ReadyNext keep r0 j0 (s.pc (prodAgent r0 j0)) := by
        change ReadyNext keep r0 j0 (s.pc (Who.prod r0 j0).agent); rw [atPC]; exact hgp0
      have hnP : ¬ Pending keep s r0 j0 := by
        change ¬ PendC keep r0 j0 (s.pc (Who.prod r0 j0).agent); rw [atPC]
        exact fun h0 => start_ne_last h0 hgp0
      have hP : ∀ r j, Pending keep u r j ↔ Pending keep s r j := by
        intro r j
        by_cases e : r = r0 ∧ j = j0
        · obtain ⟨rfl, rfl⟩ := e
          simp only [Pending]; rw [hUp]
          exact ⟨fun h => h.elim, fun h => (hnP h).elim⟩
        · simp only [Pending]; rw [hpo' r j e]
      have oldD : ∀ {r j z}, ¬ (r = r0 ∧ j = j0) → At u.history z (IsRdy keep r j) → At s.history z (IsRdy keep r j) :=
        fun e a => old (fun h => e (nDo _ _ h)) a
      refine ⟨fun o' ho' => ?_, fun r j i q hi hq => hh.inw_rmw r j i q (old issued_notInW hi) (old (nR r j) hq),
        fun r j q q' a b => hh.rmw_uniq r j q q' (old (nR r j) a) (old (nR r j) b),
        fun r j z hz => ?_, fun r w' hw => ?_, fun r j z z' a b => ?_,
        fun r k' hk => ?_, fun r j hp q hq => hh.pend_none r j ((hP r j).1 hp) q (old (nR r j) hq),
        fun r j hp => ?_, fun r j hl => ?_,
        fun r ⟨j, hj⟩ j' k' hk => hh.pend_noreset r ⟨j, (hP r j).1 hj⟩ j' k' (old issued_notReset hk),
        fun r j hn z hz => ?_, fun r hcw => ?_, fun r hn => ?_⟩
      · rw [huh'] at ho'
        rcases List.mem_append.mp ho' with ho' | ho'
        · exact hh.occ o' ho'
        · rw [List.mem_singleton] at ho'; subst ho'
          exact .inr ⟨.prod r0 j0, .prod (.rmw Bool.true), _, [], _, rfl, hgp0, List.mem_singleton_self _⟩
      · rcases hz with hz | hz
        · rw [huh'] at hz
          rcases hz.split1 with hz | ⟨rfl, hb⟩
          · exact upL (hh.last r j z (.inl hz))
          · obtain ⟨rfl, rfl⟩ := nDo r j hb
            exact upL (hh.last_pc r j hS)
        · exact upL (hh.last r j z (.inr (old issued_notReset hz)))
      · obtain ⟨j, z, hz, a⟩ := hh.wait_rdy r w' (old (nW r) hw)
        exact ⟨j, z, hz, up a⟩
      · rw [huh'] at a b
        rcases a.split1 with a' | ⟨rfl, ha⟩ <;> rcases b.split1 with b' | ⟨rfl, hb⟩
        · exact hh.rdy_uniq r j z z' a' b'
        · obtain ⟨rfl, rfl⟩ := nDo r j hb; exact (hh.next_rdy r j hRN z a').elim
        · obtain ⟨rfl, rfl⟩ := nDo r j ha; exact (hh.next_rdy r j hRN z' b').elim
        · rfl
      · obtain ⟨w', hw, a⟩ := hh.ctab_wait r k' (old issued_notCtaB hk)
        exact ⟨w', hw, up a⟩
      · obtain ⟨q, a⟩ := hh.fired r j (fun h => hp ((hP r j).2 h))
        exact ⟨q, up a⟩
      · by_cases e : r = r0 ∧ j = j0
        · obtain ⟨rfl, rfl⟩ := e
          exact (upL (hh.last_pc r j hS)).mono (by omega)
        · rw [hpo' r j e] at hl
          exact (upL (hh.last_pc r j hl)).mono (by omega)
      · by_cases e : r = r0 ∧ j = j0
        · obtain ⟨rfl, rfl⟩ := e
          rw [hUp] at hn; exact hn.elim
        · rw [hpo' r j e] at hn
          exact hh.next_rdy r j hn z (oldD e hz)
      · change ¬ CtaPre r (u.pc (Who.cta r).agent) at hcw
        rw [hpo (.cta r) (by simp)] at hcw
        obtain ⟨w', a⟩ := hh.cta_wait r hcw
        exact ⟨w', up a⟩
      · by_cases e : r = r0
        · subst e; exact (hn j0 s.history.length ⟨o, by rw [huh']; simp, o0⟩).elim
        · change (final.mem.cell (readyAddr r)).readAs .nat ≠ some 1
          rw [fireGroup_cell events (fun x hx k md hk => by
            simp only [List.mem_singleton] at hx; subst hx
            exact e (readyAddr_inj (acc_single hk)))]
          exact hh.clear r (fun j z hz => hn j z (up hz))
  · have hfree := grpAll_mem hgp (grp_free keep x p hsp)
    have hnp : ∀ r j, x ≠ .prod r j := by
      rintro r j rfl
      rcases p with s0 | i | s0 <;> try cases hgp
      cases s0 with
      | start => exact hsp trivial
      | rmw last =>
        cases last
        · simp [grpOf, (prod_groups keep r j).2.2.1] at hgp
        · exact hsp trivial
      | ready => simp [grpOf, (prod_groups keep r j).2.2.2.1] at hgp
      | stuck => simp [grpOf, (prod_groups keep r j).2.2.2.2] at hgp
    refine hinv_frame hh _ huh (fun o ho => ?_) (fun r j => hpo (.prod r j) (Ne.symm (hnp r j)))
      (fun r hcw => ?_) (fun r => fireGroup_cell events (fun e he => free_noacc (hfree e he) (.inr rfl)))
    · obtain ⟨e, he, rfl⟩ := List.mem_map.mp ho
      exact ⟨.inr ⟨x, p, h, t, e, rfl, hgp, he⟩, ⟨fun r j => free_not_rmw (hfree e he),
        fun r j => free_not_rdy (hfree e he), fun r => free_not_wait (hfree e he),
        fun r j => issued_notInW, fun r j => issued_notReset⟩, fun r hb => (issued_notCtaB hb).elim⟩
    · by_cases e : x = .cta r
      · subst e
        intro hpre
        change CtaPre r (s.pc (Who.cta r).agent) at hpre
        rw [atPC] at hpre
        obtain ⟨rfl, rfl⟩ := hpre
        exact free_not_wait (hfree _ (List.mem_cons_self ..)) (a := ctaAgent r) rfl
      · change ¬ CtaPre r (u.pc (Who.cta r).agent) at hcw
        rwa [hpo (.cta r) (Ne.symm e)] at hcw

/-- **`HInv` is preserved by every step.** -/
theorem hinv_step {keep : Bool} {w : CellWrites} {s u : Config PC} {ch : Choice} (hu : UInv keep w s)
    (hi : GInv keep s) (hc : CInv keep s) (hh : HInv keep s) (st : step (launch keep w) s ch u) : HInv keep u := by
  have hcu := cinv_step hu hi hc st
  have hu0 := hu
  obtain ⟨_, hdom, hpend, _, _⟩ := hu
  cases st with
  | @segment a p seg mem atPC hcode _ _ success =>
    subst hcode
    obtain ⟨x, rfl⟩ := hdom a (by rw [atPC]; exact Option.some_ne_none _)
    have hx := hi x
    rw [atPC] at hx
    have hI : Inv keep x p (s.mem.view x.agent) := by
      rcases hx with hx | rfl
      · exact hx
      · exact (hc.2.2 x atPC).elim
    have g : (stagesOf keep x).guard p (s.mem.view (stagesOf keep x).agent) := by
      have hag : (stagesOf keep x).agent = x.agent := by cases x <;> rfl
      rw [hag]; exact inv_guard hI
    have hnx : ((launch keep w).program x.agent).next p s.mem =
        fixedNext ((stagesOf keep x).cont p) (grpOf keep x p) := by
      rw [launch_program]; exact (stagesOf_good keep x).next p s.mem g
    rw [hnx]
    rw [launch_program] at success ⊢
    exact hinv_seg hh hc atPC hI success
  | fire atPC _ events => exact hinv_fire hh hu0 hcu atPC events
  | deliver outstanding _ _ _ _ _ _ =>
    rw [hpend] at outstanding
    simp at outstanding

/-- **The history invariant along every run** from launch registers, zero counters and
clear ready words. -/
theorem hinv_run {keep : Bool} {w : CellWrites} {init : DistState} {sched : Schedule} {f : Config PC}
    (hstart : ∀ x : Who, Inv keep x (startOf x) (init.view x.agent)) (hz : CounterZero init) (hr : ReadyClear init)
    (run : Run (launch keep w) ((launch keep w).initial init) sched f) : HInv keep f := by
  have key : ∀ s sched f, Run (launch keep w) s sched f → UInv keep w s → GInv keep s → CInv keep s →
      HInv keep s → HInv keep f := by
    intro s sched f run
    induction run with
    | nil => exact fun _ _ _ hh => hh
    | cons st _ ih =>
      exact fun hu hg hc hh => ih (uinv_step hu st) (ginv_step hu hg st) (cinv_step hu hg hc st) (hinv_step hu hg hc hh st)
  exact key _ _ _ run (uinv_init keep w init) (ginv_init keep w init hstart) (cinv_init keep w init hz)
    (hinv_init keep w init hr)

#axiomsClean readyClear_install
#axiomsClean hinv_step
#axiomsClean hinv_run
#print_trust_assumptions hinv_run

end
end VeriTile.Bench.MoeReduceRS.A2AConsumerHist
