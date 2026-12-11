-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/moe_reduce_rs.py:243-246,573-619
-- Licence: MIT
-- Changes: the race case split of the launch and its data-race freedom
import bench.dist.moe.moe_reduce_rs.Proofs.A2AConsumerHist

/-! Step 2 of the source-level D4 consumer obligations (#187), part 2, item 2 (DRF),
fifth step: the launch is data-race free (`a2a_drf`).

Two accesses of one cell in a history of the launch, one of them a write, by different
agents:
- two event accesses are atomic for each other (`evOk_atomicFor`);
- a segment and an event can share only a counter: the last producer's reset and the other
  producer's RMW, ordered by reads-from on the counter and program order;
- two segments can share only an `input` row (the producer's store and the consumer's
  load, ordered by store →po→ RMW →rf→ RMW →po→ ready store →rf→ wait →po→ load), a
  `symm` cell (one writer each) or a counter (one reset per rank).
-/

namespace VeriTile.Bench.MoeReduceRS.A2AConsumerRace
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Dist.Frontend.RegionHandoff
open VeriTile.Bench.MoeReduceRS VeriTile.Bench.MoeReduceRS.A2AConsumer
open VeriTile.Bench.MoeReduceRS.A2AConsumerRun VeriTile.Bench.MoeReduceRS.A2AConsumerCta
open VeriTile.Bench.MoeReduceRS.A2AConsumerCuts VeriTile.Bench.MoeReduceRS.A2AConsumerLaunch
open VeriTile.Bench.MoeReduceRS.A2AConsumerProducer VeriTile.Bench.MoeReduceRS.A2AConsumerSound
open VeriTile.Bench.MoeReduceRS.A2AConsumerGuards VeriTile.Bench.MoeReduceRS.A2AConsumerCounter
open VeriTile.Bench.MoeReduceRS.A2AConsumerDRF VeriTile.Bench.MoeReduceRS.A2AConsumerFoot
open VeriTile.Bench.MoeReduceRS.A2AConsumerEvents VeriTile.Bench.MoeReduceRS.A2AConsumerHist
noncomputable section

/-! ### One producer reads 1 per rank -/

theorem last_uniq {keep : Bool} {s : Config PC} (hh : HInv keep s) {r j j' : Fin 2} {z z' : Nat}
    (a : LastAt s.history r j z) (b : LastAt s.history r j' z') : j = j' := by
  by_contra hne
  obtain ⟨q, -, hq, ho⟩ := a
  obtain ⟨q₁, -, hq₁, ho₁⟩ := b
  obtain ⟨q', hq', a', -⟩ := ho j' (Ne.symm hne)
  obtain ⟨q₁', hq₁', b', -⟩ := ho₁ j hne
  have e1 := hh.rmw_uniq r j' q' q₁ a' hq₁
  have e2 := hh.rmw_uniq r j q₁' q b' hq
  omega

theorem rdy_one {keep : Bool} {s : Config PC} (hh : HInv keep s) {r j j' : Fin 2} {z z' : Nat}
    (a : At s.history z (IsRdy keep r j)) (b : At s.history z' (IsRdy keep r j')) : z = z' := by
  have e := last_uniq hh (hh.last r j z (.inl a)) (hh.last r j' z' (.inl b))
  subst e
  exact hh.rdy_uniq r j z z' a b

/-! ### Where the accesses of an occurrence are -/

theorem seg_access {a : Agent} {R W : Set Addr} {p : Addr} {k : AccessKind} {m : Mode}
    (h : (Occurrence.segment a R W).access p k m) : m = .plain ∧ ((k = .load ∧ p ∈ R) ∨ (k = .store ∧ p ∈ W)) := by
  cases k <;> cases m <;> simp_all [Occurrence.access]

/-- The events of the three special groups: a counter RMW, a ready store, the wait. -/
def SyncAcc (keep : Bool) (o : Occurrence) (k : AccessKind) (q : Addr) (m : Mode) : Prop :=
  (∃ r j, IsRmw r j o ∧ q = counterAddr r ∧ k = .update ∧ m = .atomic .gpu .acqRel) ∨
  (∃ r j, IsRdy keep r j o ∧ q = readyAddr r ∧ k = .store) ∨
  (∃ r, IsWait r o ∧ q = readyAddr r ∧ k = .load)

theorem special_acc {keep : Bool} {x : Who} {p : PC} {hd : Emission} {t : List Emission} {e : Emission}
    (hg : grpOf keep x p = some (hd, t)) (he : e ∈ hd :: t) (hs : Special x p) {k : AccessKind}
    {q : Addr} {m : Mode} (hk : (k, q, m) ∈ e.event.accesses) : SyncAcc keep (.issued x.agent e) k q m := by
  rcases x with r | ⟨r, t0⟩ | ⟨r, j⟩ <;> rcases p with s0 | i | s0 <;> (try exact hs.elim) <;>
    (try cases s0) <;> (try exact hs.elim) <;> (try (rename_i last; cases last)) <;> (try exact hs.elim)
  · change cpcGroup r .start = _ at hg
    simp only [cpcGroup, oneEvent, Option.some.injEq, Prod.mk.injEq] at hg
    obtain ⟨rfl, rfl⟩ := hg
    simp only [List.mem_singleton] at he; subst he
    simp [readyWait, Event.accesses] at hk
    obtain ⟨rfl, rfl, rfl⟩ := hk
    exact .inr (.inr ⟨r, rfl, rfl, rfl⟩)
  · obtain ⟨f, hf, -, -⟩ := rmw_group keep r j
    rw [hf] at hg
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj hg)
    simp only [List.mem_singleton] at he; subst he
    simp [rmwEvent, Event.accesses] at hk
    obtain ⟨rfl, rfl, rfl⟩ := hk
    exact .inl ⟨r, j, ⟨_, rfl⟩, rfl, rfl, rfl⟩
  · have G := (prod_groups keep r j).2.1
    change prodGroup keep r j (.rmw Bool.true) = _ at hg
    rw [hg] at G
    simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at G
    obtain ⟨ha, hev, rfl⟩ := G
    simp only [List.mem_singleton] at he; subst he
    rcases e with ⟨ha', ev, v⟩
    simp only at ha hev hk
    subst ha hev
    simp [Event.accesses] at hk
    obtain ⟨rfl, rfl, rfl⟩ := hk
    exact .inr (.inl ⟨r, j, ⟨v, rfl⟩, rfl, rfl⟩)

/-- An event of a group of the launch that touches a counter or a ready word is a counter
RMW, a ready store or the consumer's wait. -/
theorem issued_sync {keep : Bool} {a : Agent} {e : Emission} (ho : OccOk keep (.issued a e)) {k : AccessKind}
    {q : Addr} {m : Mode} (hk : (k, q, m) ∈ e.event.accesses) (hq : q.region = "counter" ∨ q.region = "ready") :
    SyncAcc keep (.issued a e) k q m := by
  rcases ho with ⟨x, p, R, W, h, -⟩ | ⟨x, p, hd, t, e', h, hg, he⟩
  · cases h
  · obtain ⟨rfl, rfl⟩ := Occurrence.issued.inj h
    by_cases hs : Special x p
    · exact special_acc hg he hs hk
    · exact (free_noacc (grpAll_mem hg (grp_free keep x p hs) e he) hq k m hk).elim

theorem issued_ok {keep : Bool} {a : Agent} {e : Emission} (ho : OccOk keep (.issued a e)) {k : AccessKind}
    {q : Addr} {m : Mode} (hk : (k, q, m) ∈ e.event.accesses) : evOk e.actor (k, q, m) = Bool.true := by
  rcases ho with ⟨x, p, R, W, h, -⟩ | ⟨x, p, hd, t, e', h, hg, he⟩
  · cases h
  · obtain ⟨rfl, rfl⟩ := Occurrence.issued.inj h
    exact List.all_eq_true.mp (grpAll_mem hg (grp_ok keep x p) e he) _ hk

/-- An event of a group of the launch touches no `input`, `symm` or `gemm_out` cell. -/
theorem issued_noData {keep : Bool} {a : Agent} {e : Emission} (ho : OccOk keep (.issued a e)) {k : AccessKind}
    {q : Addr} {m : Mode} (hk : (k, q, m) ∈ e.event.accesses)
    (hq : q.region = "input" ∨ q.region = "symm" ∨ q.region = "gemm_out") : False := by
  rcases ho with ⟨x, p, R, W, h, -⟩ | ⟨x, p, hd, t, e', h, hg, he⟩
  · cases h
  · obtain ⟨rfl, rfl⟩ := Occurrence.issued.inj h
    by_cases hs : Special x p
    · rcases special_acc hg he hs hk with ⟨r, j, -, rfl, -⟩ | ⟨r, j, -, rfl, -⟩ | ⟨r, -, rfl, -⟩ <;>
        rcases hq with hq | hq | hq <;> simp [counterAddr, readyAddr] at hq
    · have := List.all_eq_true.mp (grpAll_mem hg (grp_free keep x p hs) e he) _ hk
      rcases hq with hq | hq | hq <;> simp [segFree, hq] at this

/-! ### Who touches what, by footprint -/

theorem foot_roleW {x : Who} {p : PC} {q : Addr} (h : footW x p q = Bool.true) :
    (∃ r : Fin 2, x = .cta r ∧ q.region = "symm" ∧ q.offset = r) ∨
    (∃ r j : Fin 2, x = .prod r j ∧ p = .prod .start ∧ q.space = .global r ∧ q.region = "input" ∧ q.offset / 2 = j) ∨
    (∃ r j : Fin 2, x = .prod r j ∧ p = .prod .ready ∧ q = counterAddr r) := by
  rcases x with r | ⟨r, t⟩ | ⟨r, j⟩ <;> rcases p with s | i | s <;> (try cases s) <;>
    simp [footW, ctaW, prodW, resetW] at h
  · exact .inl ⟨r, rfl, h⟩
  · exact .inr (.inl ⟨r, j, rfl, rfl, h.1.1, h.1.2, h.2⟩)
  · exact .inr (.inr ⟨r, j, rfl, rfl, h⟩)

theorem foot_roleR {x : Who} {p : PC} {q : Addr} (h : footR x p q = Bool.true) :
    (∃ r : Fin 2, x = .cta r ∧ p = .cta .afterReady ∧ q.space = .global r ∧ q.region = "input") ∨
    q.region = "gemm_out" := by
  rcases x with r | ⟨r, t⟩ | ⟨r, j⟩ <;> rcases p with s | i | s <;> (try cases s) <;>
    simp [footR, ctaR, prodR] at h
  · exact .inl ⟨r, rfl, rfl, h⟩
  · exact .inr h

/-! ### Happens-before edges -/

theorem At.prog {h : History} {i : Nat} {P : Occurrence → Prop} {a : Agent} (at_ : At h i P)
    (hp : ∀ o, P o → o.program? = some a) : At h i (fun o => o.program? = some a) := by
  obtain ⟨o, ho, po⟩ := at_
  exact ⟨o, ho, hp o po⟩

theorem po_hb {keep : Bool} {w : CellWrites} {h : History} {p : Addr} {i j : Nat} {a : Agent}
    (hi : At h i (fun o => o.program? = some a)) (hj : At h j (fun o => o.program? = some a)) (lt : i < j) :
    HB (launch keep w) h p i j := by
  obtain ⟨x, hx, ex⟩ := hi
  obtain ⟨y, hy, ey⟩ := hj
  exact .single ⟨x, y, hx, hy, lt, .inl ⟨a, ex, ey⟩⟩

theorem rmw_prog {r j : Fin 2} : ∀ o, IsRmw r j o → o.program? = some (prodAgent r j) := by
  rintro o ⟨v, rfl⟩; rfl
theorem rdy_prog {keep : Bool} {r j : Fin 2} : ∀ o, IsRdy keep r j o → o.program? = some (prodAgent r j) := by
  rintro o ⟨v, rfl⟩; rfl
theorem wait_prog {r : Fin 2} : ∀ o, IsWait r o → o.program? = some (ctaAgent r) := by
  rintro o rfl; rfl
theorem inw_prog {r j : Fin 2} : ∀ o, IsInW r j o → o.program? = some (prodAgent r j) := by
  rintro o ⟨R, W, rfl, -⟩; rfl
theorem reset_prog {r j : Fin 2} : ∀ o, IsReset r j o → o.program? = some (prodAgent r j) := by
  rintro o ⟨R, W, rfl, -⟩; rfl
theorem ctab_prog {r : Fin 2} : ∀ o, IsCtaB r o → o.program? = some (ctaAgent r) := by
  rintro o ⟨R, W, rfl, -⟩; rfl

theorem counterAddr_ne_readyAddr (r r' : Nat) : counterAddr r ≠ readyAddr r' := by
  simp [counterAddr, readyAddr]

theorem mem_hist {h : History} {k : Nat} {o : Occurrence} (hk : h[k]? = some o) : o ∈ h :=
  List.mem_of_getElem? hk

/-- **Reads-from on the counter.** The other producer's RMW at `q'` synchronizes with the
RMW at `q` that read 1, when no reset of the counter lies between. -/
theorem rf_counter {keep : Bool} {w : CellWrites} {s : Config PC} (hh : HInv keep s) {p : Addr} {r j j' : Fin 2}
    {q' q : Nat} (a : At s.history q' (IsRmw r j')) (b : At s.history q (IsRmw r j)) (lt : q' < q)
    (nores : ∀ k, q' < k → k < q → ∀ j'', ¬ At s.history k (IsReset r j'')) :
    HB (launch keep w) s.history p q' q := by
  obtain ⟨x, hx, v, rfl⟩ := a
  obtain ⟨y, hy, v', rfl⟩ := b
  refine SyncEdge.hb_of_readsFrom (rel := (prodAgent r j', rmwEvent r)) (acq := (prodAgent r j, rmwEvent r))
    (c := .word (counterAddr r)) (m := .atomic .gpu .acqRel)
    ⟨.word (counterAddr r), .atomic .gpu .acqRel, .atomic .gpu .acqRel, rfl, rfl, rfl, rfl, rfl, rfl⟩
    (by rw [hx]; rfl) (by rw [hy]; rfl) rfl ⟨lt, fun k o h1 h2 hk => ?_, id⟩
  intro kd md hacc hwr
  rcases hh.occ o (mem_hist hk) with ⟨X, pX, R, W, rfl, hR, hW⟩ | ⟨X, pX, hd, t, e, rfl, hg, he⟩
  · obtain ⟨-, hl | hs⟩ := seg_access hacc
    · rw [hl.1] at hwr; cases hwr
    · obtain ⟨r', j'', rfl, rfl, hq⟩ : ∃ r' j'', X = .prod r' j'' ∧ pX = .prod .ready ∧ counterAddr r = counterAddr r' := by
        rcases foot_roleW (hW _ hs.2) with ⟨r', -, hq, -⟩ | ⟨r', j'', -, -, -, hq, -⟩ | ⟨r', j'', e1, e2, hq⟩
        · simp [counterAddr] at hq
        · simp [counterAddr] at hq
        · exact ⟨r', j'', e1, e2, hq⟩
      have e := counterAddr_inj hq
      subst e
      exact (nores k h1 h2 j'' ⟨_, hk, R, W, rfl, hs.2⟩).elim
  · change (kd, counterAddr r, md) ∈ e.event.accesses at hacc
    rcases issued_sync (.inr ⟨X, pX, hd, t, e, rfl, hg, he⟩) hacc (.inl rfl) with
      ⟨r', j'', -, -, rfl, rfl⟩ | ⟨r', j'', -, hq, -⟩ | ⟨r', -, hq, -⟩
    · exact ⟨rfl, _, _, rfl⟩
    · exact (counterAddr_ne_readyAddr _ _ hq).elim
    · exact (counterAddr_ne_readyAddr _ _ hq).elim

/-- **Reads-from on the ready word.** The ready store synchronizes with the consumer's
wait. -/
theorem rf_ready {keep : Bool} {w : CellWrites} {s : Config PC} (hh : HInv keep s) {p : Addr} {r j : Fin 2}
    {z wt : Nat} (a : At s.history z (IsRdy keep r j)) (b : At s.history wt (IsWait r)) (lt : z < wt) :
    HB (launch keep w) s.history p z wt := by
  have az := a
  obtain ⟨x, hx, v, rfl⟩ := a
  obtain ⟨y, hy, rfl⟩ := b
  refine SyncEdge.hb_of_readsFrom (rel := (prodAgent r j, readyEvent keep r)) (acq := (ctaAgent r, readyWait r))
    (c := .word (readyAddr r)) (m := .atomic (if keep then .sys else .gpu) .release)
    ⟨.word (readyAddr r), .atomic (if keep then .sys else .gpu) .release, .atomic .gpu .acquire, rfl, rfl,
      rfl, rfl, by cases keep <;> first | rfl | exact True.intro, rfl⟩
    (by rw [hx]; rfl) (by rw [hy]; rfl) rfl ⟨lt, fun k o h1 h2 hk => ?_, id⟩
  intro kd md hacc hwr
  rcases hh.occ o (mem_hist hk) with ⟨X, pX, R, W, rfl, hR, hW⟩ | ⟨X, pX, hd, t, e, rfl, hg, he⟩
  · obtain ⟨-, hl | hs⟩ := seg_access hacc
    · rw [hl.1] at hwr; cases hwr
    · have := hW _ hs.2; rw [footW_ready] at this; cases this
  · change (kd, readyAddr r, md) ∈ e.event.accesses at hacc
    rcases issued_sync (.inr ⟨X, pX, hd, t, e, rfl, hg, he⟩) hacc (.inr rfl) with
      ⟨r', j'', -, hq, -⟩ | ⟨r', j'', hd', hq, -⟩ | ⟨r', -, -, rfl⟩
    · exact (counterAddr_ne_readyAddr _ _ hq.symm).elim
    · have e := readyAddr_inj hq.symm
      subst e
      have := rdy_one hh az ⟨_, hk, hd'⟩
      omega
    · cases hwr

/-! ### The orders -/

/-- **The payload.** A producer's `input` store comes before the consumer's `input` load of
its rank, and happens before it: store →po→ RMW →rf→ RMW →po→ ready store →rf→ wait →po→
load. -/
theorem input_hb {keep : Bool} {w : CellWrites} {s : Config PC} (hh : HInv keep s) {p : Addr} {r j : Fin 2}
    {iw ib : Nat} (hw : At s.history iw (IsInW r j)) (hb : At s.history ib (IsCtaB r)) :
    iw < ib ∧ HB (launch keep w) s.history p iw ib := by
  obtain ⟨wt, hwb, aw⟩ := hh.ctab_wait r ib hb
  obtain ⟨j1, z, hz, az⟩ := hh.wait_rdy r wt aw
  obtain ⟨q1, hq1, a1, ho⟩ := hh.last r j1 z (.inl az)
  have tail : HB (launch keep w) s.history p q1 ib :=
    ((po_hb (At.prog a1 rmw_prog) (At.prog az rdy_prog) hq1).trans (rf_ready hh az aw hz)).trans
      (po_hb (At.prog aw wait_prog) (At.prog hb ctab_prog) hwb)
  by_cases e : j = j1
  · subst e
    have := hh.inw_rmw r j iw q1 hw a1
    exact ⟨by omega, (po_hb (At.prog hw inw_prog) (At.prog a1 rmw_prog) this).trans tail⟩
  · obtain ⟨q', hq', a', nores⟩ := ho j e
    have := hh.inw_rmw r j iw q' hw a'
    exact ⟨by omega, ((po_hb (At.prog hw inw_prog) (At.prog a' rmw_prog) this).trans
      (rf_counter hh a' a1 hq' nores)).trans tail⟩

/-- **The counter reset.** The last producer's reset comes after the other producer's RMW,
and happens after it: RMW →rf→ RMW →po→ reset. -/
theorem reset_hb {keep : Bool} {w : CellWrites} {s : Config PC} (hh : HInv keep s) {p : Addr} {r j j' : Fin 2}
    (hne : j ≠ j') {a b : Nat} (ha : At s.history a (IsReset r j)) (hb : At s.history b (IsRmw r j')) :
    b < a ∧ HB (launch keep w) s.history p b a := by
  obtain ⟨q, hqa, aq, ho⟩ := hh.last r j a (.inr ha)
  obtain ⟨q', hq', a', nores⟩ := ho j' (Ne.symm hne)
  have e := hh.rmw_uniq r j' q' b a' hb
  subst e
  exact ⟨by omega, (rf_counter hh a' aq hq' nores).trans (po_hb (At.prog aq rmw_prog) (At.prog ha reset_prog) hqa)⟩

/-- Two segments of different agents that touch one cell, the first writing it. -/
theorem seg_pair {keep : Bool} {w : CellWrites} {s : Config PC} (hh : HInv keep s) {q : Addr} {a b : Nat}
    {X Y : Who} {pX pY : PC} {RX WX RY WY : Set Addr} (hXY : X ≠ Y)
    (ha : s.history[a]? = some (.segment X.agent RX WX)) (hb : s.history[b]? = some (.segment Y.agent RY WY))
    (hWX : ∀ c ∈ WX, footW X pX c = Bool.true) (hRY : ∀ c ∈ RY, footR Y pY c = Bool.true)
    (hWY : ∀ c ∈ WY, footW Y pY c = Bool.true) (hqa : q ∈ WX) (hqb : q ∈ RY ∨ q ∈ WY) :
    (a < b → HB (launch keep w) s.history q a b) ∧ (b < a → HB (launch keep w) s.history q b a) := by
  rcases foot_roleW (hWX q hqa) with ⟨r, rfl, hq1, hq2⟩ | ⟨r, j, rfl, rfl, hsp, hq1, hq2⟩ | ⟨r, j, rfl, rfl, rfl⟩
  · -- a `symm` cell: one writer
    rcases hqb with hqb | hqb
    · rcases foot_roleR (hRY q hqb) with ⟨r', -, -, -, h⟩ | h <;> rw [hq1] at h <;> simp at h
    · rcases foot_roleW (hWY q hqb) with ⟨r', rfl, -, h⟩ | ⟨r', j', -, -, -, h, -⟩ | ⟨r', j', -, -, h⟩
      · exact (hXY (by rw [hq2] at h; rw [Fin.ext h])).elim
      · rw [hq1] at h; simp at h
      · rw [h] at hq1; simp [counterAddr] at hq1
  · -- an `input` row
    rcases hqb with hqb | hqb
    · rcases foot_roleR (hRY q hqb) with ⟨r', rfl, -, hs', -⟩ | h
      · have e : r = r' := by rw [hsp] at hs'; simp at hs'; exact Fin.ext hs'
        subst e
        obtain ⟨lt, hb'⟩ := input_hb (w := w) (p := q) hh (r := r) (j := j)
          ⟨_, ha, RX, WX, rfl, q, hqa, hq1⟩ ⟨_, hb, RY, WY, rfl, q, hqb, hq1⟩
        exact ⟨fun _ => hb', fun h => absurd lt (by omega)⟩
      · rw [hq1] at h; simp at h
    · rcases foot_roleW (hWY q hqb) with ⟨r', -, h, -⟩ | ⟨r', j', rfl, -, hs', -, ho'⟩ | ⟨r', j', -, -, h⟩
      · rw [hq1] at h; simp at h
      · have e1 : r = r' := by rw [hsp] at hs'; simp at hs'; exact Fin.ext hs'
        have e2 : j = j' := Fin.ext (hq2.symm.trans ho')
        subst e1 e2
        exact (hXY rfl).elim
      · rw [h] at hq1; simp [counterAddr] at hq1
  · -- a counter: one reset per rank
    rcases hqb with hqb | hqb
    · rcases foot_roleR (hRY _ hqb) with ⟨r', -, -, -, h⟩ | h <;> simp [counterAddr] at h
    · rcases foot_roleW (hWY _ hqb) with ⟨r', -, h, -⟩ | ⟨r', j', -, -, -, h, -⟩ | ⟨r', j', rfl, rfl, h⟩
      · simp [counterAddr] at h
      · simp [counterAddr] at h
      · have e := counterAddr_inj h
        subst e
        have := last_uniq hh (hh.last r j a (.inr ⟨_, ha, RX, WX, rfl, hqa⟩))
          (hh.last r j' b (.inr ⟨_, hb, RY, WY, rfl, hqb⟩))
        subst this
        exact (hXY rfl).elim

/-! ### Data-race freedom -/

/-- **D4 consumer launch: data-race free.** On every run of the launch from the launch
registers, zero counters (`CounterZero`) and clear ready words (`ReadyClear`), no two
accesses of one cell by different agents, one of them a write, are unordered by
happens-before unless they are atomic for each other. `a2a_drf` covers all runs and reaches
past the chunk-ready wait and the grid barrier; its payload case is not vacuous:
`A2AConsumerComplete.a2a_completes` (on a concrete first-call state, `A2AConsumerComplete.firstCall_completes`) gives a finished run of this launch, from these premises
with `WordsZero`, in which the ready wait fires (W1). -/
theorem a2a_drf {keep : Bool} {w : CellWrites} {init : DistState}
    (hstart : ∀ x : Who, Inv keep x (startOf x) (init.view x.agent)) (hz : CounterZero init) (hr : ReadyClear init) :
    DRF (launch keep w) init := by
  rintro sched f run ⟨i, j, x, y, p, k, k', m, m', lt, hx, hy, ax, ay, wr, natom, nhb⟩
  have hh := hinv_run hstart hz hr run
  have Ox := hh.occ x (mem_hist hx)
  have Oy := hh.occ y (mem_hist hy)
  have prog : ∀ {o}, OccOk keep o → ∃ X : Who, o.program? = some X.agent := by
    intro o ho
    rcases ho with ⟨X, -, -, -, rfl, -⟩ | ⟨X, -, -, -, -, rfl, -⟩ <;> exact ⟨X, rfl⟩
  obtain ⟨X, hX⟩ := prog Ox
  obtain ⟨Y, hY⟩ := prog Oy
  by_cases hXY : X = Y
  · subst hXY; exact nhb (.single ⟨x, y, hx, hy, lt, .inl ⟨_, hX, hY⟩⟩)
  rcases Ox with ⟨X', pX, RX, WX, rfl, hRX, hWX⟩ | ⟨X', pX, hdx, tx, ex, rfl, hgx, hex⟩ <;>
    rcases Oy with ⟨Y', pY, RY, WY, rfl, hRY, hWY⟩ | ⟨Y', pY, hdy, ty, ey, rfl, hgy, hey⟩ <;>
    obtain rfl : X = X' := (Who.agent_inj (Option.some.inj hX)).symm <;>
    obtain rfl : Y = Y' := (Who.agent_inj (Option.some.inj hY)).symm
  · -- two segments
    obtain ⟨-, hka⟩ := seg_access ax
    obtain ⟨-, hkb⟩ := seg_access ay
    rcases hka with ⟨rfl, hqa⟩ | ⟨rfl, hqa⟩
    · rcases hkb with ⟨rfl, hqb⟩ | ⟨rfl, hqb⟩
      · simp [AccessKind.writes] at wr
      · exact nhb ((seg_pair (w := w) hh (Ne.symm hXY) hy hx hWY hRX hWX hqb (.inl hqa)).2 lt)
    · exact nhb ((seg_pair (w := w) hh hXY hx hy hWX hRY hWY hqa (hkb.imp (·.2) (·.2))).1 lt)
  · -- a segment, then an event
    change (k', p, m') ∈ ey.event.accesses at ay
    obtain ⟨-, hka⟩ := seg_access ax
    have Oy : OccOk keep (.issued Y.agent ey) := .inr ⟨Y, pY, hdy, ty, ey, rfl, hgy, hey⟩
    rcases hka with ⟨-, hqa⟩ | ⟨-, hqa⟩
    · rcases foot_roleR (hRX p hqa) with ⟨r, -, -, -, h⟩ | h
      · exact issued_noData Oy ay (.inl h)
      · exact issued_noData Oy ay (.inr (.inr h))
    · rcases foot_roleW (hWX p hqa) with ⟨r, -, h, -⟩ | ⟨r, j0, -, -, -, h, -⟩ | ⟨r, j0, rfl, rfl, rfl⟩
      · exact issued_noData Oy ay (.inr (.inl h))
      · exact issued_noData Oy ay (.inl h)
      · rcases issued_sync Oy ay (.inl rfl) with ⟨r', j', hrm, hq, -⟩ | ⟨r', j', -, hq, -⟩ | ⟨r', -, hq, -⟩
        · have e := counterAddr_inj hq
          subst e
          have hne : j0 ≠ j' := by
            rintro rfl
            obtain ⟨v, hv⟩ := hrm
            exact hXY (Who.agent_inj (Occurrence.issued.inj hv).1).symm
          obtain ⟨hlt, -⟩ := reset_hb (w := w) (p := counterAddr r) hh hne ⟨_, hx, RX, WX, rfl, hqa⟩ ⟨_, hy, hrm⟩
          omega
        · exact counterAddr_ne_readyAddr _ _ hq
        · exact counterAddr_ne_readyAddr _ _ hq
  · -- an event, then a segment
    change (k, p, m) ∈ ex.event.accesses at ax
    obtain ⟨-, hkb⟩ := seg_access ay
    have Ox : OccOk keep (.issued X.agent ex) := .inr ⟨X, pX, hdx, tx, ex, rfl, hgx, hex⟩
    rcases hkb with ⟨-, hqb⟩ | ⟨-, hqb⟩
    · rcases foot_roleR (hRY p hqb) with ⟨r, -, -, -, h⟩ | h
      · exact issued_noData Ox ax (.inl h)
      · exact issued_noData Ox ax (.inr (.inr h))
    · rcases foot_roleW (hWY p hqb) with ⟨r, -, h, -⟩ | ⟨r, j0, -, -, -, h, -⟩ | ⟨r, j0, rfl, rfl, rfl⟩
      · exact issued_noData Ox ax (.inr (.inl h))
      · exact issued_noData Ox ax (.inl h)
      · rcases issued_sync Ox ax (.inl rfl) with ⟨r', j', hrm, hq, -⟩ | ⟨r', j', -, hq, -⟩ | ⟨r', -, hq, -⟩
        · have e := counterAddr_inj hq
          subst e
          have hne : j0 ≠ j' := by
            rintro rfl
            obtain ⟨v, hv⟩ := hrm
            exact hXY (Who.agent_inj (Occurrence.issued.inj hv).1)
          exact nhb (reset_hb (w := w) hh hne ⟨_, hy, RY, WY, rfl, hqb⟩ ⟨_, hx, hrm⟩).2
        · exact counterAddr_ne_readyAddr _ _ hq
        · exact counterAddr_ne_readyAddr _ _ hq
  · -- two events: atomic for each other
    change (k, p, m) ∈ ex.event.accesses at ax
    change (k', p, m') ∈ ey.event.accesses at ay
    exact natom (evOk_atomicFor (issued_ok (.inr ⟨X, pX, hdx, tx, ex, rfl, hgx, hex⟩) ax)
      (issued_ok (.inr ⟨Y, pY, hdy, ty, ey, rfl, hgy, hey⟩) ay))

#axiomsClean rf_counter
#axiomsClean rf_ready
#axiomsClean input_hb
#axiomsClean reset_hb
#axiomsClean a2a_drf
#print_trust_assumptions a2a_drf

end
end VeriTile.Bench.MoeReduceRS.A2AConsumerRace
