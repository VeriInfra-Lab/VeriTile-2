-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/moe_reduce_rs.py:243-246,573-619
-- Licence: MIT
-- Changes: the values of the launch's synchronization words along every run, from the agents' positions
import bench.dist.moe.moe_reduce_rs.Proofs.A2AConsumerMeasure

/-! Step 2 of the source-level D4 consumer obligations (#187), part 2, item 3
(`Completes`), second step: the value of every word and barrier counter that a wait of
the launch reads, as a function of the agents' positions (`WInv`), on every run.

- The region-handoff entry word of rank `r` reads 1 once the CTA has made its entry
  (position 8), else 0; the exit word reads the number of lanes that have made their exit
  (position 12).
- `symm_barrier[q][i]` reads 1 while lane `q` of rank `i` has set it (position 4) and
  lane `i` of rank `q` has not reset it (position 6), else 0; a lane resets only after the
  other has set (`order`).
- The `__syncthreads` counter of rank `r` counts the lanes that arrived (position 8); the
  grid barrier counter of rank `r` counts the CTA's arrival (position 4).
- The ready word of rank `r` reads 1 at the last producer's `.ready` stage, and once
  neither producer of rank `r` is pending, unless the last producer has not stored yet.

The launch state needs a new named premise, `WordsZero`: the handoff words and the
`symm_barrier` words read as the natural 0. `WordsZero` is `Words.Valid.zero` of the
frontend's handoff words together with the host's zeroed `symm_barrier`.
-/

namespace VeriTile.Bench.MoeReduceRS.A2AConsumerWords
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Dist.Frontend.RegionHandoff
open VeriTile.Bench.MoeReduceRS VeriTile.Bench.MoeReduceRS.A2AConsumer
open VeriTile.Bench.MoeReduceRS.A2AConsumerRun VeriTile.Bench.MoeReduceRS.A2AConsumerCta
open VeriTile.Bench.MoeReduceRS.A2AConsumerCuts VeriTile.Bench.MoeReduceRS.A2AConsumerLaunch
open VeriTile.Bench.MoeReduceRS.A2AConsumerProducer VeriTile.Bench.MoeReduceRS.A2AConsumerSound
open VeriTile.Bench.MoeReduceRS.A2AConsumerGuards VeriTile.Bench.MoeReduceRS.A2AConsumerCounter
open VeriTile.Bench.MoeReduceRS.A2AConsumerDRF VeriTile.Bench.MoeReduceRS.A2AConsumerFoot
open VeriTile.Bench.MoeReduceRS.A2AConsumerHist VeriTile.Bench.MoeReduceRS.A2AConsumerMeasure
open VeriTile.Bench.MoeReduceRS.A2AConsumerEvents
open private bumpMem from VeriTile.Dist.Exec
noncomputable section

/-! ### The words and the invariant -/

def entryW (r : Nat) : Addr := perCta.entry ⟨r, [0]⟩
def exitW (r : Nat) : Addr := perCta.exit ⟨r, [0]⟩

def posAt (s : Config PC) (x : Who) : Nat := pos x (s.pc x.agent)

def ReadyOne (s : Config PC) (r : Nat) : Prop := (s.mem.cell (readyAddr r)).readAs .nat = some 1

/-- **Named premise `WordsZero`:** the region-handoff entry and exit words of both CTAs
and the four `symm_barrier` words read as the natural 0. -/
def WordsZero (init : DistState) : Prop :=
  (∀ r : Fin 2, (init.cell (entryW r)).readAs .nat = some 0 ∧ (init.cell (exitW r)).readAs .nat = some 0) ∧
  ∀ q i : Fin 2, (init.cell (symmBarrier q i)).readAs .nat = some 0

def ind (b : Prop) [Decidable b] : Nat := if b then 1 else 0

/-- The values of the words and barrier counters that the launch's waits read. -/
structure WInv (keep : Bool) (w : CellWrites) (s : Config PC) : Prop where
  noInit : ∀ o ∈ s.history, ∀ a t, o.event? ≠ some (a, .initiate t)
  entry : ∀ r : Fin 2, (s.mem.cell (entryW r)).readAs .nat = some (ind (8 ≤ posAt s (.cta r)))
  exit : ∀ r : Fin 2, (s.mem.cell (exitW r)).readAs .nat =
    some (ind (12 ≤ posAt s (.lane r 0)) + ind (12 ≤ posAt s (.lane r 1)))
  bar : ∀ q i : Fin 2, (s.mem.cell (symmBarrier q i)).readAs .nat =
    some (ind (4 ≤ posAt s (.lane i q) ∧ posAt s (.lane q i) < 6))
  order : ∀ q i : Fin 2, 6 ≤ posAt s (.lane q i) → 4 ≤ posAt s (.lane i q)
  phase : ∀ r : Fin 2, Counter.value (launch keep w).initialCount s.trace (.phase ⟨r, [0]⟩ 0) =
    ind (8 ≤ posAt s (.lane r 0)) + ind (8 ≤ posAt s (.lane r 1))
  rdv : ∀ r : Fin 2, Counter.value (launch keep w).initialCount s.trace (.rendezvous (2 * (r : Nat))) =
    ind (4 ≤ posAt s (.cta r))
  rdyAt : ∀ r j : Fin 2, s.pc (prodAgent r j) = some (.ready (.prod .ready)) → ReadyOne s r
  rdyAll : ∀ r : Fin 2, (∀ j, ¬ Pending keep s r j) →
    (∃ j, LastC keep r j (s.pc (prodAgent r j))) ∨ ReadyOne s r

theorem start_pc (keep : Bool) (w : CellWrites) (init : DistState) (x : Who) :
    ((launch keep w).initial init).pc x.agent = some (.ready (startOf x)) := by
  simp only [Launch.initial, launch, who?_agent, Option.map_some]

theorem posAt_init (keep : Bool) (w : CellWrites) (init : DistState) (x : Who) :
    posAt ((launch keep w).initial init) x = 0 := by
  rw [posAt, start_pc]; cases x <;> rfl

theorem winv_init (keep : Bool) (w : CellWrites) (init : DistState) (hz : WordsZero init) :
    WInv keep w ((launch keep w).initial init) where
  noInit o ho := by simp [Launch.initial] at ho
  entry r := by simp only [posAt_init, ind]; exact (hz.1 r).1
  exit r := by simp only [posAt_init, ind]; exact (hz.1 r).2
  bar q i := by simp only [posAt_init, ind]; exact hz.2 q i
  order q i h := by rw [posAt_init] at h; omega
  phase r := by simp only [posAt_init, ind]; rfl
  rdv r := by simp only [posAt_init, ind]; fin_cases r <;> rfl
  rdyAt r j h := by
    have := start_pc keep w init (.prod r j)
    rw [show (Who.prod r j).agent = prodAgent r j from rfl] at this
    rw [this] at h; cases h
  rdyAll r h := by
    exfalso; apply h 0
    change PendC keep r 0 (((launch keep w).initial init).pc (Who.prod r 0).agent)
    rw [start_pc]; trivial

/-! ### Cells that a group only loads, and counters that it does not bump -/

theorem fire_cell_ro {P : Type} {l : Launch P} {s : Machine} {x : Emission} {mem : DistState}
    {pend : List Outstanding} {v : Option MemCell} (fire : Fire l s x mem pend v) {p : Addr}
    (hx : ∀ k m, (k, p, m) ∈ x.event.accesses → k = .load) : mem.cell p = s.mem.cell p := by
  cases fire with
  | load => rfl
  | store a q m v =>
    exact l.cells.read_other _ _ _ _ (fun e => by subst e; cases hx .store m (by simp [Event.accesses]))
  | update a q m f =>
    exact l.cells.read_other _ _ _ _ (fun e => by subst e; cases hx .update m (by simp [Event.accesses]))
  | fence => rfl
  | wait => rfl
  | bump a b old _ =>
    unfold bumpMem
    split
    · rename_i q hq
      refine l.cells.read_other _ _ _ _ (fun e => ?_)
      subst e
      have := hx b.op.kind b.mode (by simp [Event.accesses, Bump.accesses, hq])
      cases hop : b.op <;> simp [hop, SignalOp.kind] at this
    · rfl
  | discardAdd a q n m old _ =>
    exact l.cells.read_other _ _ _ _
      (fun e => by subst e; cases hx SignalOp.add.kind m (by simp [Event.accesses, Bump.accesses]))
  | initiate => rfl

theorem fireGroup_cell_ro {P : Type} {l : Launch P} {a : Agent} {m final : Machine} {xs : List Emission}
    {vs : List (Option MemCell)} (g : FireGroup l a m xs final vs) {p : Addr}
    (hx : ∀ x ∈ xs, ∀ k md, (k, p, md) ∈ x.event.accesses → k = .load) : final.mem.cell p = m.mem.cell p := by
  induction g with
  | nil => rfl
  | cons _ _ _ fire _ ih =>
    rw [ih (fun x hx' => hx x (List.mem_cons_of_mem _ hx'))]
    exact fire_cell_ro fire (hx _ (by simp))

def vstep (c : Counter) (v : Nat) (x : Agent × Event) : Nat :=
  match x.2.bump? with
  | some b => if b.counter = c then b.op.apply v b.amount else v
  | none => v

theorem value_append (init : Counter → Nat) (tr xs : Trace) (c : Counter) :
    Counter.value init (tr ++ xs) c = xs.foldl (vstep c) (Counter.value init tr c) := by
  simp only [Counter.value, List.foldl_append]; rfl

theorem value_nobump (init : Counter → Nat) (tr xs : Trace) (c : Counter)
    (h : ∀ x ∈ xs, ∀ b, x.2.bump? = some b → b.counter ≠ c) :
    Counter.value init (tr ++ xs) c = Counter.value init tr c := by
  rw [value_append]
  generalize Counter.value init tr c = v
  induction xs generalizing v with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.foldl_cons]
    have : vstep c v x = v := by
      unfold vstep
      cases hb : x.2.bump? with
      | none => rfl
      | some b => simp [h x (by simp) b hb]
    rw [this]
    exact ih (fun y hy => h y (List.mem_cons_of_mem _ hy)) v

/-- A bump that adds 1 to `c`. -/
theorem value_one (init : Counter → Nat) (tr : Trace) (c : Counter) (a : Agent) (m : Mode) :
    Counter.value init (tr ++ [(a, .bump ⟨c, .add, 1, m⟩)]) c = Counter.value init tr c + 1 := by
  rw [value_append]; simp [vstep, Event.bump?, SignalOp.apply]

/-! ### Positions after one step -/

theorem posAt_upd (s : Config PC) (x y : Who) (c : Option (Cursor PC)) (h : y ≠ x)
    (f : Config PC) (hf : f.pc = Function.update s.pc x.agent c) : posAt f y = posAt s y := by
  simp only [posAt, hf]; rw [Function.update_of_ne (fun e => h (Who.agent_inj e))]

theorem posAt_self (s : Config PC) (x : Who) (c : Option (Cursor PC))
    (f : Config PC) (hf : f.pc = Function.update s.pc x.agent c) : posAt f x = pos x c := by
  simp only [posAt, hf, Function.update_self]

/-! ### Segments write no synchronization word -/

theorem footW_region {x : Who} {p : PC} {q : Addr} (h : footW x p q = Bool.true) :
    q.region = "symm" ∨ q.region = "input" ∨ q.region = "counter" := by
  unfold footW at h
  split at h
  · simp only [ctaW, Bool.and_eq_true, decide_eq_true_eq] at h; exact .inl h.1
  · simp only [prodW, Bool.and_eq_true, decide_eq_true_eq] at h; exact .inr (.inl h.1.2)
  · simp only [resetW, decide_eq_true_eq] at h; subst h; exact .inr (.inr rfl)
  · cases h

/-- Every cell other than the `symm`, `input` and counter cells keeps its value across a
segment run under its invariant. -/
theorem seg_frame (keep : Bool) (x : Who) (p : PC) {σ σ' : DistState} (hI : Inv keep x p (σ.view x.agent))
    (hrun : ((stagesOf keep x).program.segment p).run σ = some σ') {q : Addr}
    (hq : q.region ≠ "symm" ∧ q.region ≠ "input" ∧ q.region ≠ "counter") : σ'.cell q = σ.cell q := by
  refine ((stagesOf_good keep x).footprints p).frame _ _ hrun q (fun hm => ?_)
  rcases footW_region ((seg_foot keep x p σ hI).2 q hm) with h | h | h
  exacts [hq.1 h, hq.2.1 h, hq.2.2 h]

theorem seg_frame_entry (keep : Bool) (x : Who) (p : PC) {σ σ' : DistState} (hI : Inv keep x p (σ.view x.agent))
    (hrun : ((stagesOf keep x).program.segment p).run σ = some σ') (r : Nat) :
    σ'.cell (entryW r) = σ.cell (entryW r) ∧ σ'.cell (exitW r) = σ.cell (exitW r) ∧
      σ'.cell (readyAddr r) = σ.cell (readyAddr r) ∧ ∀ i, σ'.cell (symmBarrier r i) = σ.cell (symmBarrier r i) :=
  ⟨seg_frame keep x p hI hrun (by simp [entryW, perCta]), seg_frame keep x p hI hrun (by simp [exitW, perCta]),
    seg_frame keep x p hI hrun (by simp [readyAddr]), fun _ => seg_frame keep x p hI hrun (by simp [symmBarrier])⟩

/-- The invariant after a segment of agent `x` at stage `p`, run under its invariant. -/
theorem winv_seg {keep : Bool} {w : CellWrites} {s u : Config PC} {x : Who} {p : PC}
    (hw : WInv keep w s) (hI : Inv keep x p (s.mem.view x.agent)) (atPC : s.pc x.agent = some (.ready p))
    (success : ((stagesOf keep x).program.segment p).run s.mem = some u.mem)
    (hh : ∃ R W, u.history = s.history ++ [.segment x.agent R W])
    (hpc : u.pc = Function.update s.pc x.agent (fixedNext ((stagesOf keep x).cont p) (grpOf keep x p)).cursor) :
    WInv keep w u := by
  obtain ⟨R, W, hh⟩ := hh
  have htr : u.trace = s.trace := by simp [Machine.trace, hh, Occurrence.event?]
  have fr := fun r => seg_frame_entry keep x p hI success r
  obtain ⟨-, hseg, hC, hL⟩ := seg_pos keep x p hI
  have hx0 : posAt s x = 2 * ord p := by simp [posAt, atPC, pos]
  have hx1 : posAt u x = segPos keep x p := posAt_self s x _ u hpc
  have hoth : ∀ y, y ≠ x → posAt u y = posAt s y := fun y hy => posAt_upd s x y _ hy u hpc
  have tC : ∀ (r : Fin 2) T, T ≤ 10 → T % 2 = 0 → (T ≤ posAt u (.cta r) ↔ T ≤ posAt s (.cta r)) := by
    intro r T h1 h2
    by_cases e : Who.cta r = x
    · rw [← e] at hx0 hx1 hC; rw [hx0, hx1]; exact hC r rfl T h1 h2
    · rw [hoth _ e]
  have tL : ∀ (r t : Fin 2) T, T ≤ 12 → T % 2 = 0 → (T ≤ posAt u (.lane r t) ↔ T ≤ posAt s (.lane r t)) := by
    intro r t T h1 h2
    by_cases e : Who.lane r t = x
    · rw [← e] at hx0 hx1 hL; rw [hx0, hx1]; exact hL r t rfl T h1 h2
    · rw [hoth _ e]
  have lt6 : ∀ (r t : Fin 2), (posAt u (.lane r t) < 6 ↔ posAt s (.lane r t) < 6) := by
    intro r t; have := tL r t 6 (by omega) rfl; omega
  -- the producers
  have hprod : ∀ r j : Fin 2, Who.prod r j ≠ x → u.pc (prodAgent r j) = s.pc (prodAgent r j) := by
    intro r j h; rw [hpc]; exact Function.update_of_ne (fun e => h (Who.agent_inj e)) _ _
  have hrdy : ∀ r : Fin 2, ReadyOne u r ↔ ReadyOne s r := by
    intro r; simp only [ReadyOne, (fr r).2.2.1]
  refine ⟨?_, fun r => ?_, fun r => ?_, fun q i => ?_, fun q i h => ?_, fun r => ?_, fun r => ?_, ?_, ?_⟩
  · intro o ho a t
    rw [hh] at ho
    rcases List.mem_append.mp ho with ho | ho
    · exact hw.noInit o ho a t
    · rw [List.mem_singleton.mp ho]; simp [Occurrence.event?]
  · rw [(fr r).1, hw.entry r]; simp only [ind, tC r 8 (by omega) rfl]
  · rw [(fr r).2.1, hw.exit r]; simp only [ind, tL r 0 12 (by omega) rfl, tL r 1 12 (by omega) rfl]
  · rw [(fr q).2.2.2 i, hw.bar q i]; simp only [ind, tL i q 4 (by omega) rfl, lt6 q i]
  · rw [tL i q 4 (by omega) rfl]; exact hw.order q i ((tL q i 6 (by omega) rfl).1 h)
  · rw [htr, hw.phase r]; simp only [ind, tL r 0 8 (by omega) rfl, tL r 1 8 (by omega) rfl]
  · rw [htr, hw.rdv r]; simp only [ind, tC r 4 (by omega) rfl]
  · intro r j h
    rw [hrdy]
    by_cases e : Who.prod r j = x
    · subst e
      rw [hpc, show prodAgent r j = (Who.prod r j).agent from rfl, Function.update_self] at h
      cases hg : grpOf keep (.prod r j) p <;> simp [hg, fixedNext, Next.cursor] at h
    · rw [hprod r j e] at h; exact hw.rdyAt r j h
  · intro r hP
    by_cases ex : ∃ j, x = .prod r j
    · obtain ⟨j0, rfl⟩ := ex
      cases p with
      | prod s0 =>
        have hs0 : s0 ≠ .stuck := by rintro rfl; exact hI
        obtain ⟨hpe, hla⟩ := seg_prod_pc keep r j0 s0 hs0
        have hu0 : u.pc (prodAgent r j0) = (fixedNext ((prodPC keep r j0).cont (.prod s0))
            (grpOf keep (.prod r j0) (.prod s0))).cursor := by
          rw [hpc]; exact Function.update_self ..
        have hPs : ∀ j, ¬ Pending keep s r j := by
          intro j hj
          by_cases e : j = j0
          · subst e
            apply hP j
            change PendC keep r j (u.pc (prodAgent r j))
            rw [hu0]; refine hpe.2 ?_
            change PendC keep r j (s.pc (Who.prod r j).agent) at hj
            rw [atPC] at hj; exact hj
          · exact hP j (by
              change PendC keep r j (u.pc (prodAgent r j))
              rw [hprod r j (fun h => e (by cases h; rfl))]; exact hj)
        rcases hw.rdyAll r hPs with ⟨j, hj⟩ | h1
        · by_cases e : j = j0
          · subst e
            change LastC keep r j (s.pc (Who.prod r j).agent) at hj
            rw [atPC] at hj
            cases s0 with
            | rmw last =>
              cases last
              · exact hj.elim
              · left; refine ⟨j, ?_⟩
                rw [hu0]
                have G2 := (prod_groups keep r j).2.1
                rcases hg : grpOf keep (.prod r j) (.prod (.rmw Bool.true)) with _ | ⟨h', t'⟩
                · rw [show prodGroup keep r j (.rmw Bool.true) = none from hg] at G2; cases G2
                · simp only [fixedNext, Next.cursor, LastC]
                  exact hg
            | ready => exact .inr ((hrdy r).2 (hw.rdyAt r j atPC))
            | start => exact hj.elim
            | stuck => exact hj.elim
          · left; refine ⟨j, ?_⟩
            rw [hprod r j (fun h => e (by cases h; rfl))]; exact hj
        · exact .inr ((hrdy r).2 h1)
      | _ => exact hI.elim
    · have hsame : ∀ j : Fin 2, u.pc (prodAgent r j) = s.pc (prodAgent r j) :=
        fun j => hprod r j (fun h => ex ⟨j, h.symm⟩)
      have hPs : ∀ j, ¬ Pending keep s r j := fun j hj => hP j (by
        change PendC keep r j (u.pc (prodAgent r j)); rw [hsame j]; exact hj)
      rcases hw.rdyAll r hPs with ⟨j, hj⟩ | h1
      · exact .inl ⟨j, by rw [hsame j]; exact hj⟩
      · exact .inr ((hrdy r).2 h1)


/-! ### Groups: the words they write and the counters they bump -/

/-- Every access of `e` to `q` is a load. -/
def ldE (q : Addr) (e : Event) : Bool :=
  e.accesses.all (fun a => !(decide (a.2.1 = q)) || decide (a.1 = .load))
def ldOnly (q : Addr) (e : Emission) : Bool := ldE q e.event

/-- `e` does not bump `c`. -/
def nbE (c : Counter) (e : Event) : Bool :=
  match e.bump? with
  | some b => !(decide (b.counter = c))
  | none => Bool.true
def nb (c : Counter) (e : Emission) : Bool := nbE c e.event

theorem ldOnly_spec {q : Addr} {e : Emission} (h : ldOnly q e = Bool.true) :
    ∀ k md, (k, q, md) ∈ e.event.accesses → k = .load := by
  intro k md hm
  have := List.all_eq_true.mp h _ hm
  simpa [ldE] using this

theorem nb_spec {c : Counter} {e : Emission} (h : nb c e = Bool.true) :
    ∀ b, e.event.bump? = some b → b.counter ≠ c := by
  intro b hb
  simp only [nb, nbE, hb] at h
  simpa using h

/-- The synchronization words. -/
def words : List Addr :=
  [entryW 0, entryW 1, exitW 0, exitW 1, symmBarrier 0 0, symmBarrier 0 1, symmBarrier 1 0, symmBarrier 1 1,
    readyAddr 0, readyAddr 1]

/-- The barrier counters. -/
def ctrs : List Counter := [.phase ⟨0, [0]⟩ 0, .phase ⟨1, [0]⟩ 0, .rendezvous 0, .rendezvous 2]

/-- The writer of each word: the CTA's entry, a lane's two CAS groups and its exit, and
the last producer's ready store. -/
def cWr (r : Nat) (s : CPC) (q : Addr) : Bool := decide (s = .afterGridWait ∧ q = entryW r)
def lWr (r t i : Nat) (q : Addr) : Bool :=
  decide ((i = 1 ∧ q = symmBarrier t r) ∨ (i = 2 ∧ q = symmBarrier r t) ∨ (i = 5 ∧ q = exitW r))
def cBp (r : Nat) (s : CPC) (c : Counter) : Bool := decide (s = .afterReady ∧ c = .rendezvous (2 * r))
def lBp (r i : Nat) (c : Counter) : Bool := decide (i = 3 ∧ c = .phase ⟨r, [0]⟩ 0)

theorem cta_wr (s : CPC) : ∀ r : Fin 2, ∀ q ∈ words,
    (cWr r s q || grpAll (ldOnly q) (cpcGroup r s)) = Bool.true := by
  cases s <;> decide

theorem lane_wr : ∀ r t : Fin 2, ∀ i : Fin 7, ∀ q ∈ words,
    (lWr r t i q || grpAll (ldOnly q) (laneGroup r t i)) = Bool.true := by
  decide

theorem cta_bp (s : CPC) : ∀ r : Fin 2, ∀ c ∈ ctrs,
    (cBp r s c || grpAll (nb c) (cpcGroup r s)) = Bool.true := by
  cases s <;> decide

theorem lane_bp : ∀ r t : Fin 2, ∀ i : Fin 7, ∀ c ∈ ctrs,
    (lBp r i c || grpAll (nb c) (laneGroup r t i)) = Bool.true := by
  decide

/-- The last producer's ready store, with the value it stores (kernel-checked). -/
def rdyView : Option (Emission × List Emission) → Option (Agent × Event × List Emission × Option Nat)
  | some (⟨a, e, .store v⟩, t) => some (a, e, t, v.readAs .nat)
  | some (⟨a, e, _⟩, t) => some (a, e, t, none)
  | none => none

@[irreducible] def RdyView (keep : Bool) (r j : Nat) : Prop :=
  rdyView (prodGroup keep r j (.rmw Bool.true)) = some (prodAgent r j, readyEvent keep r, [], some 1)

theorem rdyView_false_0_0 : RdyView Bool.false 0 0 := by unfold RdyView; kernel_rfl
theorem rdyView_false_0_1 : RdyView Bool.false 0 1 := by unfold RdyView; kernel_rfl
theorem rdyView_false_1_0 : RdyView Bool.false 1 0 := by unfold RdyView; kernel_rfl
theorem rdyView_false_1_1 : RdyView Bool.false 1 1 := by unfold RdyView; kernel_rfl
theorem rdyView_true_0_0 : RdyView Bool.true 0 0 := by unfold RdyView; kernel_rfl
theorem rdyView_true_0_1 : RdyView Bool.true 0 1 := by unfold RdyView; kernel_rfl
theorem rdyView_true_1_0 : RdyView Bool.true 1 0 := by unfold RdyView; kernel_rfl
theorem rdyView_true_1_1 : RdyView Bool.true 1 1 := by unfold RdyView; kernel_rfl

/-- The ready store (pin 245) stores a cell that reads as the natural 1. -/
theorem rdy_group (keep : Bool) (r j : Fin 2) : ∃ v : MemCell,
    grpOf keep (.prod r j) (.prod (.rmw Bool.true)) = some (⟨prodAgent r j, readyEvent keep r, .store v⟩, []) ∧
      v.readAs .nat = some 1 := by
  have h : RdyView keep r j := by
    cases keep <;> fin_cases r <;> fin_cases j
    exacts [rdyView_false_0_0, rdyView_false_0_1, rdyView_false_1_0, rdyView_false_1_1,
      rdyView_true_0_0, rdyView_true_0_1, rdyView_true_1_0, rdyView_true_1_1]
  unfold RdyView at h
  show ∃ v, prodGroup keep r j (.rmw Bool.true) = _ ∧ _
  rcases hg : prodGroup keep r j (.rmw Bool.true) with _ | ⟨⟨a, e, d⟩, t⟩
  · rw [hg] at h; cases h
  · rw [hg] at h
    cases d with
    | store v =>
      simp only [rdyView, Option.some.injEq, Prod.mk.injEq] at h
      obtain ⟨rfl, rfl, rfl, h1⟩ := h
      exact ⟨v, rfl, h1⟩
    | _ => simp [rdyView] at h

def isRdy : PPC → Bool
  | .rmw Bool.true => Bool.true
  | _ => Bool.false

/-- The producers' groups write no word other than the last producer's ready word, and
bump no barrier counter. -/
theorem prod_wr (keep : Bool) (r j : Fin 2) (s : PPC) :
    (∀ q ∈ words, ((isRdy s && decide (q = readyAddr r)) || grpAll (ldOnly q) (grpOf keep (.prod r j) (.prod s))) = Bool.true) ∧
      ∀ c ∈ ctrs, grpAll (nb c) (grpOf keep (.prod r j) (.prod s)) = Bool.true := by
  have G := prod_groups keep r j
  cases s with
  | start =>
    obtain ⟨f, hf, -⟩ := rmw_group keep r j
    rw [hf]
    have A : ∀ r : Fin 2, ∀ q ∈ words, ldE q (rmwEvent r) = Bool.true := by decide
    have B : ∀ r : Fin 2, ∀ c ∈ ctrs, nbE c (rmwEvent r) = Bool.true := by decide
    exact ⟨fun q hq => by simp [grpAll, ldOnly, A r q hq], fun c hc => by simp [grpAll, nb, B r c hc]⟩
  | rmw last =>
    cases last
    · simp only [grpOf, G.2.2.1, grpAll]; simp
    · obtain ⟨v, hv, -⟩ := rdy_group keep r j
      rw [hv]
      have A : ∀ k : Bool, ∀ r : Fin 2, ∀ q ∈ words,
          (decide (q = readyAddr r) || ldE q (readyEvent k r)) = Bool.true := by decide
      simp only [isRdy, Bool.true_and]
      have B : ∀ k : Bool, ∀ r : Fin 2, ∀ c ∈ ctrs, nbE c (readyEvent k r) = Bool.true := by decide
      refine ⟨fun q hq => ?_, fun c hc => by simp [grpAll, nb, B keep r c hc]⟩
      have := A keep r q hq
      simp only [grpAll, List.all_cons, List.all_nil, ldOnly, Bool.and_true]
      simpa using this
  | ready => simp only [grpOf, G.2.2.2.1, grpAll]; simp
  | stuck => simp only [grpOf, G.2.2.2.2, grpAll]; simp

/-! ### One fired group -/

theorem fg_one {P : Type} {l : Launch P} {a : Agent} {m final : Machine} {e : Emission}
    {vs : List (Option MemCell)} (g : FireGroup l a m [e] final vs) :
    ∃ v, Fire l m e final.mem final.pending v ∧ vs = [v] := by
  cases g with
  | cons _ _ _ fire rest => cases rest; exact ⟨_, fire, rfl⟩

theorem fg_two {P : Type} {l : Launch P} {a : Agent} {m final : Machine} {e₁ e₂ : Emission}
    {vs : List (Option MemCell)} (g : FireGroup l a m [e₁, e₂] final vs) :
    ∃ mem pend v₁ v₂, Fire l m e₁ mem pend v₁ ∧
      Fire l ⟨mem, m.history ++ [.issued a e₁], pend⟩ e₂ final.mem final.pending v₂ := by
  cases g with
  | cons _ _ _ f₁ rest =>
    cases rest with
    | cons _ _ _ f₂ rest₂ => cases rest₂; exact ⟨_, _, _, _, f₁, f₂⟩

theorem fire_add {P : Type} {l : Launch P} {m : Machine} {a : Agent} {p : Addr} {md : Mode}
    {mem : DistState} {pend : List Outstanding} {v : Option MemCell}
    (f : Fire l m ⟨a, .bump ⟨.word p, .add, 1, md⟩, .noValue⟩ mem pend v) :
    ∃ old, (m.mem.cell p).readAs .nat = some old ∧ mem = l.cells.put m.mem p (.of .nat (old + 1)) := by
  cases f with
  | bump _ _ old read => exact ⟨old, read rfl, rfl⟩

theorem fire_set {P : Type} {l : Launch P} {m : Machine} {a : Agent} {p : Addr} {n : Nat} {md : Mode}
    {mem : DistState} {pend : List Outstanding} {v : Option MemCell}
    (f : Fire l m ⟨a, .bump ⟨.word p, .set, n, md⟩, .noValue⟩ mem pend v) :
    mem = l.cells.put m.mem p (.of .nat n) := by
  cases f with
  | bump _ _ old _ => rfl

theorem fire_wait {P : Type} {l : Launch P} {m : Machine} {a : Agent} {c : Counter} {cmp : Cmp} {n : Nat}
    {md : Mode} {mem : DistState} {pend : List Outstanding} {v : Option MemCell}
    (f : Fire l m ⟨a, .wait c cmp n md, .noValue⟩ mem pend v) :
    mem = m.mem ∧ ∃ old, m.count? l.initialCount c = some old ∧ cmp.holds old n := by
  cases f with
  | wait _ _ _ _ _ old read en => exact ⟨rfl, old, read, en⟩

theorem fire_store {P : Type} {l : Launch P} {m : Machine} {a : Agent} {p : Addr} {md : Mode} {d : MemCell}
    {mem : DistState} {pend : List Outstanding} {v : Option MemCell}
    (f : Fire l m ⟨a, .access .store p md, .store d⟩ mem pend v) : mem = l.cells.put m.mem p d := by
  cases f; rfl

theorem fire_update {P : Type} {l : Launch P} {m : Machine} {a : Agent} {p : Addr} {md : Mode}
    {g : MemCell → MemCell} {mem : DistState} {pend : List Outstanding} {v : Option MemCell}
    (f : Fire l m ⟨a, .access .update p md, .update g⟩ mem pend v) : v = some (m.mem.cell p) := by
  cases f; rfl

/-! ### The invariant after a fired group -/

theorem readAs_nat (n : Nat) : (MemCell.of .nat n).readAs .nat = some n := MemCell.readAs_of_same _ _

theorem ind_true {b : Prop} [Decidable b] (h : b) : ind b = 1 := if_pos h
theorem ind_false {b : Prop} [Decidable b] (h : ¬ b) : ind b = 0 := if_neg h

theorem cta_stage {keep : Bool} {r : Fin 2} {p : PC} (hs : (grpOf keep (.cta r) p).isSome) :
    ∃ s, p = .cta s := by
  cases p with
  | cta s => exact ⟨s, rfl⟩
  | _ => simp [grpOf, PC.cta?] at hs

theorem lane_stage {keep : Bool} {r t : Fin 2} {p : PC} (hs : (grpOf keep (.lane r t) p).isSome) :
    ∃ i, p = .lane i ∧ i < 6 := by
  cases p with
  | lane i => exact ⟨i, rfl, lane_lt hs⟩
  | _ => simp [grpOf, PC.lane?] at hs

theorem prod_stage' {keep : Bool} {r j : Fin 2} {p : PC} (hs : (grpOf keep (.prod r j) p).isSome) :
    ∃ s, p = .prod s := by
  cases p with
  | prod s => exact ⟨s, rfl⟩
  | _ => simp [grpOf] at hs

/-- The group of stage `p` of `x` writes the word `q`. -/
def WrQ (x : Who) (p : PC) (q : Addr) : Prop :=
  (∃ r : Fin 2, x = .cta r ∧ p = .cta .afterGridWait ∧ q = entryW r) ∨
  (∃ r t : Fin 2, x = .lane r t ∧ ((p = .lane 1 ∧ q = symmBarrier t r) ∨ (p = .lane 2 ∧ q = symmBarrier r t) ∨
    (p = .lane 5 ∧ q = exitW r))) ∨
  (∃ r j : Fin 2, x = .prod r j ∧ p = .prod (.rmw Bool.true) ∧ q = readyAddr r)

/-- The group of stage `p` of `x` bumps the barrier counter `c`. -/
def BpC (x : Who) (p : PC) (c : Counter) : Prop :=
  (∃ r : Fin 2, x = .cta r ∧ p = .cta .afterReady ∧ c = .rendezvous (2 * (r : Nat))) ∨
  (∃ r t : Fin 2, x = .lane r t ∧ p = .lane 3 ∧ c = .phase ⟨r, [0]⟩ 0)

/-- Every word that a group does not write it only loads, and every barrier counter that
it does not bump it leaves. -/
theorem grp_keep (keep : Bool) (x : Who) (p : PC) {h : Emission} {t : List Emission}
    (hg : grpOf keep x p = some (h, t)) :
    (∀ q ∈ words, ¬ WrQ x p q → ∀ e ∈ h :: t, ldOnly q e = Bool.true) ∧
    (∀ c ∈ ctrs, ¬ BpC x p c → ∀ e ∈ h :: t, nb c e = Bool.true) := by
  have hs : (grpOf keep x p).isSome := by rw [hg]; rfl
  cases x with
  | cta r =>
    obtain ⟨s, rfl⟩ := cta_stage hs
    refine ⟨fun q hq hn => grpAll_mem hg ?_, fun c hc hn => grpAll_mem hg ?_⟩
    · have := cta_wr s r q hq
      have hw : cWr r s q = Bool.false := by
        simp only [cWr, decide_eq_false_iff_not]
        rintro ⟨rfl, rfl⟩; exact hn (.inl ⟨r, rfl, rfl, rfl⟩)
      rw [hw, Bool.false_or] at this; exact this
    · have := cta_bp s r c hc
      have hw : cBp r s c = Bool.false := by
        simp only [cBp, decide_eq_false_iff_not]
        rintro ⟨rfl, rfl⟩; exact hn (.inl ⟨r, rfl, rfl, rfl⟩)
      rw [hw, Bool.false_or] at this; exact this
  | lane r t' =>
    obtain ⟨i, rfl, hi⟩ := lane_stage hs
    refine ⟨fun q hq hn => grpAll_mem hg ?_, fun c hc hn => grpAll_mem hg ?_⟩
    · have := lane_wr r t' ⟨i, by omega⟩ q hq
      have hw : lWr r t' i q = Bool.false := by
        simp only [lWr, decide_eq_false_iff_not]
        rintro (⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩)
        · exact hn (.inr (.inl ⟨r, t', rfl, .inl ⟨rfl, rfl⟩⟩))
        · exact hn (.inr (.inl ⟨r, t', rfl, .inr (.inl ⟨rfl, rfl⟩)⟩))
        · exact hn (.inr (.inl ⟨r, t', rfl, .inr (.inr ⟨rfl, rfl⟩)⟩))
      rw [hw, Bool.false_or] at this; exact this
    · have := lane_bp r t' ⟨i, by omega⟩ c hc
      have hw : lBp r i c = Bool.false := by
        simp only [lBp, decide_eq_false_iff_not]
        rintro ⟨rfl, rfl⟩; exact hn (.inr ⟨r, t', rfl, rfl, rfl⟩)
      rw [hw, Bool.false_or] at this; exact this
  | prod r j =>
    obtain ⟨s, rfl⟩ := prod_stage' hs
    refine ⟨fun q hq hn => grpAll_mem hg ?_, fun c hc _ => grpAll_mem hg ((prod_wr keep r j s).2 c hc)⟩
    have := (prod_wr keep r j s).1 q hq
    have hw : (isRdy s && decide (q = readyAddr r)) = Bool.false := by
      cases s with
      | rmw last =>
        cases last
        · rfl
        · simp only [isRdy, Bool.true_and, decide_eq_false_iff_not]
          rintro rfl; exact hn (.inr (.inr ⟨r, j, rfl, rfl, rfl⟩))
      | _ => rfl
    rw [hw, Bool.false_or] at this; exact this

theorem entryW_inj {r r' : Fin 2} (h : entryW r = entryW r') : r = r' := by
  simp [entryW, perCta] at h; exact Fin.ext h
theorem exitW_inj {r r' : Fin 2} (h : exitW r = exitW r') : r = r' := by
  simp [exitW, perCta] at h; exact Fin.ext h
theorem bar_inj {q i q' i' : Fin 2} (h : symmBarrier q i = symmBarrier q' i') : q = q' ∧ i = i' := by
  simp [symmBarrier] at h; exact ⟨Fin.ext h.1, Fin.ext h.2⟩

theorem wrq_entry {x : Who} {p : PC} {r : Fin 2} (h : WrQ x p (entryW r)) :
    x = .cta r ∧ p = .cta .afterGridWait := by
  rcases h with ⟨r', rfl, rfl, e⟩ | ⟨r', t', rfl, ⟨-, e⟩ | ⟨-, e⟩ | ⟨-, e⟩⟩ | ⟨r', j, rfl, -, e⟩
  · cases entryW_inj e; exact ⟨rfl, rfl⟩
  all_goals simp [entryW, perCta, symmBarrier, exitW, readyAddr] at e

theorem wrq_exit {x : Who} {p : PC} {r : Fin 2} (h : WrQ x p (exitW r)) :
    ∃ t, x = .lane r t ∧ p = .lane 5 := by
  rcases h with ⟨r', rfl, rfl, e⟩ | ⟨r', t', rfl, ⟨-, e⟩ | ⟨-, e⟩ | ⟨rfl, e⟩⟩ | ⟨r', j, rfl, -, e⟩
  · simp [entryW, perCta, exitW] at e
  · simp [symmBarrier, exitW, perCta] at e
  · simp [symmBarrier, exitW, perCta] at e
  · cases exitW_inj e; exact ⟨t', rfl, rfl⟩
  · simp [exitW, perCta, readyAddr] at e

theorem wrq_bar {x : Who} {p : PC} {q i : Fin 2} (h : WrQ x p (symmBarrier q i)) :
    (x = .lane i q ∧ p = .lane 1) ∨ (x = .lane q i ∧ p = .lane 2) := by
  rcases h with ⟨r', rfl, rfl, e⟩ | ⟨r', t', rfl, ⟨rfl, e⟩ | ⟨rfl, e⟩ | ⟨-, e⟩⟩ | ⟨r', j, rfl, -, e⟩
  · simp [entryW, perCta, symmBarrier] at e
  · obtain ⟨rfl, rfl⟩ := bar_inj e; exact .inl ⟨rfl, rfl⟩
  · obtain ⟨rfl, rfl⟩ := bar_inj e; exact .inr ⟨rfl, rfl⟩
  · simp [symmBarrier, exitW, perCta] at e
  · simp [symmBarrier, readyAddr] at e

theorem wrq_ready {x : Who} {p : PC} {r : Fin 2} (h : WrQ x p (readyAddr r)) :
    ∃ j, x = .prod r j ∧ p = .prod (.rmw Bool.true) := by
  rcases h with ⟨r', rfl, rfl, e⟩ | ⟨r', t', rfl, ⟨-, e⟩ | ⟨-, e⟩ | ⟨-, e⟩⟩ | ⟨r', j, rfl, rfl, e⟩
  · simp [entryW, perCta, readyAddr] at e
  · simp [symmBarrier, readyAddr] at e
  · simp [symmBarrier, readyAddr] at e
  · simp [exitW, perCta, readyAddr] at e
  · simp [readyAddr] at e; cases Fin.ext e; exact ⟨j, rfl, rfl⟩

theorem bpc_phase {x : Who} {p : PC} {r : Fin 2} (h : BpC x p (.phase ⟨r, [0]⟩ 0)) :
    ∃ t, x = .lane r t ∧ p = .lane 3 := by
  rcases h with ⟨r', -, -, e⟩ | ⟨r', t', rfl, rfl, e⟩
  · cases e
  · simp at e; cases Fin.ext e; exact ⟨t', rfl, rfl⟩

theorem bpc_rdv {x : Who} {p : PC} {r : Fin 2} (h : BpC x p (.rendezvous (2 * (r : Nat)))) :
    x = .cta r ∧ p = .cta .afterReady := by
  rcases h with ⟨r', rfl, rfl, e⟩ | ⟨r', t', -, -, e⟩
  · simp at e; cases Fin.ext (by omega : (r : Nat) = r'); exact ⟨rfl, rfl⟩
  · cases e

theorem entry_mem (r : Fin 2) : entryW r ∈ words := by fin_cases r <;> simp [words]
theorem exit_mem (r : Fin 2) : exitW r ∈ words := by fin_cases r <;> simp [words]
theorem bar_mem (q i : Fin 2) : symmBarrier q i ∈ words := by fin_cases q <;> fin_cases i <;> simp [words]
theorem ready_mem (r : Fin 2) : readyAddr r ∈ words := by fin_cases r <;> simp [words]
theorem phase_mem (r : Fin 2) : Counter.phase ⟨r, [0]⟩ 0 ∈ ctrs := by fin_cases r <;> simp [ctrs]
theorem rdv_mem (r : Fin 2) : Counter.rendezvous (2 * (r : Nat)) ∈ ctrs := by fin_cases r <;> simp [ctrs]


theorem filterMap_issued (a : Agent) (es : List Emission) (ha : ∀ e ∈ es, e.actor = a) :
    es.filterMap (fun e => Occurrence.event? (.issued a e)) = es.map (fun e => (a, e.event)) := by
  induction es with
  | nil => rfl
  | cons e es ih =>
    show (e.actor, e.event) :: es.filterMap _ = (a, e.event) :: es.map _
    rw [ih (fun e' he' => ha e' (List.mem_cons_of_mem _ he')), ha e (by simp)]

theorem trace_issued (s : Config PC) (final : Machine) (a : Agent) (es : List Emission)
    (hh : final.history = s.history ++ es.map (Occurrence.issued a)) (ha : ∀ e ∈ es, e.actor = a) :
    final.trace = s.trace ++ es.map (fun e => (a, e.event)) := by
  simp only [Machine.trace, hh, List.filterMap_append, List.filterMap_map]
  rw [← filterMap_issued a es ha]; rfl

theorem lane_group (keep : Bool) (r t : Fin 2) (i : Nat) :
    grpOf keep (.lane r t) (.lane i) = laneGroup r t i := rfl

/-- The invariant after agent `x` fires the group of its stage `p`. -/
theorem winv_fire {keep : Bool} {w : CellWrites} {s : Config PC} {x : Who} {p : PC}
    {h : Emission} {t : List Emission} {final : Machine} {vs : List (Option MemCell)}
    (hw : WInv keep w s) (hc : CInv keep s)
    (atPC : s.pc x.agent = some (.waiting h t ((stagesOf keep x).cont p)))
    (hg : grpOf keep x p = some (h, t))
    (events : FireGroup (launch keep w) x.agent s.toMachine (h :: t) final vs) :
    WInv keep w { final with pc := Function.update s.pc x.agent (some (.ready ((stagesOf keep x).cont p vs))) } := by
  generalize hu : ({ final with pc := Function.update s.pc x.agent (some (.ready ((stagesOf keep x).cont p vs))) } : Config PC) = u
  have hum : u.mem = final.mem := by rw [← hu]
  have hupc : u.pc = Function.update s.pc x.agent (some (.ready ((stagesOf keep x).cont p vs))) := by rw [← hu]
  have hs : (grpOf keep x p).isSome := by rw [hg]; rfl
  have G := groupOf_ok keep x p hg vs
  obtain ⟨hhist, -⟩ := fireGroup_eq events G.noInit
  have htr : u.trace = s.trace ++ (h :: t).map (fun e => (x.agent, e.event)) := by
    rw [← hu]; exact trace_issued s final x.agent _ hhist G.actor
  have hhu : u.history = s.history ++ (h :: t).map (Occurrence.issued x.agent) := by rw [← hu]; exact hhist
  have oc := ord_cont keep x p hs vs
  have oc' := (ord_cont keep x p hs vstar).1
  have hx0 : posAt s x = 2 * ord p + 1 := by simp only [posAt, atPC, pos, oc']; omega
  have hx1 : posAt u x = 2 * ord p + 2 := by
    rw [posAt_self s x _ u hupc]; simp only [pos, oc.1]; omega
  have hoth : ∀ y, y ≠ x → posAt u y = posAt s y := fun y hy => posAt_upd s x y _ hy u hupc
  have mono : ∀ y, posAt s y ≤ posAt u y := by
    intro y; by_cases e : y = x
    · subst e; rw [hx0, hx1]; omega
    · rw [hoth y e]
  have noX : ∀ y T, T % 2 = 0 → (y = x → T ≠ 2 * ord p + 2) → (T ≤ posAt u y ↔ T ≤ posAt s y) := by
    intro y T hT hn
    by_cases e : y = x
    · have := hn e; subst e; rw [hx0, hx1]; omega
    · rw [hoth y e]
  have keepW : ∀ q ∈ words, ¬ WrQ x p q → u.mem.cell q = s.mem.cell q := fun q hq hn => by
    rw [hum]; exact fireGroup_cell_ro events (fun e he => ldOnly_spec ((grp_keep keep x p hg).1 q hq hn e he))
  have keepC : ∀ c ∈ ctrs, ¬ BpC x p c → Counter.value (launch keep w).initialCount u.trace c =
      Counter.value (launch keep w).initialCount s.trace c := by
    intro c hc' hn
    rw [htr]; apply value_nobump
    intro y hy b hb
    obtain ⟨e, he, rfl⟩ := List.mem_map.mp hy
    exact nb_spec ((grp_keep keep x p hg).2 c hc' hn e he) b hb
  -- the stage of `x` from its position
  have cstage : ∀ r : Fin 2, x = .cta r → ∃ s0, p = .cta s0 := fun r e => by subst e; exact cta_stage hs
  have lstage : ∀ r t' : Fin 2, x = .lane r t' → ∃ i, p = .lane i ∧ i < 6 := fun r t' e => by
    subst e; exact lane_stage hs
  -- the ready word only grows
  have rdyKeep : ∀ r : Fin 2, ReadyOne s r → ReadyOne u r := by
    intro r h1
    by_cases hW : WrQ x p (readyAddr r)
    · obtain ⟨j, rfl, rfl⟩ := wrq_ready hW
      obtain ⟨v, hv, hv1⟩ := rdy_group keep r j
      rw [hv] at hg; obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj hg)
      obtain ⟨_, f, -⟩ := fg_one events
      unfold ReadyOne; rw [hum, fire_store f, (launch keep w).cells.read_same]; exact hv1
    · unfold ReadyOne at h1 ⊢; rw [keepW _ (ready_mem r) hW]; exact h1
  have rdyNew : ∀ r j : Fin 2, x = .prod r j → p = .prod (.rmw Bool.true) → ReadyOne u r := by
    intro r j e1 e2
    subst e1 e2
    obtain ⟨v, hv, hv1⟩ := rdy_group keep r j
    rw [hv] at hg; obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj hg)
    obtain ⟨_, f, -⟩ := fg_one events
    unfold ReadyOne; rw [hum, fire_store f, (launch keep w).cells.read_same]; exact hv1
  refine ⟨?_, fun r => ?_, fun r => ?_, fun q i => ?_, fun q i hq => ?_, fun r => ?_, fun r => ?_, ?_, ?_⟩
  · -- no transfer
    intro o ho a tr
    rw [hhu] at ho
    rcases List.mem_append.mp ho with ho | ho
    · exact hw.noInit o ho a tr
    · obtain ⟨e, he, rfl⟩ := List.mem_map.mp ho
      simp only [Occurrence.event?, ne_eq, Option.some.injEq, Prod.mk.injEq, not_and]
      exact fun _ => G.noInit e he tr
  · -- the entry word
    by_cases hW : WrQ x p (entryW r)
    · obtain ⟨rfl, rfl⟩ := wrq_entry hW
      have hge : grpOf keep (.cta r) (.cta .afterGridWait) =
          some (⟨ctaAgent r, ctaEntry perCta ⟨r, [0]⟩, .noValue⟩, []) := rfl
      rw [hge] at hg; obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj hg)
      obtain ⟨_, f, -⟩ := fg_one events
      obtain ⟨old, hold, hmem⟩ := fire_add (p := entryW r) f
      have e := Option.some.inj (hold.symm.trans (hw.entry r))
      rw [hx0] at e
      rw [hum, hmem, (launch keep w).cells.read_same, readAs_nat, hx1]
      simp [ind, ord, ordC] at e ⊢; omega
    · rw [keepW _ (entry_mem r) hW, hw.entry r]
      have := noX (.cta r) 8 rfl (fun e h8 => hW (by
        obtain ⟨s0, rfl⟩ := cstage r e.symm
        subst e
        cases s0 <;> simp [ord, ordC] at h8
        exact .inl ⟨r, rfl, rfl, rfl⟩))
      simp only [ind, this]
  · -- the exit word
    by_cases hW : WrQ x p (exitW r)
    · obtain ⟨t', rfl, rfl⟩ := wrq_exit hW
      have hge : grpOf keep (.lane r t') (.lane 5) =
          some (⟨laneAgent r t', threadExit perCta ⟨r, [0]⟩, .noValue⟩, []) := rfl
      rw [hge] at hg; obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj hg)
      obtain ⟨_, f, -⟩ := fg_one events
      obtain ⟨old, hold, hmem⟩ := fire_add (p := exitW r) f
      have e := Option.some.inj (hold.symm.trans (hw.exit r))
      rw [hum, hmem, (launch keep w).cells.read_same, readAs_nat]
      congr 1
      have a0 : ind (12 ≤ 2 * ord (PC.lane 5) + 1) = 0 := by simp [ind, ord]
      have a1 : ind (12 ≤ 2 * ord (PC.lane 5) + 2) = 1 := by simp [ind, ord]
      rcases fin2_cases t' with rfl | rfl
      · rw [hx0, a0] at e; rw [hx1, hoth (.lane r 1) (by simp), a1]; dsimp only [TileCarrier] at e ⊢; omega
      · rw [hx0, a0] at e; rw [hx1, hoth (.lane r 0) (by simp), a1]; dsimp only [TileCarrier] at e ⊢; omega
    · rw [keepW _ (exit_mem r) hW, hw.exit r]
      have nx : ∀ t' : Fin 2, (12 ≤ posAt u (.lane r t') ↔ 12 ≤ posAt s (.lane r t')) := fun t' =>
        noX (.lane r t') 12 rfl (fun e h12 => hW (by
          obtain ⟨i, rfl, -⟩ := lstage r t' e.symm
          subst e
          simp only [ord] at h12
          obtain rfl : i = 5 := by omega
          exact .inr (.inl ⟨r, t', rfl, .inr (.inr ⟨rfl, rfl⟩)⟩)))
      simp only [ind, nx 0, nx 1]
  · -- `symm_barrier[q][i]`
    by_cases hW : WrQ x p (symmBarrier q i)
    · rcases wrq_bar hW with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
      · -- lane `i` of rank `q` sets it
        have hge : grpOf keep (.lane i q) (.lane 1) =
            some (⟨laneAgent i q, .wait (.word (symmBarrier q i)) .eq 0 (sysMode .relaxed), .noValue⟩,
              [⟨laneAgent i q, .bump ⟨.word (symmBarrier q i), .set, 1, sysMode .release⟩, .noValue⟩]) := rfl
        rw [hge] at hg; obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj hg)
        obtain ⟨mem, pend, v₁, v₂, f₁, f₂⟩ := fg_two events
        obtain ⟨rfl, -⟩ := fire_wait f₁
        rw [hum, fire_set f₂, (launch keep w).cells.read_same, readAs_nat, hx1]
        have h6 : posAt u (.lane q i) < 6 := by
          by_cases e : q = i
          · subst e; rw [hx1]; simp [ord]
          · rw [hoth _ (by simp [Ne.symm e, e])]
            by_contra hn
            have := hw.order q i (by omega)
            rw [hx0] at this; simp [ord] at this
        simp [ind, ord, h6]
      · -- lane `q` of rank `i` resets it
        have hge : grpOf keep (.lane q i) (.lane 2) =
            some (⟨laneAgent q i, .wait (.word (symmBarrier q i)) .eq 1 (sysMode .acquire), .noValue⟩,
              [⟨laneAgent q i, .bump ⟨.word (symmBarrier q i), .set, 0, sysMode .relaxed⟩, .noValue⟩]) := rfl
        rw [hge] at hg; obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj hg)
        obtain ⟨mem, pend, v₁, v₂, f₁, f₂⟩ := fg_two events
        obtain ⟨rfl, -⟩ := fire_wait f₁
        rw [hum, fire_set f₂, (launch keep w).cells.read_same, readAs_nat, hx1]
        simp [ind, ord]
    · rw [keepW _ (bar_mem q i) hW, hw.bar q i]
      have n4 := noX (.lane i q) 4 rfl (fun e h4 => hW (by
        obtain ⟨k, rfl, -⟩ := lstage i q e.symm
        subst e
        simp only [ord] at h4
        obtain rfl : k = 1 := by omega
        exact .inr (.inl ⟨i, q, rfl, .inl ⟨rfl, rfl⟩⟩)))
      have n6 := noX (.lane q i) 6 rfl (fun e h6 => hW (by
        obtain ⟨k, rfl, -⟩ := lstage q i e.symm
        subst e
        simp only [ord] at h6
        obtain rfl : k = 2 := by omega
        exact .inr (.inl ⟨q, i, rfl, .inr (.inl ⟨rfl, rfl⟩)⟩)))
      have n6' : posAt u (.lane q i) < 6 ↔ posAt s (.lane q i) < 6 := by omega
      simp only [ind, n4, n6']
  · -- reset after set
    by_cases e : Who.lane q i = x ∧ 6 = 2 * ord p + 2
    · obtain ⟨e1, e2⟩ := e
      obtain ⟨k, rfl, -⟩ := lstage q i e1.symm
      subst e1
      simp only [ord] at e2
      obtain rfl : k = 2 := by omega
      have hge : grpOf keep (.lane q i) (.lane 2) =
          some (⟨laneAgent q i, .wait (.word (symmBarrier q i)) .eq 1 (sysMode .acquire), .noValue⟩,
            [⟨laneAgent q i, .bump ⟨.word (symmBarrier q i), .set, 0, sysMode .relaxed⟩, .noValue⟩]) := rfl
      rw [hge] at hg; obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj hg)
      obtain ⟨mem, pend, v₁, v₂, f₁, f₂⟩ := fg_two events
      obtain ⟨-, old, hold, hcmp⟩ := fire_wait f₁
      have e := Option.some.inj (hold.symm.trans (hw.bar q i))
      simp only [Cmp.holds] at hcmp
      subst hcmp
      have : 4 ≤ posAt s (.lane i q) := by
        by_contra hn; simp [ind, hn] at e
      exact le_trans this (mono _)
    · have h6 : 6 ≤ posAt s (.lane q i) := (noX (.lane q i) 6 rfl (fun e1 e2 => e ⟨e1, e2⟩)).1 hq
      exact le_trans (hw.order q i h6) (mono _)
  · -- the `__syncthreads` counter
    by_cases hB : BpC x p (.phase ⟨r, [0]⟩ 0)
    · obtain ⟨t', rfl, rfl⟩ := bpc_phase hB
      have hge : grpOf keep (.lane r t') (.lane 3) =
          some (⟨laneAgent r t', .bump ⟨.phase ⟨r, [0]⟩ 0, .add, 1, .atomic .cta .release⟩, .noValue⟩, []) := rfl
      rw [hge] at hg; obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj hg)
      rw [htr]
      simp only [List.map_cons, List.map_nil]
      rw [value_one, hw.phase r]
      rcases fin2_cases t' with rfl | rfl
      · rw [hx0, hx1, hoth (.lane r 1) (by simp)]; simp only [ind, ord]; split_ifs <;> omega
      · rw [hx0, hx1, hoth (.lane r 0) (by simp)]; simp only [ind, ord]; split_ifs <;> omega
    · rw [keepC _ (phase_mem r) hB, hw.phase r]
      have nx : ∀ t' : Fin 2, (8 ≤ posAt u (.lane r t') ↔ 8 ≤ posAt s (.lane r t')) := fun t' =>
        noX (.lane r t') 8 rfl (fun e h8 => hB (by
          obtain ⟨i, rfl, -⟩ := lstage r t' e.symm
          subst e
          simp only [ord] at h8
          obtain rfl : i = 3 := by omega
          exact .inr ⟨r, t', rfl, rfl, rfl⟩))
      simp only [ind, nx 0, nx 1]
  · -- the grid barrier counter
    by_cases hB : BpC x p (.rendezvous (2 * (r : Nat)))
    · obtain ⟨rfl, rfl⟩ := bpc_rdv hB
      have hge : grpOf keep (.cta r) (.cta .afterReady) =
          some (⟨ctaAgent r, .bump ⟨.rendezvous (2 * (r : Nat)), .add, 1, .atomic .gpu .release⟩, .noValue⟩, []) := rfl
      rw [hge] at hg; obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj hg)
      rw [htr]
      simp only [List.map_cons, List.map_nil]
      rw [value_one, hw.rdv r, hx0, hx1]
      simp [ind, ord, ordC]
    · rw [keepC _ (rdv_mem r) hB, hw.rdv r]
      have := noX (.cta r) 4 rfl (fun e h4 => hB (by
        obtain ⟨s0, rfl⟩ := cstage r e.symm
        subst e
        cases s0 <;> simp [ord, ordC] at h4
        exact .inl ⟨r, rfl, rfl, rfl⟩))
      simp only [ind, this]
  · -- the last producer's `.ready` stage
    intro r j hj
    by_cases e : x = .prod r j
    · subst e
      rw [hupc, show prodAgent r j = (Who.prod r j).agent from rfl, Function.update_self] at hj
      obtain ⟨s0, rfl⟩ := prod_stage' hs
      have G' := prod_groups keep r j
      cases s0 with
      | rmw last =>
        cases last
        · simp [grpOf, G'.2.2.1] at hs
        · exact rdyNew r j rfl rfl
      | start =>
        have hj' : (stagesOf keep (Who.prod r j)).cont (.prod .start) vs = .prod .ready := by simpa using hj
        change PC.prod (prodCont .start vs) = PC.prod .ready at hj'
        simp only [PC.prod.injEq, prodCont] at hj'
        split_ifs at hj'
      | ready => simp [grpOf, G'.2.2.2.1] at hs
      | stuck => simp [grpOf, G'.2.2.2.2] at hs
    · rw [hupc, show prodAgent r j = (Who.prod r j).agent from rfl,
        Function.update_of_ne (fun h => e (Who.agent_inj h).symm)] at hj
      exact rdyKeep r (hw.rdyAt r j hj)
  · -- the ready word once no producer is pending
    intro r hP
    have hsame : ∀ j : Fin 2, x ≠ .prod r j → u.pc (prodAgent r j) = s.pc (prodAgent r j) := fun j e => by
      rw [hupc]; exact Function.update_of_ne (fun h => e (Who.agent_inj h).symm) _ _
    by_cases ex : ∃ j, x = .prod r j ∧ (p = .prod .start ∨ p = .prod (.rmw Bool.true))
    · obtain ⟨j0, rfl, hp | hp⟩ := ex
      · -- the counter RMW: the other producer is not pending, so this one read 1
        subst hp
        obtain ⟨f, hf, -⟩ := rmw_group keep r j0
        rw [hf] at hg; obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj hg)
        obtain ⟨hvs, -, -⟩ := rmw_fire events
        have hp0 : Pending keep s r j0 := by
          change PendC keep r j0 (s.pc (Who.prod r j0).agent)
          rw [atPC]; exact hf
        have hcell := hc.1 r ⟨j0, hp0⟩
        have hone : done keep s r = 1 := by
          rcases fin2_cases j0 with rfl | rfl
          · have h1 : ¬ Pending keep s r 1 := fun h1 => hP 1 (by
              unfold Pending; rw [hsame 1 (by simp)]; exact h1)
            simp [done, hp0, h1]
          · have h1 : ¬ Pending keep s r 0 := fun h1 => hP 0 (by
              unfold Pending; rw [hsame 0 (by simp)]; exact h1)
            simp [done, hp0, h1]
        rw [hone] at hcell
        left; refine ⟨j0, ?_⟩
        rw [hupc, show prodAgent r j0 = (Who.prod r j0).agent from rfl, Function.update_self]
        change LastC keep r j0 (some (.ready (.prod (prodCont .start vs))))
        rw [hvs, hcell]
        have : prodCont .start [some (MemCell.of .nat 1)] = .rmw Bool.true := by
          have e1 : [some (MemCell.of .nat 1)] = [some (lastVal Bool.true)] := rfl
          rw [e1]; simp only [prodCont]
          rw [if_neg (fun h => lastVal_ne (by simpa using h))]; simp
        rw [this]; trivial
      · exact .inr (rdyNew r j0 rfl hp)
    · have hsame' : ∀ j : Fin 2, u.pc (prodAgent r j) = s.pc (prodAgent r j) ∨
          (x = .prod r j ∧ ¬ PendC keep r j (u.pc (prodAgent r j)) ∧
            (LastC keep r j (s.pc (prodAgent r j)) → LastC keep r j (u.pc (prodAgent r j))) ∧
            ¬ PendC keep r j (s.pc (prodAgent r j))) := by
        intro j
        by_cases e : x = .prod r j
        · subst e
          right
          obtain ⟨s0, rfl⟩ := prod_stage' hs
          have G' := prod_groups keep r j
          rw [hupc, show prodAgent r j = (Who.prod r j).agent from rfl, Function.update_self, atPC]
          cases s0 with
          | start => exact (ex ⟨j, rfl, .inl rfl⟩).elim
          | rmw last =>
            cases last
            · simp [grpOf, G'.2.2.1] at hs
            · exact (ex ⟨j, rfl, .inr rfl⟩).elim
          | ready => simp [grpOf, G'.2.2.2.1] at hs
          | stuck => simp [grpOf, G'.2.2.2.2] at hs
        · exact .inl (hsame j e)
      have hPs : ∀ j, ¬ Pending keep s r j := by
        intro j hj
        rcases hsame' j with e | ⟨-, -, -, hn⟩
        · exact hP j (by change PendC keep r j (u.pc (prodAgent r j)); rw [e]; exact hj)
        · exact hn hj
      rcases hw.rdyAll r hPs with ⟨j, hj⟩ | h1
      · rcases hsame' j with e | ⟨-, -, hl, -⟩
        · exact .inl ⟨j, by rw [e]; exact hj⟩
        · exact .inl ⟨j, hl hj⟩
      · exact .inr (rdyKeep r h1)

/-- The invariant after one step of the launch, on a state with the run invariants. -/
theorem winv_step {keep : Bool} {w : CellWrites} {s u : Config PC} {ch : Choice} (hu : UInv keep w s)
    (hi : GInv keep s) (hc : CInv keep s) (hw : WInv keep w s) (st : step (launch keep w) s ch u) :
    WInv keep w u := by
  obtain ⟨_, hdom, hpend, _, harr⟩ := hu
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
    have hag : (stagesOf keep x).agent = x.agent := by cases x <;> rfl
    have g : (stagesOf keep x).guard p (s.mem.view (stagesOf keep x).agent) := by
      rw [hag]; exact inv_guard hI
    have hnx : ((launch keep w).program x.agent).next p s.mem =
        fixedNext ((stagesOf keep x).cont p) (grpOf keep x p) := by
      rw [launch_program]; exact (stagesOf_good keep x).next p s.mem g
    rw [launch_program] at success
    refine winv_seg hw hI atPC success ⟨_, _, rfl⟩ ?_
    simp only [hnx]
  | @fire a h t k final vs atPC owned events =>
    obtain ⟨x, rfl⟩ := hdom a (by rw [atPC]; exact Option.some_ne_none _)
    have hcur : ∃ p, grpOf keep x p = some (h, t) ∧ k = (stagesOf keep x).cont p ∧
        ∀ c, c.IsBarrier → Trace.arrivals s.trace x.agent c = arrOf x p c := by
      have := harr x; rw [atPC] at this; exact this
    obtain ⟨p, hg, rfl, -⟩ := hcur
    exact winv_fire hw hc atPC hg events
  | deliver outstanding _ _ _ _ _ _ =>
    rw [hpend] at outstanding
    simp at outstanding

/-- **The words along every run.** -/
theorem winv_run {keep : Bool} {w : CellWrites} {init : DistState} {sched : Schedule} {f : Config PC}
    (hstart : ∀ x : Who, Inv keep x (startOf x) (init.view x.agent)) (hz : CounterZero init)
    (hwz : WordsZero init) (run : Run (launch keep w) ((launch keep w).initial init) sched f) :
    UInv keep w f ∧ GInv keep f ∧ CInv keep f ∧ WInv keep w f := by
  have key : ∀ s sched f, Run (launch keep w) s sched f → UInv keep w s → GInv keep s → CInv keep s →
      WInv keep w s → UInv keep w f ∧ GInv keep f ∧ CInv keep f ∧ WInv keep w f := by
    intro s sched f run
    induction run with
    | nil => exact fun hu hg hc hw => ⟨hu, hg, hc, hw⟩
    | cons st _ ih =>
      exact fun hu hg hc hw => ih (uinv_step hu st) (ginv_step hu hg st) (cinv_step hu hg hc st)
        (winv_step hu hg hc hw st)
  exact key _ _ _ run (uinv_init keep w init) (ginv_init keep w init hstart) (cinv_init keep w init hz)
    (winv_init keep w init hwz)

#axiomsClean winv_init
#axiomsClean winv_seg
#axiomsClean winv_fire
#axiomsClean winv_run

end
end VeriTile.Bench.MoeReduceRS.A2AConsumerWords
