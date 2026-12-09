import VeriTile.Dist.Judgment
import bench.dist.moe.all_to_all_single_2d.Proofs.Layout

/-! Complete S4 distributed correctness proof for single-call repaired MoE D1
(`all_to_all_single_2d_fixed.py`, `#182`).

Models each rank `r : Fin p.W` as a single stream-ordered agent `rankAgent r = .cta ⟨r, [0]⟩`
(`num_sm = 1`) executing the repaired host sequence on arbitrary `p : Params`
(`0 < p.H`, `p.FitsCapacity`), arbitrary `reach : ShmemReach` (including `.ownRank`),
arbitrary `w : CellWrites`, and arbitrary `init : DistState`:
1. `W` non-blocking `putmem_nbi_block` initiations `p.putTransfer r d` (`d = 0..W-1`);
2. Mid-call `nvshmem_barrier_all_on_stream()` via M6 rendezvous (`PendingArrival` drains all
   prior puts of rank `r`; `BarrierCompletionEdge` orders every delivery before peer `copyAll`);
3. Local unpack `cp_from_recv_buf` (`IS_INTRA_NODE = False`) via `copyAllSeg r "output"`;
4. Trailing `nvshmem_barrier_all_on_stream()` (round 2 on the same rendezvous counter).

M6 stand-in: the correctness theorems represent the host `nvshmem_barrier_all_on_stream()` by the M6 device-barrier lowering on `rankAgent r` (`num_sm = 1`); the signed text (owner decision of 2026-12-06, item (d), under E-NV13 in `PrimitiveSources.md`) assigns D1's fixed host to §5.9; the §5.9 facts in `HostBarrier.lean` are separate and are not used by the correctness theorems (follow-up #1331).

Proves over every reachable prefix and every completed schedule, with zero `CountingEdge`s
(`#print_trust_assumptions`: `none` on these abstract-model theorems; representing the source
rests on `host_barrier_on_stream` (no claim on direct load/store runs: owner decision of
2026-12-04, list `bh`, option (ii)), NVSHMEM `putmem_nbi_block` (M1), and same-rank CUDA current-stream order B3(b), encoded here as program order of
`rankAgent r`):
- `sound`: `SoundLaunch (launch p reach w)`
- `drf`: `DRF (launch p reach w) init` (holds at BOTH `.ownRank` and `.global`)
- `no_fault`: `∀ sched f, Run ... f → ¬ Fault ... f`
- `can_complete_from_every_prefix`: `CanCompleteFromEveryPrefix (launch p reach w) init`
- `completes`: `Completes (launch p reach w) init`
- `implements_all`: `ImplementsAll (launch p reach w) init (Post p init)` tying final memory
  to signed S7 `AllToAllV p.compactLayout` (on `"output"`), signed S7 `AllToAllV p.slottedLayout`
  (on `"recv_buf"`), exact physical cell equalities, and exact frame on untouched cells. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.SingleCall
open VeriTile.Dist VeriTile.Triton VeriTile.Bench.MoeAllToAllSingle2D.Layout
open private deliverMemory bumpMem from VeriTile.Dist.Exec
attribute [local instance] Classical.propDecidable

/-! ## Shared barrier, delivery, and memory helpers -/

def barCounter : Counter := .rendezvous 1
private abbrev inr2 {a b c : Prop} (h : c) : a ∨ b ∨ c := Or.inr (Or.inr h)
def arriveEv : Event := .bump ⟨barCounter, .add, 1, .shmem .release⟩
def waitEv (thresh : Nat) : Event := .wait barCounter .ge thresh (.shmem .acquire)

def participants (W : Nat) : List Agent :=
  (List.finRange W).map rankAgent

theorem participants_nodup (W : Nat) : (participants W).Nodup := by
  unfold participants
  exact (List.nodup_finRange W).map (fun _ _ h => rankAgent_inj h)

theorem mem_participants_iff {W : Nat} {a : Agent} :
    a ∈ participants W ↔ ∃ r : Fin W, a = rankAgent r := by
  simp only [participants, List.mem_map, List.mem_finRange, true_and]
  constructor
  · rintro ⟨r, rfl⟩; exact ⟨r, rfl⟩
  · rintro ⟨r, rfl⟩; exact ⟨r, rfl⟩

theorem participants_length (W : Nat) : (participants W).length = W := by
  simp [participants]

theorem writes_frame (w : CellWrites) (q : Addr) (dst : Nat → Addr) (val : Nat → MemCell)
    (ks : List Nat) (s : DistState) (away : ∀ k ∈ ks, q ≠ dst k) :
    (ks.foldl (fun acc k => w.put acc (dst k) (val k)) s).cell q = s.cell q := by
  induction ks generalizing s with
  | nil => rfl
  | cons k ks ih =>
    exact (ih _ (fun j hj => away j (List.mem_cons_of_mem _ hj))).trans
      (w.read_other _ _ _ _ (away k List.mem_cons_self))

theorem writes_hit (w : CellWrites) (q : Addr) (dst : Nat → Addr) (val : Nat → MemCell)
    (ks : List Nat) (s : DistState) (v : MemCell)
    (agree : ∀ k ∈ ks, dst k = q → val k = v)
    (hit : (∃ k ∈ ks, dst k = q) ∨ s.cell q = v) :
    (ks.foldl (fun acc k => w.put acc (dst k) (val k)) s).cell q = v := by
  induction ks generalizing s with
  | nil => simpa using hit
  | cons k ks ih =>
    apply ih _ (fun j hj => agree j (List.mem_cons_of_mem _ hj))
    dsimp only
    by_cases hkq : dst k = q
    · right; rw [hkq, w.read_same]; exact agree k List.mem_cons_self hkq
    · rw [w.read_other _ _ _ _ (Ne.symm hkq)]
      rcases hit with ⟨j, hj, hjeq⟩ | hsame
      · rcases List.mem_cons.mp hj with rfl | hj'
        · exact absurd hjeq hkq
        · exact Or.inl ⟨j, hj', hjeq⟩
      · exact Or.inr hsame

private theorem zip_map_eq {α β γ : Type} (xs : List α) (f : α → β) (g : α → γ) :
    (xs.map f).zip (xs.map g) = xs.map (fun x => (f x, g x)) := by
  induction xs with
  | nil => rfl
  | cons x xs ih => simp [ih]

theorem deliverMemory_putTransfer (p : Params) (w : CellWrites) (m : Machine)
    (s d : Fin p.W) (ticket old : Nat) :
    deliverMemory w m ⟨rankAgent s, p.putTransfer s d, ticket, none⟩
        ⟨.delivered (rankAgent s), .add, 1, .shmem .release⟩ old =
      (List.range (p.count s d * p.H)).foldl
        (fun acc k => w.put acc (p.recvCell s d k) (m.mem.cell (p.sendCell s d k))) m.mem := by
  simp [deliverMemory, Params.putTransfer, bumpMem, List.map_map, zip_map_eq,
    List.foldl_map, Function.comp_def]

theorem deliverMemory_putTransfer_hit (p : Params) (cap : p.FitsCapacity) (width : 0 < p.H)
    (w : CellWrites) (m : Machine) (s d : Fin p.W) (ticket old : Nat)
    {k : Nat} (hk : k < p.count s d * p.H) :
    (deliverMemory w m ⟨rankAgent s, p.putTransfer s d, ticket, none⟩
        ⟨.delivered (rankAgent s), .add, 1, .shmem .release⟩ old).cell (p.recvCell s d k) =
      m.mem.cell (p.sendCell s d k) := by
  rw [deliverMemory_putTransfer]
  refine writes_hit w _ (p.recvCell s d) (fun j => m.mem.cell (p.sendCell s d j))
    (List.range (p.count s d * p.H)) m.mem _ ?_ (Or.inl ⟨k, List.mem_range.mpr hk, rfl⟩)
  intro j hj heq
  have hjlt := List.mem_range.mp hj
  obtain ⟨_, _, hjk⟩ := p.recvCell_disjoint cap width hjlt hk heq
  rw [hjk]

theorem deliverMemory_putTransfer_frame (p : Params) (w : CellWrites) (m : Machine)
    (s d : Fin p.W) (ticket old : Nat) {q : Addr}
    (hq : ∀ k < p.count s d * p.H, q ≠ p.recvCell s d k) :
    (deliverMemory w m ⟨rankAgent s, p.putTransfer s d, ticket, none⟩
        ⟨.delivered (rankAgent s), .add, 1, .shmem .release⟩ old).cell q = m.mem.cell q := by
  rw [deliverMemory_putTransfer]
  exact writes_frame w q (p.recvCell s d) _ _ m.mem (fun k hk => hq k (List.mem_range.mp hk))

theorem putTransfer_inj_nonempty {p : Params} (width : 0 < p.H)
    {s₁ d₁ s₂ d₂ : Fin p.W} (hpos : 0 < p.count s₁ d₁)
    (heq : p.putTransfer s₁ d₁ = p.putTransfer s₂ d₂) : s₁ = s₂ ∧ d₁ = d₂ := by
  have hcomp := congrArg Transfer.completion heq
  simp only [Params.putTransfer, Option.some.injEq, Bump.mk.injEq, Counter.delivered.injEq] at hcomp
  have hs : s₁ = s₂ := rankAgent_inj hcomp.1
  subst hs
  have hdst := congrArg Transfer.dst heq
  have hmem1 : p.recvCell s₁ d₁ 0 ∈ (p.putTransfer s₁ d₁).dst := by
    simp only [Params.putTransfer, List.mem_map, List.mem_range]
    exact ⟨0, Nat.mul_pos hpos width, rfl⟩
  rw [hdst] at hmem1
  simp only [Params.putTransfer, List.mem_map, List.mem_range] at hmem1
  obtain ⟨k₂, _, hk₂⟩ := hmem1
  have hd : d₁ = d₂ := Fin.ext (Space.global.inj (congrArg Addr.space hk₂.symm))
  exact ⟨rfl, hd⟩

/-! ## Single-call program and launch -/

inductive PC where
  | send (d : Nat)
  | midWait
  | copyAll
  | trailWait
  | done
  deriving DecidableEq

/-- Program of `rankAgent r` in the single-call repaired D1 protocol. -/
noncomputable def rankProgram (p : Params) (r : Fin p.W) : AgentProgram PC where
  segment
    | .copyAll => p.copyAllSeg r "output"
    | _ => idleSeg (rankAgent r)
  next pc _ :=
    match pc with
    | .send d =>
      if h : d < p.W then
        .emitGroup ⟨rankAgent r, .initiate (p.putTransfer r ⟨d, h⟩), .noValue⟩ []
          (fun _ => .send (d + 1))
      else
        .emitGroup ⟨rankAgent r, arriveEv, .noValue⟩ [] (fun _ => .midWait)
    | .midWait =>
      .emitGroup ⟨rankAgent r, waitEv p.W, .noValue⟩ [] (fun _ => .copyAll)
    | .copyAll =>
      .emitGroup ⟨rankAgent r, arriveEv, .noValue⟩ [] (fun _ => .trailWait)
    | .trailWait =>
      .emitGroup ⟨rankAgent r, waitEv (2 * p.W), .noValue⟩ [] (fun _ => .done)
    | .done => .finish

def dummyProgram (a : Agent) : AgentProgram PC where
  segment _ := idleSeg a
  next _ _ := .finish

/-- Single-call repaired D1 launch (`all_to_all_single_2d_fixed.py`), parameterized over
arbitrary `p : Params`, arbitrary `reach : ShmemReach`, and arbitrary `w : CellWrites`. -/
noncomputable def launch (p : Params) (reach : ShmemReach) (w : CellWrites) : Launch PC where
  program a :=
    match a with
    | .cta ⟨rv, [0]⟩ => if h : rv < p.W then rankProgram p ⟨rv, h⟩ else dummyProgram a
    | _ => dummyProgram a
  start a :=
    match a with
    | .cta ⟨rv, [0]⟩ => if rv < p.W then some (.send 0) else none
    | _ => none
  symm := isSymm
  reach := reach
  gridRank _ := 1
  abstractInitial _ := 0
  roster c := if c = barCounter then some (participants p.W) else none
  cells := w

theorem launch_program_rank (p : Params) (reach : ShmemReach) (w : CellWrites) (r : Fin p.W) :
    (launch p reach w).program (rankAgent r) = rankProgram p r := by
  simp [launch, rankAgent, r.isLt]

theorem launch_start_rank (p : Params) (reach : ShmemReach) (w : CellWrites) (r : Fin p.W) :
    (launch p reach w).start (rankAgent r) = some (.send 0) := by
  simp [launch, rankAgent, r.isLt]

theorem launch_start_other (p : Params) (reach : ShmemReach) (w : CellWrites) {a : Agent}
    (ha : a ∉ participants p.W) : (launch p reach w).start a = none := by
  cases a with
  | cta c =>
    rcases c with ⟨rv, pid⟩
    cases pid with
    | nil => rfl
    | cons x xs =>
      cases x with
      | zero =>
        cases xs with
        | nil =>
          have hge : ¬ rv < p.W := fun hlt => ha (mem_participants_iff.mpr ⟨⟨rv, hlt⟩, rfl⟩)
          simp [launch, hge]
        | cons _ _ => rfl
      | succ _ => rfl
  | rank _ | group _ _ | thread _ _ _ => rfl

/-! ## Exact linear cursor stage for each rank -/

def cursorOfStage (p : Params) (r : Fin p.W) (st : Nat) : Option (Cursor PC) :=
  if h : st < 2 * p.W then
    if st % 2 = 0 then some (.ready (.send (st / 2)))
    else some (.waiting ⟨rankAgent r, .initiate (p.putTransfer r ⟨st / 2, by omega⟩), .noValue⟩ []
      (fun _ => .send (st / 2 + 1)))
  else if st = 2 * p.W then some (.ready (.send p.W))
  else if st = 2 * p.W + 1 then some (.waiting ⟨rankAgent r, arriveEv, .noValue⟩ [] (fun _ => .midWait))
  else if st = 2 * p.W + 2 then some (.ready .midWait)
  else if st = 2 * p.W + 3 then some (.waiting ⟨rankAgent r, waitEv p.W, .noValue⟩ [] (fun _ => .copyAll))
  else if st = 2 * p.W + 4 then some (.ready .copyAll)
  else if st = 2 * p.W + 5 then some (.waiting ⟨rankAgent r, arriveEv, .noValue⟩ [] (fun _ => .trailWait))
  else if st = 2 * p.W + 6 then some (.ready .trailWait)
  else if st = 2 * p.W + 7 then some (.waiting ⟨rankAgent r, waitEv (2 * p.W), .noValue⟩ [] (fun _ => .done))
  else if st = 2 * p.W + 8 then some (.ready .done)
  else none

def stageArrivals (W st : Nat) : Nat :=
  if 2 * W + 6 ≤ st then 2 else if 2 * W + 2 ≤ st then 1 else 0

def stageSent (W st : Nat) : Nat :=
  min W (st / 2)

def histArrivals (h : History) (a : Agent) : Nat :=
  (h.filterMap Occurrence.event?).countP
    (fun ae => decide (ae.1 = a ∧ ae.2.bump? = some ⟨barCounter, .add, 1, .shmem .release⟩))

theorem histArrivals_append (h₁ h₂ : History) (a : Agent) :
    histArrivals (h₁ ++ h₂) a = histArrivals h₁ a + histArrivals h₂ a := by
  simp [histArrivals, List.filterMap_append, List.countP_append]

private theorem trace_of_history_append (m : Machine) (s : Config PC) (o : Occurrence)
    (hh : m.history = s.history ++ [o]) :
    m.trace = s.toMachine.trace ++ o.event?.toList := by
  cases he : o.event? <;> simp [Machine.trace, hh, List.filterMap_append, he]

private theorem histArrivals_eq_trace_arrivals (m : Machine) (a : Agent)
    (honly : ∀ x ∈ m.trace, x.1 = a → ∀ b, x.2.bump? = some b → b.counter = barCounter →
      b = ⟨barCounter, .add, 1, .shmem .release⟩) :
    histArrivals m.history a = Trace.arrivals m.trace a barCounter := by
  unfold histArrivals Trace.arrivals Machine.trace at *
  suffices ∀ (h : History),
      (∀ x ∈ h.filterMap Occurrence.event?, x.1 = a → ∀ b, x.2.bump? = some b →
        b.counter = barCounter → b = ⟨barCounter, .add, 1, .shmem .release⟩) →
      (h.filterMap Occurrence.event?).countP
          (fun ae => decide (ae.1 = a ∧ ae.2.bump? = some ⟨barCounter, .add, 1, .shmem .release⟩)) =
        (h.filterMap Occurrence.event?).countP
          (fun x => decide (x.1 = a ∧ Option.map Bump.counter x.2.bump? = some barCounter)) from
    this m.history honly
  intro h
  induction h with
  | nil => intro _; rfl
  | cons o os ih =>
    intro honly'
    simp only [List.filterMap_cons]
    cases ho : o.event? with
    | none =>
      exact ih (fun x hx => honly' x (by simpa [ho] using hx))
    | some ae =>
      simp only [List.countP_cons]
      have htail := ih (fun x hx => honly' x (by simpa [ho] using List.mem_cons_of_mem _ hx))
      rw [htail]
      have hhead : decide (ae.1 = a ∧ ae.2.bump? = some ⟨barCounter, .add, 1, .shmem .release⟩) =
          decide (ae.1 = a ∧ ae.2.bump?.map Bump.counter = some barCounter) := by
        by_cases ha : ae.1 = a
        · cases hb : ae.2.bump? with
          | none => simp [ha]
          | some b =>
            by_cases hc : b.counter = barCounter
            · have hbeq := honly' ae (by simp [ho]) ha b hb hc
              simp [ha, hbeq]
            · have hne : b ≠ ⟨barCounter, .add, 1, .shmem .release⟩ := fun h => hc (by rw [h])
              simp [ha, hc, hne]
        · simp [ha]
      rw [hhead]

private theorem sum_finRange_eq {W : Nat} (f g : Fin W → Nat) (h : ∀ r, f r = g r) :
    ((List.finRange W).map f).sum = ((List.finRange W).map g).sum := by
  congr 1; exact List.map_congr_left (fun r _ => h r)

private theorem sum_finRange_update {W : Nat} (f : Fin W → Nat) (r : Fin W) (v : Nat) :
    ((List.finRange W).map (Function.update f r v)).sum + f r =
      ((List.finRange W).map f).sum + v := by
  have hmem : r ∈ List.finRange W := List.mem_finRange r
  have hnd : (List.finRange W).Nodup := List.nodup_finRange W
  suffices ∀ (xs : List (Fin W)), xs.Nodup → r ∈ xs →
      (xs.map (Function.update f r v)).sum + f r = (xs.map f).sum + v from
    this (List.finRange W) hnd hmem
  intro xs hnd hmem
  induction xs with
  | nil => cases hmem
  | cons x xs ih =>
    rw [List.nodup_cons] at hnd
    rcases List.mem_cons.mp hmem with hrx | hmem'
    · subst hrx
      have hrest : xs.map (Function.update f r v) = xs.map f :=
        List.map_congr_left (fun y hy => Function.update_of_ne (fun h => hnd.1 (by rw [← h]; exact hy)) v f)
      simp only [List.map_cons, List.sum_cons, Function.update_self, hrest]
      omega
    · have hne : x ≠ r := fun h => hnd.1 (h ▸ hmem')
      simp only [List.map_cons, List.sum_cons, Function.update_of_ne hne]
      have hsub := ih hnd.2 hmem'
      omega

private theorem sum_finRange_le {W k : Nat} (f : Fin W → Nat)
    (hle : ∀ r, f r ≤ k) : ((List.finRange W).map f).sum ≤ k * W := by
  have h : ∀ (xs : List (Fin W)), (xs.map f).sum ≤ k * xs.length := by
    intro xs
    induction xs with
    | nil => simp
    | cons x xs ih =>
      simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.mul_succ]
      have := hle x
      omega
  simpa [List.length_finRange] using h (List.finRange W)

private theorem all_eq_of_sum_ge {W k : Nat} (f : Fin W → Nat)
    (hle : ∀ r, f r ≤ k) (hsum : k * W ≤ ((List.finRange W).map f).sum) (r : Fin W) :
    f r = k := by
  by_contra hne
  have hlt : f r < k := Nat.lt_of_le_of_ne (hle r) hne
  have hsum_upd := sum_finRange_update f r k
  have hle_upd : ((List.finRange W).map (Function.update f r k)).sum ≤ k * W := by
    apply sum_finRange_le
    intro x
    by_cases hx : x = r
    · subst hx; simp [Function.update_self]
    · simp [Function.update_of_ne hx, hle x]
  omega

private theorem counterValue_append_single (tr : Trace) (ae : Agent × Event) :
    Counter.value (fun _ => 0) (tr ++ [ae]) barCounter =
      match ae.2.bump? with
      | some b => if b.counter = barCounter then b.op.apply (Counter.value (fun _ => 0) tr barCounter) b.amount
                  else Counter.value (fun _ => 0) tr barCounter
      | none => Counter.value (fun _ => 0) tr barCounter := by
  unfold Counter.value
  rw [List.foldl_append]
  rfl

private theorem rosterDiscipline_append {p : Params} {reach : ShmemReach} {w : CellWrites}
    {tr : Trace} (hOk : RosterDiscipline (launch p reach w) tr) {ae : Agent × Event}
    (hNew : ∀ c, c.IsBarrier →
      (∀ b, ae.2.bump? = some b → b.counter = c →
        ∃ members m, (launch p reach w).roster c = some members ∧ members.Nodup ∧
          (launch p reach w).initialCount c = 0 ∧ ae.1 ∈ members ∧ b = ⟨c, .add, 1, m⟩ ∧
          (Trace.arrivals tr ae.1 c = 0 ∨
            ∃ m', (ae.1, .wait c .ge (Trace.arrivals tr ae.1 c * members.length) m') ∈ tr)) ∧
      ∀ cmp n m members, ae.2 = .wait c cmp n m → (launch p reach w).roster c = some members →
        ae.1 ∈ members ∧ cmp = .ge ∧ 0 < Trace.arrivals tr ae.1 c ∧
          n = Trace.arrivals tr ae.1 c * members.length) :
    RosterDiscipline (launch p reach w) (tr ++ [ae]) := by
  intro pre x post heq c hc
  rcases List.eq_nil_or_concat post with rfl | ⟨post', y, rfl⟩
  · have hpre : pre = tr := (List.append_inj_left' heq rfl).symm
    subst hpre
    have hx : x = ae := by
      have h' := List.append_inj_right' heq rfl
      simpa using h'.symm
    subst hx
    exact hNew c hc
  · have heq' : tr ++ [ae] = (pre ++ x :: post') ++ [y] := by simpa [List.append_assoc] using heq
    have htr : tr = pre ++ x :: post' := List.append_inj_left' heq' rfl
    exact hOk pre x post' htr c hc

private theorem rosterDiscipline_append_nonBarrier {p : Params} {reach : ShmemReach} {w : CellWrites}
    {tr : Trace} (hOk : RosterDiscipline (launch p reach w) tr) {ae : Agent × Event}
    (hnb : ∀ b, ae.2.bump? = some b → ¬ b.counter.IsBarrier)
    (hnw : ∀ c cmp n m, ae.2 = .wait c cmp n m → ¬ c.IsBarrier) :
    RosterDiscipline (launch p reach w) (tr ++ [ae]) :=
  rosterDiscipline_append hOk fun c hc =>
    ⟨fun b hb hbc => False.elim (hnb b hb (hbc ▸ hc)),
     fun cmp n m _ hw _ => False.elim (hnw c cmp n m hw hc)⟩

/-! ## Inductive invariant parameterized by explicit `stage : Fin p.W → Nat` -/

def RouteDelivered (p : Params) (h : History) (s d : Fin p.W) : Prop :=
  ∃ (i st : Nat), h[i]? = some (Occurrence.delivered (rankAgent s) (p.putTransfer s d) st)

structure StateInv (p : Params) (reach : ShmemReach) (init : DistState)
    (stage : Fin p.W → Nat) (s : Config PC) : Prop where
  stageLe : ∀ r, stage r ≤ 2 * p.W + 9
  pcRank : ∀ r, s.pc (rankAgent r) = cursorOfStage p r (stage r)
  pcOther : ∀ a, a ∉ participants p.W → s.pc a = none
  histShape : ∀ (i : Nat) (x : Occurrence), s.history[i]? = some x →
    (∃ r : Fin p.W, x = Occurrence.segment (rankAgent r) ∅ ∅) ∨
    (∃ r : Fin p.W, x = Occurrence.segment (rankAgent r) (p.copyAllReads r) (p.copyAllWrites r "output") ∧
      2 * p.W + 5 ≤ stage r ∧
      ∃ jw < i, s.history[jw]? = some (Occurrence.issued (rankAgent r) ⟨rankAgent r, waitEv p.W, .noValue⟩)) ∨
    (∃ r d : Fin p.W, x = Occurrence.issued (rankAgent r) ⟨rankAgent r, .initiate (p.putTransfer r d), .noValue⟩ ∧
      d.val < stageSent p.W (stage r)) ∨
    (∃ r : Fin p.W, x = Occurrence.issued (rankAgent r) ⟨rankAgent r, arriveEv, .noValue⟩ ∧
      1 ≤ stageArrivals p.W (stage r)) ∨
    (∃ r : Fin p.W, x = Occurrence.issued (rankAgent r) ⟨rankAgent r, waitEv p.W, .noValue⟩ ∧
      2 * p.W + 4 ≤ stage r) ∨
    (∃ r : Fin p.W, x = Occurrence.issued (rankAgent r) ⟨rankAgent r, waitEv (2 * p.W), .noValue⟩ ∧
      2 * p.W + 8 ≤ stage r) ∨
    (∃ r d : Fin p.W, ∃ st < i, x = Occurrence.delivered (rankAgent r) (p.putTransfer r d) st ∧
      d.val < stageSent p.W (stage r) ∧
      s.history[st]? = some (Occurrence.issued (rankAgent r) ⟨rankAgent r, .initiate (p.putTransfer r d), .noValue⟩))
  copyUnique : ∀ (i j : Nat) (r : Fin p.W),
    (p.copyAllWrites r "output").Nonempty →
    s.history[i]? = some (Occurrence.segment (rankAgent r) (p.copyAllReads r) (p.copyAllWrites r "output")) →
    s.history[j]? = some (Occurrence.segment (rankAgent r) (p.copyAllReads r) (p.copyAllWrites r "output")) →
    i = j
  midWaitUnique : ∀ (i j : Nat) (r : Fin p.W),
    s.history[i]? = some (Occurrence.issued (rankAgent r) ⟨rankAgent r, waitEv p.W, .noValue⟩) →
    s.history[j]? = some (Occurrence.issued (rankAgent r) ⟨rankAgent r, waitEv p.W, .noValue⟩) →
    i = j
  delivUnique : ∀ (i j : Nat) (r d : Fin p.W) (st₁ st₂ : Nat),
    0 < p.count r d →
    s.history[i]? = some (Occurrence.delivered (rankAgent r) (p.putTransfer r d) st₁) →
    s.history[j]? = some (Occurrence.delivered (rankAgent r) (p.putTransfer r d) st₂) →
    i = j
  pendingValid : ∀ o ∈ s.pending, ∃ r d : Fin p.W,
    o.owner = rankAgent r ∧ o.transfer = p.putTransfer r d ∧ o.values = none ∧
    o.start < s.history.length ∧
    s.history[o.start]? = some (Occurrence.issued (rankAgent r) ⟨rankAgent r, .initiate (p.putTransfer r d), .noValue⟩) ∧
    d.val < stageSent p.W (stage r) ∧ stage r ≤ 2 * p.W + 1 ∧
    (0 < p.count r d → ¬ RouteDelivered p s.history r d)
  pendingStartNodup : (s.pending.map (·.start)).Nodup
  pendingNonemptyNodup : ∀ o₁ ∈ s.pending, ∀ o₂ ∈ s.pending,
    ∀ r d : Fin p.W, 0 < p.count r d →
    o₁.owner = rankAgent r → o₁.transfer = p.putTransfer r d →
    o₂.owner = rankAgent r → o₂.transfer = p.putTransfer r d →
    o₁ = o₂
  pendingBalance : ∀ t : Transfer,
    s.toMachine.trace.countP (fun x => x.2 = .initiate t) =
      s.toMachine.trace.countP (fun x => x.2 = .complete t) +
        s.pending.countP (fun o => o.transfer = t)
  sentAccounted : ∀ r d : Fin p.W, d.val < stageSent p.W (stage r) →
    (∃ o ∈ s.pending, o.owner = rankAgent r ∧ o.transfer = p.putTransfer r d) ∨
      RouteDelivered p s.history r d
  midArrivedWitness : ∀ r : Fin p.W, 2 * p.W + 2 ≤ stage r →
    ∃ (ra : Nat), s.history[ra]? = some (Occurrence.issued (rankAgent r) ⟨rankAgent r, arriveEv, .noValue⟩) ∧
      histArrivals (s.history.take (ra + 1)) (rankAgent r) = 1 ∧
      ∀ d : Fin p.W, ∃ (idel st : Nat), st < idel ∧ idel < ra ∧
        s.history[st]? = some (Occurrence.issued (rankAgent r) ⟨rankAgent r, .initiate (p.putTransfer r d), .noValue⟩) ∧
        s.history[idel]? = some (Occurrence.delivered (rankAgent r) (p.putTransfer r d) st)
  midWaitedWitness : ∀ r : Fin p.W, 2 * p.W + 4 ≤ stage r →
    ∃ (jw : Nat), s.history[jw]? = some (Occurrence.issued (rankAgent r) ⟨rankAgent r, waitEv p.W, .noValue⟩) ∧
      ∀ s' : Fin p.W, ∃ ra < jw,
        s.history[ra]? = some (Occurrence.issued (rankAgent s') ⟨rankAgent s', arriveEv, .noValue⟩) ∧
        histArrivals (s.history.take (ra + 1)) (rankAgent s') = 1 ∧
        1 ≤ histArrivals (s.history.take jw) (rankAgent s') ∧
        ∀ d : Fin p.W, ∃ (idel st : Nat), st < idel ∧ idel < ra ∧
          s.history[st]? = some (Occurrence.issued (rankAgent s') ⟨rankAgent s', .initiate (p.putTransfer s' d), .noValue⟩) ∧
          s.history[idel]? = some (Occurrence.delivered (rankAgent s') (p.putTransfer s' d) st)
  arrivalsCount : ∀ r : Fin p.W, histArrivals s.history (rankAgent r) = stageArrivals p.W (stage r)
  barCount : Counter.value (fun _ => 0) s.toMachine.trace barCounter =
    ((List.finRange p.W).map (fun r => stageArrivals p.W (stage r))).sum
  rosterOk : ∀ (w : CellWrites), RosterDiscipline (launch p reach w) s.toMachine.trace
  memRecv : ∀ s' d' : Fin p.W, ∀ k < p.count s' d' * p.H,
    s.mem.cell (p.recvCell s' d' k) =
      if RouteDelivered p s.history s' d' then init.cell (p.sendCell s' d' k)
      else init.cell (p.recvCell s' d' k)
  memOut : ∀ d' s' : Fin p.W, ∀ i < p.count s' d', ∀ j < p.H,
    s.mem.cell (outAddr d' ((p.recvOffset d' s' + i) * p.H + j)) =
      if 2 * p.W + 5 ≤ stage d' then init.cell (p.sendCell s' d' (i * p.H + j))
      else init.cell (outAddr d' ((p.recvOffset d' s' + i) * p.H + j))
  memFrame : ∀ q : Addr,
    (∀ s' d' : Fin p.W, ∀ k < p.count s' d' * p.H, q ≠ p.recvCell s' d' k) →
    (∀ d' s' : Fin p.W, ∀ i < p.count s' d', ∀ j < p.H,
      q ≠ outAddr d' ((p.recvOffset d' s' + i) * p.H + j)) →
    s.mem.cell q = init.cell q

/-! ## Cursor and history helpers -/

private theorem cursorOfStage_ready_cases {p : Params} {r : Fin p.W} {st : Nat} {pc : PC}
    (heq : cursorOfStage p r st = some (.ready pc)) :
    (st < 2 * p.W ∧ st % 2 = 0 ∧ pc = .send (st / 2)) ∨
    (st = 2 * p.W ∧ pc = .send p.W) ∨
    (st = 2 * p.W + 2 ∧ pc = .midWait) ∨
    (st = 2 * p.W + 4 ∧ pc = .copyAll) ∨
    (st = 2 * p.W + 6 ∧ pc = .trailWait) ∨
    (st = 2 * p.W + 8 ∧ pc = .done) := by
  unfold cursorOfStage at heq
  split_ifs at heq with h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 h11
  all_goals try cases heq
  · exact Or.inl ⟨h1, h2, rfl⟩
  · exact Or.inr (Or.inl ⟨h3, rfl⟩)
  · exact Or.inr (Or.inr (Or.inl ⟨h5, rfl⟩))
  · exact Or.inr (Or.inr (Or.inr (Or.inl ⟨h7, rfl⟩)))
  · exact inr2 (inr2 (Or.inl ⟨h9, rfl⟩))
  · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨h11, rfl⟩))))

private theorem cursorOfStage_waiting_cases {p : Params} {r : Fin p.W} {st : Nat}
    {h : Emission} {t : List Emission} {k : List (Option MemCell) → PC}
    (heq : cursorOfStage p r st = some (.waiting h t k)) :
    t = [] ∧ (
      (∃ hlt : st < 2 * p.W, st % 2 = 1 ∧
        h = ⟨rankAgent r, .initiate (p.putTransfer r ⟨st / 2, by omega⟩), .noValue⟩ ∧
        k = (fun _ => .send (st / 2 + 1))) ∨
      (st = 2 * p.W + 1 ∧ h = ⟨rankAgent r, arriveEv, .noValue⟩ ∧ k = (fun _ => .midWait)) ∨
      (st = 2 * p.W + 3 ∧ h = ⟨rankAgent r, waitEv p.W, .noValue⟩ ∧ k = (fun _ => .copyAll)) ∨
      (st = 2 * p.W + 5 ∧ h = ⟨rankAgent r, arriveEv, .noValue⟩ ∧ k = (fun _ => .trailWait)) ∨
      (st = 2 * p.W + 7 ∧ h = ⟨rankAgent r, waitEv (2 * p.W), .noValue⟩ ∧ k = (fun _ => .done))) := by
  unfold cursorOfStage at heq
  split_ifs at heq with h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 h11
  all_goals try cases heq
  · exact ⟨rfl, Or.inl ⟨h1, by omega, rfl, rfl⟩⟩
  · exact ⟨rfl, Or.inr (Or.inl ⟨h4, rfl, rfl⟩)⟩
  · exact ⟨rfl, Or.inr (Or.inr (Or.inl ⟨h6, rfl, rfl⟩))⟩
  · exact ⟨rfl, Or.inr (Or.inr (Or.inr (Or.inl ⟨h8, rfl, rfl⟩)))⟩
  · exact ⟨rfl, inr2 (inr2 ⟨h10, rfl, rfl⟩)⟩

private theorem cursorOfStage_none_iff {p : Params} {r : Fin p.W} {st : Nat}
    (hle : st ≤ 2 * p.W + 9) : cursorOfStage p r st = none ↔ st = 2 * p.W + 9 := by
  unfold cursorOfStage
  split_ifs with h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 h11
  all_goals (constructor <;> intro h <;> first | exact rfl | (cases h; done) | omega)

private theorem hist_getElem?_append_left {h : History} {o : Occurrence} {i : Nat} {x : Occurrence}
    (hx : h[i]? = some x) : (h ++ [o])[i]? = some x := by
  have hlt := (List.getElem?_eq_some_iff.mp hx).1
  rw [List.getElem?_append_left hlt]; exact hx

private theorem hist_getElem?_append_cases {h : History} {o : Occurrence} {i : Nat} {x : Occurrence}
    (hx : (h ++ [o])[i]? = some x) :
    (i < h.length ∧ h[i]? = some x) ∨ (i = h.length ∧ x = o) := by
  have hlt := (List.getElem?_eq_some_iff.mp hx).1
  rw [List.length_append, List.length_singleton] at hlt
  by_cases hi : i < h.length
  · rw [List.getElem?_append_left hi] at hx
    exact Or.inl ⟨hi, hx⟩
  · have heq : i = h.length := by omega
    subst heq
    rw [List.getElem?_append_right (Nat.le_refl _)] at hx
    simp only [Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hx
    exact Or.inr ⟨rfl, hx.symm⟩

private theorem hist_take_append_left {h : History} {o : Occurrence} {n : Nat}
    (hn : n ≤ h.length) : (h ++ [o]).take n = h.take n :=
  List.take_append_of_le_length hn

private theorem routeDelivered_append {p : Params} {h : History} {o : Occurrence} {s d : Fin p.W}
    (hd : RouteDelivered p h s d) : RouteDelivered p (h ++ [o]) s d := by
  obtain ⟨i, st, hi⟩ := hd
  exact ⟨i, st, hist_getElem?_append_left hi⟩

private theorem routeDelivered_append_nonDeliv {p : Params} {h : History} {o : Occurrence}
    {s d : Fin p.W} (hnd : ∀ a t st, o ≠ .delivered a t st) :
    RouteDelivered p (h ++ [o]) s d ↔ RouteDelivered p h s d := by
  constructor
  · rintro ⟨i, st, hi⟩
    rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, heq⟩
    · exact ⟨i, st, hi'⟩
    · exact False.elim (hnd _ _ _ heq.symm)
  · exact routeDelivered_append

private theorem histArrivals_append_nonBump {h : History} {o : Occurrence} (a : Agent)
    (hnb : ∀ ae, o.event? = some ae → ae.2.bump? ≠ some ⟨barCounter, .add, 1, .shmem .release⟩) :
    histArrivals (h ++ [o]) a = histArrivals h a := by
  rw [histArrivals_append]
  suffices histArrivals [o] a = 0 by omega
  unfold histArrivals
  cases ho : o.event? with
  | none => simp [ho]
  | some ae =>
    have hne := hnb ae ho
    simp [ho, hne]

private theorem histArrivals_append_arrive {W : Nat} {h : History} (r : Fin W) (a : Agent) :
    histArrivals (h ++ [.issued (rankAgent r) ⟨rankAgent r, arriveEv, .noValue⟩]) a =
      histArrivals h a + (if rankAgent r = a then 1 else 0) := by
  rw [histArrivals_append]
  unfold histArrivals
  by_cases h : rankAgent r = a <;> simp [h, Occurrence.event?, arriveEv, Event.bump?]

private theorem inv_initial (p : Params) (reach : ShmemReach) (w : CellWrites) (init : DistState) :
    StateInv p reach init (fun _ => 0) ((launch p reach w).initial init) where
  stageLe _ := by omega
  pcRank r := by
    simp only [Launch.initial, launch_start_rank, Option.map_some, cursorOfStage]
    by_cases hW : 0 < 2 * p.W
    · simp [hW]
    · have h0 : p.W = 0 := by omega
      simp [h0]
  pcOther a ha := by simp [Launch.initial, launch_start_other p reach w ha]
  histShape i x hi := by simp [Launch.initial] at hi
  copyUnique i j r _ hi := by simp [Launch.initial] at hi
  midWaitUnique i j r hi := by simp [Launch.initial] at hi
  delivUnique i j r d s₁ s₂ _ hi := by simp [Launch.initial] at hi
  pendingValid o ho := by simp [Launch.initial] at ho
  pendingStartNodup := by simp [Launch.initial]
  pendingNonemptyNodup o₁ ho₁ := by simp [Launch.initial] at ho₁
  pendingBalance t := by simp [Launch.initial, Machine.trace]
  sentAccounted r d hd := by simp [stageSent] at hd
  midArrivedWitness r hr := by omega
  midWaitedWitness r hr := by omega
  arrivalsCount r := by simp [Launch.initial, histArrivals, stageArrivals]
  barCount := by
    simp only [Launch.initial, Machine.trace, Counter.value, List.filterMap_nil, List.foldl_nil,
      stageArrivals]
    have h0 : ∀ r : Fin p.W, (if 2 * p.W + 6 ≤ 0 then 2 else if 2 * p.W + 2 ≤ 0 then 1 else 0) = 0 :=
      fun _ => by split_ifs <;> omega
    rw [sum_finRange_eq _ (fun _ => 0) h0]
    simp
  rosterOk w' := by
    intro pre x post heq
    cases pre <;> simp [Launch.initial, Machine.trace] at heq
  memRecv s' d' k _ := by
    have hnd : ¬ RouteDelivered p [] s' d' := by rintro ⟨i, st, hi⟩; simp at hi
    simp [Launch.initial, hnd]
  memOut d' s' i _ j _ := by
    have hge : ¬ 2 * p.W + 5 ≤ 0 := by omega
    simp [Launch.initial, hge]
  memFrame q _ _ := rfl

private theorem inv_only_arrive_bumps {p : Params} {reach : ShmemReach} {init : DistState}
    {stage : Fin p.W → Nat} {s : Config PC} (inv : StateInv p reach init stage s) :
    ∀ x ∈ s.toMachine.trace, ∀ b, x.2.bump? = some b → b.counter = barCounter →
      (∃ r : Fin p.W, x.1 = rankAgent r) ∧ b = ⟨barCounter, .add, 1, .shmem .release⟩ := by
  intro x hx b hb hc
  obtain ⟨o, ho, hox⟩ := List.mem_filterMap.mp hx
  obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp ho
  have hi' : s.history[i]? = some s.history[i] := List.getElem?_eq_getElem hi
  rcases inv.histShape i _ hi' with ⟨r, heq⟩ | ⟨r, heq, _, _⟩ | ⟨r, d, heq, _⟩ |
      ⟨r, heq, _⟩ | ⟨r, heq, _⟩ | ⟨r, heq, _⟩ | ⟨r, d, st, _, heq, _, _⟩
  all_goals rw [heq] at hox
  all_goals simp only [Occurrence.event?, Option.some.injEq] at hox
  · cases hox
  · cases hox
  · subst hox; simp [Event.bump?] at hb
  · subst hox; simp [arriveEv, Event.bump?] at hb; subst hb; exact ⟨⟨r, rfl⟩, rfl⟩
  · subst hox; simp [waitEv, Event.bump?] at hb
  · subst hox; simp [waitEv, Event.bump?] at hb
  · subst hox; simp [Event.bump?, Params.putTransfer] at hb; subst hb; simp [barCounter] at hc

private theorem inv_trace_arrivals {p : Params} {reach : ShmemReach} {init : DistState}
    {stage : Fin p.W → Nat} {s : Config PC} (inv : StateInv p reach init stage s) (r : Fin p.W) :
    Trace.arrivals s.toMachine.trace (rankAgent r) barCounter = stageArrivals p.W (stage r) := by
  rw [← histArrivals_eq_trace_arrivals s.toMachine (rankAgent r)
    (fun x hx _ b hb hc => (inv_only_arrive_bumps inv x hx b hb hc).2)]
  exact inv.arrivalsCount r

private theorem inv_mem_send {p : Params} {reach : ShmemReach} {init : DistState}
    {stage : Fin p.W → Nat} {s : Config PC} (inv : StateInv p reach init stage s) (r d : Fin p.W) (k : Nat) :
    s.mem.cell (p.sendCell r d k) = init.cell (p.sendCell r d k) := by
  apply inv.memFrame
  · intro s' d' k' _ heq
    have := congrArg Addr.region heq; simp [Params.sendCell, Params.recvCell, sendAddr, recvAddr] at this
  · intro d' s' i' _ j' _ heq
    have := congrArg Addr.region heq; simp [Params.sendCell, sendAddr, outAddr] at this

private theorem inv_no_pending_when_all_midArrived {p : Params} {reach : ShmemReach}
    {init : DistState} {stage : Fin p.W → Nat} {s : Config PC} (inv : StateInv p reach init stage s)
    (hall : ∀ r : Fin p.W, 2 * p.W + 2 ≤ stage r) : s.pending = [] := by
  cases hp : s.pending with
  | nil => rfl
  | cons o os =>
    obtain ⟨r, _, _, _, _, _, _, _, hle, _⟩ := inv.pendingValid o (by rw [hp]; exact List.mem_cons_self)
    have := hall r
    omega

private theorem inv_not_inFlight_of_pending_nil {p : Params} {reach : ShmemReach}
    {init : DistState} {stage : Fin p.W → Nat} {s : Config PC} (inv : StateInv p reach init stage s)
    (hnil : s.pending = []) (q : Addr) : ¬ InFlight s.toMachine.trace q := by
  rintro ⟨t, hpos, _⟩
  have hbal := inv.pendingBalance t
  rw [hnil] at hbal
  simp only [List.countP_nil, Nat.add_zero] at hbal
  unfold Transfer.pending at hpos
  omega

private theorem inv_hist_take_arrivals_mono {h : History} {n₁ n₂ : Nat} (hle : n₁ ≤ n₂) (a : Agent) :
    histArrivals (h.take n₁) a ≤ histArrivals (h.take n₂) a := by
  have hpre : h.take n₁ <+: h.take n₂ := by
    refine ⟨(h.take n₂).drop n₁, ?_⟩
    have htake : (h.take n₂).take n₁ = h.take n₁ := by
      rw [List.take_take, Nat.min_eq_left hle]
    rw [← htake, List.take_append_drop]
  obtain ⟨rest, hrest⟩ := hpre
  rw [← hrest, histArrivals_append]
  omega

private theorem inv_midArrived_of_all_ge1 {p : Params} {reach : ShmemReach} {init : DistState}
    {stage : Fin p.W → Nat} {s : Config PC} (inv : StateInv p reach init stage s)
    (hsum : p.W ≤ ((List.finRange p.W).map (fun r => stageArrivals p.W (stage r))).sum) :
    ∀ s' : Fin p.W, 2 * p.W + 2 ≤ stage s' := by
  by_cases hex : ∃ r₁ : Fin p.W, 2 * p.W + 6 ≤ stage r₁
  · obtain ⟨r₁, hr₁⟩ := hex
    obtain ⟨jw, hjw, hall⟩ := inv.midWaitedWitness r₁ (by omega)
    intro s'
    obtain ⟨ra, _, _, _, ha2, _⟩ := hall s'
    have hjwle : jw ≤ s.history.length := Nat.le_of_lt (List.getElem?_eq_some_iff.mp hjw).1
    have hle := inv_hist_take_arrivals_mono (h := s.history) hjwle (rankAgent s')
    rw [List.take_length, inv.arrivalsCount s'] at hle
    have h1 : 1 ≤ stageArrivals p.W (stage s') := Nat.le_trans ha2 hle
    unfold stageArrivals at h1
    split_ifs at h1 <;> omega
  · have hle1 : ∀ r : Fin p.W, stageArrivals p.W (stage r) ≤ 1 := by
      intro r
      have hnot : ¬ 2 * p.W + 6 ≤ stage r := fun h => hex ⟨r, h⟩
      simp [stageArrivals, hnot]; split_ifs <;> omega
    intro s'
    have heq := all_eq_of_sum_ge (fun r => stageArrivals p.W (stage r)) hle1 (by simpa using hsum) s'
    unfold stageArrivals at heq
    split_ifs at heq <;> omega

private theorem inv_midArrived_of_midWaited {p : Params} {reach : ShmemReach} {init : DistState}
    {stage : Fin p.W → Nat} {s : Config PC} (inv : StateInv p reach init stage s)
    {r : Fin p.W} (hr : 2 * p.W + 4 ≤ stage r) :
    ∀ s' : Fin p.W, 2 * p.W + 2 ≤ stage s' := by
  obtain ⟨jw, hjw, hall⟩ := inv.midWaitedWitness r hr
  intro s'
  obtain ⟨_, _, _, _, ha2, _⟩ := hall s'
  have hjwle : jw ≤ s.history.length := Nat.le_of_lt (List.getElem?_eq_some_iff.mp hjw).1
  have hle := inv_hist_take_arrivals_mono (h := s.history) hjwle (rankAgent s')
  rw [List.take_length, inv.arrivalsCount s'] at hle
  have h1 : 1 ≤ stageArrivals p.W (stage s') := Nat.le_trans ha2 hle
  unfold stageArrivals at h1
  split_ifs at h1 <;> omega

private theorem mem_trace_of_hist {m : Machine} {i : Nat} {o : Occurrence} {ae : Agent × Event}
    (hi : m.history[i]? = some o) (he : o.event? = some ae) : ae ∈ m.trace := by
  apply List.mem_filterMap.mpr
  exact ⟨o, List.mem_iff_getElem.mpr ⟨i, (List.getElem?_eq_some_iff.mp hi).1, (List.getElem?_eq_some_iff.mp hi).2⟩, he⟩

/-- Potential strictly decreased by every enabled `step`: `2 * ∑ (2*W+9 - stage r) + pending.length`. -/
private def workMeasure (p : Params) (stage : Fin p.W → Nat) (s : Config PC) : Nat :=
  2 * ((List.finRange p.W).map (fun r => 2 * p.W + 9 - stage r)).sum + s.pending.length

private theorem workMeasure_stage_succ {p : Params} {stage : Fin p.W → Nat} {s u : Config PC}
    {r : Fin p.W} (hrlt : stage r < 2 * p.W + 9) (hp : u.pending.length ≤ s.pending.length + 1) :
    workMeasure p (Function.update stage r (stage r + 1)) u < workMeasure p stage s := by
  unfold workMeasure
  have hfn : (fun r' => 2 * p.W + 9 - Function.update stage r (stage r + 1) r') =
      Function.update (fun r' => 2 * p.W + 9 - stage r') r (2 * p.W + 9 - (stage r + 1)) := by
    funext r'
    by_cases h : r' = r
    · subst h; simp
    · simp [h]
  rw [hfn]
  have hupd := sum_finRange_update (fun r' => 2 * p.W + 9 - stage r') r (2 * p.W + 9 - (stage r + 1))
  omega

/-! ## Step preservation of `StateInv` (plus strict decrease of `workMeasure`) -/

set_option maxHeartbeats 1500000 in
private theorem inv_step {p : Params} (cap : p.FitsCapacity) (width : 0 < p.H)
    {reach : ShmemReach} {w : CellWrites} {init : DistState}
    {stage : Fin p.W → Nat} {s u : Config PC} {c : Choice}
    (inv : StateInv p reach init stage s) (st : step (launch p reach w) s c u) :
    ∃ stage', StateInv p reach init stage' u ∧ workMeasure p stage' u < workMeasure p stage s := by
  cases st with
  | @segment a pc seg mem atPC code owner access success =>
    have hmem : a ∈ participants p.W := by
      by_contra hnot
      rw [inv.pcOther a hnot] at atPC; cases atPC
    obtain ⟨r, rfl⟩ := mem_participants_iff.mp hmem
    rw [inv.pcRank r] at atPC
    have hprog := launch_program_rank p reach w r
    rw [hprog] at code
    have hcases := cursorOfStage_ready_cases atPC
    have hrlt : stage r < 2 * p.W + 9 := by
      rcases hcases with ⟨h1, _, _⟩ | ⟨h1, _⟩ | ⟨h1, _⟩ | ⟨h1, _⟩ | ⟨h1, _⟩ | ⟨h1, _⟩ <;> omega
    by_cases hcopy : stage r = 2 * p.W + 4
    · -- `copyAll` step: executes `copyAllSeg r "output"`, stage advances by 1 (`2*W+4 -> 2*W+5`).
      have hpc : pc = .copyAll := by
        rcases hcases with ⟨h1, _, _⟩ | ⟨h1, _⟩ | ⟨h1, _⟩ | ⟨_, rfl⟩ | ⟨h1, _⟩ | ⟨h1, _⟩ <;> try omega
        rfl
      subst hpc
      have hseg : seg = p.copyAllSeg r "output" := code
      subst hseg
      simp only [Params.copyAllSeg, Option.some.injEq] at success
      subst success
      have hcur_next : ((launch p reach w).program (rankAgent r)).next .copyAll s.mem =
          .emitGroup ⟨rankAgent r, arriveEv, .noValue⟩ [] (fun _ => .trailWait) := by
        rw [hprog]; rfl
      obtain ⟨jw, hjw, hjwAll⟩ := inv.midWaitedWitness r (by omega)
      have hjwlt : jw < s.history.length := (List.getElem?_eq_some_iff.mp hjw).1
      have htr : ({ s with
                    mem := p.copyAllState r "output" s.mem,
                    history := s.history ++ [.segment (rankAgent r) (p.copyAllReads r) (p.copyAllWrites r "output")],
                    pc := Function.update s.pc (rankAgent r) (((launch p reach w).program (rankAgent r)).next .copyAll s.mem).cursor } : Config PC).toMachine.trace =
          s.toMachine.trace := by
        simp [Machine.trace, List.filterMap_append, Occurrence.event?]
      have hsucc : stage r + 1 = 2 * p.W + 5 := by omega
      refine ⟨Function.update stage r (stage r + 1), ?_, workMeasure_stage_succ hrlt (by simp)⟩
      refine
        { stageLe := fun r' => by
            by_cases h : r' = r <;> [subst h; skip]
            · rw [Function.update_self]; omega
            · rw [Function.update_of_ne h]; exact inv.stageLe r'
          pcRank := fun r' => by
            dsimp only
            by_cases h : r' = r
            · subst h
              rw [Function.update_self, Function.update_self, hcur_next, hsucc]
              simp only [Next.cursor, cursorOfStage]
              have h1 : ¬ 2 * p.W + 5 < 2 * p.W := by omega
              simp [h1]
            · have hneA : rankAgent r' ≠ rankAgent r := fun heq => h (rankAgent_inj heq)
              rw [Function.update_of_ne hneA, Function.update_of_ne h]
              exact inv.pcRank r'
          pcOther := fun b hb => by
            dsimp only
            have hneA : b ≠ rankAgent r := fun heq => hb (heq ▸ mem_participants_iff.mpr ⟨r, rfl⟩)
            rw [Function.update_of_ne hneA]
            exact inv.pcOther b hb
          histShape := fun i x hi => by
            rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨rfl, rfl⟩
            · rcases inv.histShape i x hi' with h1 | ⟨r', hx, hst, jw', hjw', hget⟩ |
                ⟨r', d', hx, hst⟩ | ⟨r', hx, hst⟩ | ⟨r', hx, hst⟩ | ⟨r', hx, hst⟩ |
                ⟨r', d', st', hst', hx, hsd, hget⟩
              · exact Or.inl h1
              · refine Or.inr (Or.inl ⟨r', hx, ?_, jw', hjw', hist_getElem?_append_left hget⟩)
                by_cases h : r' = r <;> [subst h; skip] <;> [rw [Function.update_self]; rw [Function.update_of_ne h]] <;> omega
              · refine Or.inr (Or.inr (Or.inl ⟨r', d', hx, ?_⟩))
                by_cases h : r' = r
                · subst h; rw [Function.update_self, hsucc]; simp only [stageSent] at hst ⊢; omega
                · rw [Function.update_of_ne h]; exact hst
              · refine Or.inr (Or.inr (Or.inr (Or.inl ⟨r', hx, ?_⟩)))
                by_cases h : r' = r
                · subst h; rw [Function.update_self, hsucc]; simp [stageArrivals]
                · rw [Function.update_of_ne h]; exact hst
              · refine inr2 (inr2 (Or.inl ⟨r', hx, ?_⟩))
                by_cases h : r' = r <;> [subst h; skip] <;> [rw [Function.update_self]; rw [Function.update_of_ne h]] <;> omega
              · refine Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r', hx, ?_⟩)))))
                by_cases h : r' = r <;> [subst h; skip] <;> [rw [Function.update_self]; rw [Function.update_of_ne h]] <;> omega
              · refine Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨r', d', st', hst', hx, ?_, hist_getElem?_append_left hget⟩)))))
                by_cases h : r' = r
                · subst h; rw [Function.update_self, hsucc]; simp only [stageSent] at hsd ⊢; omega
                · rw [Function.update_of_ne h]; exact hsd
            · refine Or.inr (Or.inl ⟨r, rfl, ?_, jw, hjwlt, hist_getElem?_append_left hjw⟩)
              rw [Function.update_self, hsucc]
          copyUnique := fun i j r' hneW hi hj => by
            rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨rfl, heqI⟩
            · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨rfl, heqJ⟩
              · exact inv.copyUnique i j r' hneW hi' hj'
              · have hrEq : r' = r := rankAgent_inj (Occurrence.segment.inj heqJ).1
                subst hrEq
                rcases inv.histShape i _ hi' with ⟨_, hbad⟩ | ⟨_, hbad, hst, _⟩ | ⟨_, _, hbad, _⟩ |
                  ⟨_, hbad, _⟩ | ⟨_, hbad, _⟩ | ⟨_, hbad, _⟩ | ⟨_, _, _, _, hbad, _, _⟩
                all_goals try cases hbad
                · obtain ⟨q, hq⟩ := hneW
                  have hW0 := (Occurrence.segment.inj hbad).2.2
                  rw [hW0] at hq; cases hq
                · have hrEq2 := rankAgent_inj (Occurrence.segment.inj hbad).1
                  subst hrEq2; omega
            · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨rfl, _⟩
              · have hrEq : r' = r := rankAgent_inj (Occurrence.segment.inj heqI).1
                subst hrEq
                rcases inv.histShape j _ hj' with ⟨_, hbad⟩ | ⟨_, hbad, hst, _⟩ | ⟨_, _, hbad, _⟩ |
                  ⟨_, hbad, _⟩ | ⟨_, hbad, _⟩ | ⟨_, hbad, _⟩ | ⟨_, _, _, _, hbad, _, _⟩
                all_goals try cases hbad
                · obtain ⟨q, hq⟩ := hneW
                  have hW0 := (Occurrence.segment.inj hbad).2.2
                  rw [hW0] at hq; cases hq
                · have hrEq2 := rankAgent_inj (Occurrence.segment.inj hbad).1
                  subst hrEq2; omega
              · rfl
          midWaitUnique := fun i j r' hi hj => by
            rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
            · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
              · exact inv.midWaitUnique i j r' hi' hj'
              · cases hbad
            · cases hbad
          delivUnique := fun i j r' d' s₁ s₂ hpos hi hj => by
            rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
            · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
              · exact inv.delivUnique i j r' d' s₁ s₂ hpos hi' hj'
              · cases hbad
            · cases hbad
          pendingValid := fun o ho => by
            obtain ⟨r', d', h1, h2, h3, h4, h5, h6, h7, h8⟩ := inv.pendingValid o ho
            have hne : r' ≠ r := fun heq => by subst heq; omega
            refine ⟨r', d', h1, h2, h3, by simp; omega, hist_getElem?_append_left h5, ?_, ?_, ?_⟩
            · rw [Function.update_of_ne hne]; exact h6
            · rw [Function.update_of_ne hne]; exact h7
            · intro hpos; rw [routeDelivered_append_nonDeliv (fun _ _ _ h => by cases h)]; exact h8 hpos
          pendingStartNodup := inv.pendingStartNodup
          pendingNonemptyNodup := inv.pendingNonemptyNodup
          pendingBalance := fun t => by
            rw [trace_of_history_append _ s _ rfl]; simp [Occurrence.event?, inv.pendingBalance t]
          sentAccounted := fun r' d' hd' => by
            have hlt : d'.val < stageSent p.W (stage r') := by
              by_cases h : r' = r
              · subst h; rw [Function.update_self, hsucc] at hd'; simp only [stageSent] at hd' ⊢; omega
              · rw [Function.update_of_ne h] at hd'; exact hd'
            rcases inv.sentAccounted r' d' hlt with h1 | h2
            · exact Or.inl h1
            · exact Or.inr (routeDelivered_append h2)
          midArrivedWitness := fun r' hr' => by
            have hr'' : 2 * p.W + 2 ≤ stage r' := by
              by_cases h : r' = r
              · subst h; omega
              · rw [Function.update_of_ne h] at hr'; exact hr'
            obtain ⟨ra, hra, harr, hdels⟩ := inv.midArrivedWitness r' hr''
            have hralt : ra < s.history.length := (List.getElem?_eq_some_iff.mp hra).1
            refine ⟨ra, hist_getElem?_append_left hra, ?_, fun d' => ?_⟩
            · rw [hist_take_append_left (by omega)]; exact harr
            · obtain ⟨idel, st', h1, h2, h3, h4⟩ := hdels d'
              exact ⟨idel, st', h1, h2, hist_getElem?_append_left h3, hist_getElem?_append_left h4⟩
          midWaitedWitness := fun r' hr' => by
            have hr'' : 2 * p.W + 4 ≤ stage r' := by
              by_cases h : r' = r
              · subst h; omega
              · rw [Function.update_of_ne h] at hr'; exact hr'
            obtain ⟨jw', hjw', hall⟩ := inv.midWaitedWitness r' hr''
            have hjwlt' : jw' < s.history.length := (List.getElem?_eq_some_iff.mp hjw').1
            refine ⟨jw', hist_getElem?_append_left hjw', fun s' => ?_⟩
            obtain ⟨ra, hraj, hra, ha1, ha2, hdels⟩ := hall s'
            refine ⟨ra, hraj, hist_getElem?_append_left hra, ?_, ?_, fun d' => ?_⟩
            · rw [hist_take_append_left (by omega)]; exact ha1
            · rw [hist_take_append_left (by omega)]; exact ha2
            · obtain ⟨idel, st', h1, h2, h3, h4⟩ := hdels d'
              exact ⟨idel, st', h1, h2, hist_getElem?_append_left h3, hist_getElem?_append_left h4⟩
          arrivalsCount := fun r' => by
            rw [histArrivals_append_nonBump _ (fun _ h => by simp [Occurrence.event?] at h)]
            rw [inv.arrivalsCount r']
            by_cases h : r' = r
            · subst h; rw [Function.update_self, hsucc]; simp [stageArrivals, hcopy]
            · rw [Function.update_of_ne h]
          barCount := by
            rw [trace_of_history_append _ s _ rfl]; simp only [Occurrence.event?, Option.toList_none, List.append_nil, inv.barCount]
            apply sum_finRange_eq; intro r'
            by_cases h : r' = r
            · subst h; rw [Function.update_self, hsucc]; simp [stageArrivals, hcopy]
            · rw [Function.update_of_ne h]
          rosterOk := fun w' => by
            rw [trace_of_history_append _ s _ rfl]; simp only [Occurrence.event?, Option.toList_none, List.append_nil]
            exact inv.rosterOk w'
          memRecv := fun s' d' k hk => by
            rw [routeDelivered_append_nonDeliv (fun _ _ _ h => by cases h)]
            have hnot : p.recvCell s' d' k ∉ p.copyAllWrites r "output" := by
              rintro ⟨_, _, _, _, _, heq⟩
              have := congrArg Addr.region heq; simp [Params.recvCell, recvAddr, regAddr] at this
            rw [p.copyAllState_cell_frame width r plainRegion_output s.mem hnot]
            exact inv.memRecv s' d' k hk
          memOut := fun d' s' i hi j hj => by
            by_cases hd : d' = r
            · subst hd
              rw [Function.update_self, hsucc, if_pos (Nat.le_refl _)]
              have hhit := p.copyAllState_cell_hit width d' plainRegion_output s.mem s' i hi j hj
              change (p.copyAllState d' "output" s.mem).cell
                (outAddr d' ((p.recvOffset d' s' + i) * p.H + j)) = _ at hhit
              rw [hhit]
              have hk : i * p.H + j < p.count s' d' * p.H :=
                lt_of_lt_of_le (show i * p.H + j < (i + 1) * p.H by rw [Nat.succ_mul]; omega)
                  (Nat.mul_le_mul_right p.H hi)
              have hcellEq : recvAddr d' ((s'.val * p.M + i) * p.H + j) =
                  p.recvCell s' d' (i * p.H + j) := by
                simp only [Params.recvCell, recvAddr]
                congr 1; rw [Nat.add_mul, Nat.add_assoc]
              rw [hcellEq, inv.memRecv s' d' (i * p.H + j) hk]
              obtain ⟨ra, _, _, _, _, hdels⟩ := hjwAll s'
              obtain ⟨idel, st', _, _, _, hdel⟩ := hdels d'
              have hdel' : RouteDelivered p s.history s' d' := ⟨idel, st', hdel⟩
              rw [if_pos hdel']
            · rw [Function.update_of_ne hd]
              have hnot : outAddr d' ((p.recvOffset d' s' + i) * p.H + j) ∉ p.copyAllWrites r "output" := by
                rintro ⟨_, _, _, _, _, heq⟩
                have := Space.global.inj (congrArg Addr.space heq)
                exact hd (Fin.ext this)
              rw [p.copyAllState_cell_frame width r plainRegion_output s.mem hnot]
              exact inv.memOut d' s' i hi j hj
          memFrame := fun q hnr hno => by
            have hnot : q ∉ p.copyAllWrites r "output" := by
              rintro ⟨s', i', hi', j', hj', rfl⟩
              exact hno r s' i' hi' j' hj' rfl
            rw [p.copyAllState_cell_frame width r plainRegion_output s.mem hnot]
            exact inv.memFrame q hnr hno }
    · -- Idle segment stages: `seg = idleSeg (rankAgent r)`, `mem` unchanged, stage advances by 1.
      have hseg : seg = idleSeg (rankAgent r) := by
        rcases hcases with ⟨_, _, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨h4, _⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩
        · exact code
        · exact code
        · exact code
        · exact absurd h4 hcopy
        · exact code
        · exact code
      subst hseg
      simp only [idleSeg, Option.some.injEq] at success
      subst success
      have hpcNext : (((launch p reach w).program (rankAgent r)).next pc s.mem).cursor =
          cursorOfStage p r (stage r + 1) := by
        rw [hprog]
        rcases hcases with ⟨hlt, heven, rfl⟩ | ⟨h2w, rfl⟩ | ⟨h2w2, rfl⟩ | ⟨h4, _⟩ | ⟨h2w6, rfl⟩ | ⟨h2w8, rfl⟩
        · have hdlt : stage r / 2 < p.W := by omega
          have hlt' : stage r + 1 < 2 * p.W := by omega
          have hodd : (stage r + 1) % 2 ≠ 0 := by omega
          have hdiv : (stage r + 1) / 2 = stage r / 2 := by omega
          simp only [rankProgram, hdlt, ↓reduceDIte, Next.cursor, cursorOfStage, hlt', hodd,
            ↓reduceIte, hdiv]
        · rw [h2w]
          have h1 : ¬ 2 * p.W + 1 < 2 * p.W := by omega
          simp [rankProgram, Next.cursor, cursorOfStage, h1]
        · rw [h2w2]
          unfold rankProgram Next.cursor cursorOfStage
          split_ifs <;> first | rfl | omega
        · exact absurd h4 hcopy
        · rw [h2w6]
          unfold rankProgram Next.cursor cursorOfStage
          split_ifs <;> first | rfl | omega
        · rw [h2w8]
          unfold rankProgram Next.cursor cursorOfStage
          split_ifs <;> first | rfl | omega
      have hstage_le : stage r + 1 ≤ 2 * p.W + 9 := by omega
      have hsent_eq : stageSent p.W (stage r + 1) = stageSent p.W (stage r) := by
        rcases hcases with ⟨hlt, heven, _⟩ | ⟨h1, _⟩ | ⟨h1, _⟩ | ⟨h4, _⟩ | ⟨h1, _⟩ | ⟨h1, _⟩ <;>
          simp [stageSent] <;> omega
      have harr_eq : stageArrivals p.W (stage r + 1) = stageArrivals p.W (stage r) := by
        rcases hcases with ⟨hlt, _, _⟩ | ⟨h1, _⟩ | ⟨h1, _⟩ | ⟨h4, _⟩ | ⟨h1, _⟩ | ⟨h1, _⟩ <;>
          (unfold stageArrivals; split_ifs <;> omega)
      have hge5_iff : (2 * p.W + 5 ≤ stage r + 1) ↔ (2 * p.W + 5 ≤ stage r) := by
        rcases hcases with ⟨hlt, _, _⟩ | ⟨h1, _⟩ | ⟨h1, _⟩ | ⟨h4, _⟩ | ⟨h1, _⟩ | ⟨h1, _⟩ <;> omega
      have hge4_iff : (2 * p.W + 4 ≤ stage r + 1) ↔ (2 * p.W + 4 ≤ stage r) := by
        rcases hcases with ⟨hlt, _, _⟩ | ⟨h1, _⟩ | ⟨h1, _⟩ | ⟨h4, _⟩ | ⟨h1, _⟩ | ⟨h1, _⟩ <;> omega
      have hge2_iff : (2 * p.W + 2 ≤ stage r + 1) ↔ (2 * p.W + 2 ≤ stage r) := by
        rcases hcases with ⟨hlt, _, _⟩ | ⟨h1, _⟩ | ⟨h1, _⟩ | ⟨h4, _⟩ | ⟨h1, _⟩ | ⟨h1, _⟩ <;> omega
      have hle2w1 : stage r ≤ 2 * p.W + 1 → stage r + 1 ≤ 2 * p.W + 1 := by
        rcases hcases with ⟨hlt, _, _⟩ | ⟨h1, _⟩ | ⟨h1, _⟩ | ⟨h4, _⟩ | ⟨h1, _⟩ | ⟨h1, _⟩ <;> omega
      have htr : ({ s with
                    history := s.history ++ [.segment (rankAgent r) ∅ ∅],
                    pc := Function.update s.pc (rankAgent r) (((launch p reach w).program (rankAgent r)).next pc s.mem).cursor } : Config PC).toMachine.trace =
          s.toMachine.trace := by
        simp [Machine.trace, List.filterMap_append, Occurrence.event?]
      refine ⟨Function.update stage r (stage r + 1), ?_, workMeasure_stage_succ hrlt (by simp)⟩
      refine
        { stageLe := fun r' => by
            by_cases h : r' = r <;> [subst h; skip]
            · rw [Function.update_self]; exact hstage_le
            · rw [Function.update_of_ne h]; exact inv.stageLe r'
          pcRank := fun r' => by
            dsimp only
            by_cases h : r' = r
            · subst h; rw [Function.update_self, Function.update_self]; exact hpcNext
            · have hneA : rankAgent r' ≠ rankAgent r := fun heq => h (rankAgent_inj heq)
              rw [Function.update_of_ne hneA, Function.update_of_ne h]; exact inv.pcRank r'
          pcOther := fun b hb => by
            dsimp only
            have hneA : b ≠ rankAgent r := fun heq => hb (heq ▸ mem_participants_iff.mpr ⟨r, rfl⟩)
            rw [Function.update_of_ne hneA]; exact inv.pcOther b hb
          histShape := fun i x hi => by
            rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨rfl, rfl⟩
            · rcases inv.histShape i x hi' with h1 | ⟨r', hx, hst, jw', hjw', hget⟩ |
                ⟨r', d', hx, hst⟩ | ⟨r', hx, hst⟩ | ⟨r', hx, hst⟩ | ⟨r', hx, hst⟩ |
                ⟨r', d', st', hst', hx, hsd, hget⟩
              · exact Or.inl h1
              · refine Or.inr (Or.inl ⟨r', hx, ?_, jw', hjw', hist_getElem?_append_left hget⟩)
                by_cases h : r' = r <;> [subst h; skip] <;> [rw [Function.update_self]; rw [Function.update_of_ne h]] <;> omega
              · refine Or.inr (Or.inr (Or.inl ⟨r', d', hx, ?_⟩))
                by_cases h : r' = r <;> [subst h; skip] <;> [rw [Function.update_self, hsent_eq]; rw [Function.update_of_ne h]] <;> exact hst
              · refine Or.inr (Or.inr (Or.inr (Or.inl ⟨r', hx, ?_⟩)))
                by_cases h : r' = r <;> [subst h; skip] <;> [rw [Function.update_self, harr_eq]; rw [Function.update_of_ne h]] <;> exact hst
              · refine inr2 (inr2 (Or.inl ⟨r', hx, ?_⟩))
                by_cases h : r' = r <;> [subst h; skip] <;> [rw [Function.update_self]; rw [Function.update_of_ne h]] <;> omega
              · refine Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r', hx, ?_⟩)))))
                by_cases h : r' = r <;> [subst h; skip] <;> [rw [Function.update_self]; rw [Function.update_of_ne h]] <;> omega
              · refine Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨r', d', st', hst', hx, ?_, hist_getElem?_append_left hget⟩)))))
                by_cases h : r' = r <;> [subst h; skip] <;> [rw [Function.update_self, hsent_eq]; rw [Function.update_of_ne h]] <;> exact hsd
            · exact Or.inl ⟨r, rfl⟩
          copyUnique := fun i j r' hneW hi hj => by
            rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, heqI⟩
            · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, heqJ⟩
              · exact inv.copyUnique i j r' hneW hi' hj'
              · obtain ⟨q, hq⟩ := hneW
                have hW0 := (Occurrence.segment.inj heqJ).2.2
                rw [hW0] at hq; cases hq
            · obtain ⟨q, hq⟩ := hneW
              have hW0 := (Occurrence.segment.inj heqI).2.2
              rw [hW0] at hq; cases hq
          midWaitUnique := fun i j r' hi hj => by
            rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
            · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
              · exact inv.midWaitUnique i j r' hi' hj'
              · cases hbad
            · cases hbad
          delivUnique := fun i j r' d' s₁ s₂ hpos hi hj => by
            rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
            · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
              · exact inv.delivUnique i j r' d' s₁ s₂ hpos hi' hj'
              · cases hbad
            · cases hbad
          pendingValid := fun o ho => by
            obtain ⟨r', d', h1, h2, h3, h4, h5, h6, h7, h8⟩ := inv.pendingValid o ho
            refine ⟨r', d', h1, h2, h3, by simp; omega, hist_getElem?_append_left h5, ?_, ?_, ?_⟩
            · by_cases h : r' = r <;> [subst h; skip] <;> [rw [Function.update_self, hsent_eq]; rw [Function.update_of_ne h]] <;> exact h6
            · by_cases h : r' = r
              · subst h; rw [Function.update_self]; exact hle2w1 h7
              · rw [Function.update_of_ne h]; exact h7
            · intro hpos; rw [routeDelivered_append_nonDeliv (fun _ _ _ h => by cases h)]; exact h8 hpos
          pendingStartNodup := inv.pendingStartNodup
          pendingNonemptyNodup := inv.pendingNonemptyNodup
          pendingBalance := fun t => by
            rw [trace_of_history_append _ s _ rfl]; simp [Occurrence.event?, inv.pendingBalance t]
          sentAccounted := fun r' d' hd' => by
            have hlt : d'.val < stageSent p.W (stage r') := by
              by_cases h : r' = r <;> [subst h; skip]
              · rw [Function.update_self, hsent_eq] at hd'; exact hd'
              · rw [Function.update_of_ne h] at hd'; exact hd'
            rcases inv.sentAccounted r' d' hlt with h1 | h2
            · exact Or.inl h1
            · exact Or.inr (routeDelivered_append h2)
          midArrivedWitness := fun r' hr' => by
            have hr'' : 2 * p.W + 2 ≤ stage r' := by
              by_cases h : r' = r
              · subst h; rw [Function.update_self] at hr'; exact hge2_iff.mp hr'
              · rw [Function.update_of_ne h] at hr'; exact hr'
            obtain ⟨ra, hra, harr, hdels⟩ := inv.midArrivedWitness r' hr''
            have hralt : ra < s.history.length := (List.getElem?_eq_some_iff.mp hra).1
            refine ⟨ra, hist_getElem?_append_left hra, ?_, fun d' => ?_⟩
            · rw [hist_take_append_left (by omega)]; exact harr
            · obtain ⟨idel, st', h1, h2, h3, h4⟩ := hdels d'
              exact ⟨idel, st', h1, h2, hist_getElem?_append_left h3, hist_getElem?_append_left h4⟩
          midWaitedWitness := fun r' hr' => by
            have hr'' : 2 * p.W + 4 ≤ stage r' := by
              by_cases h : r' = r
              · subst h; rw [Function.update_self] at hr'; exact hge4_iff.mp hr'
              · rw [Function.update_of_ne h] at hr'; exact hr'
            obtain ⟨jw', hjw', hall⟩ := inv.midWaitedWitness r' hr''
            have hjwlt' : jw' < s.history.length := (List.getElem?_eq_some_iff.mp hjw').1
            refine ⟨jw', hist_getElem?_append_left hjw', fun s' => ?_⟩
            obtain ⟨ra, hraj, hra, ha1, ha2, hdels⟩ := hall s'
            refine ⟨ra, hraj, hist_getElem?_append_left hra, ?_, ?_, fun d' => ?_⟩
            · rw [hist_take_append_left (by omega)]; exact ha1
            · rw [hist_take_append_left (by omega)]; exact ha2
            · obtain ⟨idel, st', h1, h2, h3, h4⟩ := hdels d'
              exact ⟨idel, st', h1, h2, hist_getElem?_append_left h3, hist_getElem?_append_left h4⟩
          arrivalsCount := fun r' => by
            rw [histArrivals_append_nonBump _ (fun _ h => by simp [Occurrence.event?] at h)]
            rw [inv.arrivalsCount r']
            by_cases h : r' = r <;> [subst h; skip] <;> [rw [Function.update_self, harr_eq]; rw [Function.update_of_ne h]]
          barCount := by
            rw [trace_of_history_append _ s _ rfl]; simp only [Occurrence.event?, Option.toList_none, List.append_nil, inv.barCount]
            apply sum_finRange_eq; intro r'
            by_cases h : r' = r <;> [subst h; skip] <;> [rw [Function.update_self, harr_eq]; rw [Function.update_of_ne h]]
          rosterOk := fun w' => by
            rw [trace_of_history_append _ s _ rfl]; simp only [Occurrence.event?, Option.toList_none, List.append_nil]
            exact inv.rosterOk w'
          memRecv := fun s' d' k hk => by
            rw [routeDelivered_append_nonDeliv (fun _ _ _ h => by cases h)]
            exact inv.memRecv s' d' k hk
          memOut := fun d' s' i hi j hj => by
            rw [inv.memOut d' s' i hi j hj]
            by_cases h : d' = r <;> [subst h; skip] <;> [rw [Function.update_self, if_congr hge5_iff rfl rfl]; rw [Function.update_of_ne h]]
          memFrame := inv.memFrame }
  | @fire a h t k final values atPC owned events =>
    have hmem : a ∈ participants p.W := by
      by_contra hnot
      rw [inv.pcOther a hnot] at atPC; cases atPC
    obtain ⟨r, rfl⟩ := mem_participants_iff.mp hmem
    rw [inv.pcRank r] at atPC
    obtain ⟨rfl, hcases⟩ := cursorOfStage_waiting_cases atPC
    cases events with
    | cons _ _ hordered hfire hrest =>
    cases hrest
    have hrlt : stage r < 2 * p.W + 9 := by
      rcases hcases with ⟨h1, _, _, _⟩ | ⟨h1, _, _⟩ | ⟨h1, _, _⟩ | ⟨h1, _, _⟩ | ⟨h1, _, _⟩ <;> omega
    rcases hcases with ⟨hlt, hodd, rfl, rfl⟩ | ⟨h2w1, rfl, rfl⟩ | ⟨h2w3, rfl, rfl⟩ |
        ⟨h2w5, rfl, rfl⟩ | ⟨h2w7, rfl, rfl⟩
    · -- Case 2a: `.initiate (p.putTransfer r d₀)`
      cases hfire with
      | initiate =>
      let d₀ : Fin p.W := ⟨stage r / 2, by omega⟩
      let o₀ : Outstanding := ⟨rankAgent r, p.putTransfer r d₀, s.history.length, none⟩
      have hsent_old : stageSent p.W (stage r) = d₀.val := by simp [stageSent, d₀]; omega
      have hsent_new : stageSent p.W (stage r + 1) = d₀.val + 1 := by simp [stageSent, d₀]; omega
      have harr_eq : stageArrivals p.W (stage r + 1) = stageArrivals p.W (stage r) := by
        unfold stageArrivals; split_ifs <;> omega
      have hnot_deliv : 0 < p.count r d₀ → ¬ RouteDelivered p s.history r d₀ := by
        intro hpos ⟨i, st', hi⟩
        rcases inv.histShape i _ hi with ⟨_, hbad⟩ | ⟨_, hbad, _⟩ | ⟨_, _, hbad, _⟩ |
          ⟨_, hbad, _⟩ | ⟨_, hbad, _⟩ | ⟨_, hbad, _⟩ | ⟨r', d', _, _, hbad, hlt', _⟩
        all_goals try cases hbad
        obtain ⟨hrEq, htrEq, _⟩ := Occurrence.delivered.inj hbad
        have hrEq' : r' = r := rankAgent_inj hrEq.symm
        subst hrEq'
        have hdEq := (putTransfer_inj_nonempty width hpos htrEq).2
        subst hdEq; omega
      have hnot_pend : 0 < p.count r d₀ →
          ∀ o ∈ s.pending, ¬ (o.owner = rankAgent r ∧ o.transfer = p.putTransfer r d₀) := by
        intro hpos o ho ⟨hown, htr⟩
        obtain ⟨r', d', h1, h2, _, _, _, hlt', _, _⟩ := inv.pendingValid o ho
        have hrEq : r' = r := rankAgent_inj (h1.symm.trans hown)
        subst hrEq
        have hdEq := (putTransfer_inj_nonempty width hpos (h2.symm.trans htr).symm).2
        subst hdEq; omega
      have hpcNext : some (.ready (.send (stage r / 2 + 1))) =
          cursorOfStage p r (stage r + 1) := by
        unfold cursorOfStage
        by_cases hlt' : stage r + 1 < 2 * p.W
        · have hev : (stage r + 1) % 2 = 0 := by omega
          have hdiv : (stage r + 1) / 2 = stage r / 2 + 1 := by omega
          simp [hlt', hev, hdiv]
        · have heq2w : stage r + 1 = 2 * p.W := by omega
          have hdiv : stage r / 2 + 1 = p.W := by omega
          simp [heq2w, hdiv]
      have htr : ({ mem := s.mem,
                    history := s.history ++ [.issued (rankAgent r) ⟨rankAgent r, .initiate (p.putTransfer r d₀), .noValue⟩],
                    pending := o₀ :: s.pending,
                    pc := Function.update s.pc (rankAgent r) (some (.ready (.send (stage r / 2 + 1)))) } : Config PC).toMachine.trace =
          s.toMachine.trace ++ [(rankAgent r, .initiate (p.putTransfer r d₀))] := by
        simp [Machine.trace, List.filterMap_append, Occurrence.event?]
      refine ⟨Function.update stage r (stage r + 1), ?_, workMeasure_stage_succ hrlt (by simp)⟩
      refine
        { stageLe := fun r' => by
            by_cases h : r' = r <;> [subst h; skip] <;> [rw [Function.update_self]; rw [Function.update_of_ne h]]
            · omega
            · exact inv.stageLe r'
          pcRank := fun r' => by
            dsimp only
            by_cases h : r' = r
            · subst h; rw [Function.update_self, Function.update_self]; exact hpcNext
            · have hneA : rankAgent r' ≠ rankAgent r := fun heq => h (rankAgent_inj heq)
              rw [Function.update_of_ne hneA, Function.update_of_ne h]; exact inv.pcRank r'
          pcOther := fun b hb => by
            dsimp only
            have hneA : b ≠ rankAgent r := fun heq => hb (heq ▸ mem_participants_iff.mpr ⟨r, rfl⟩)
            rw [Function.update_of_ne hneA]; exact inv.pcOther b hb
          histShape := fun i x hi => by
            rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨rfl, rfl⟩
            · rcases inv.histShape i x hi' with h1 | ⟨r', hx, hst, jw', hjw', hget⟩ |
                ⟨r', d', hx, hst⟩ | ⟨r', hx, hst⟩ | ⟨r', hx, hst⟩ | ⟨r', hx, hst⟩ |
                ⟨r', d', st', hst', hx, hsd, hget⟩
              · exact Or.inl h1
              · refine Or.inr (Or.inl ⟨r', hx, ?_, jw', hjw', hist_getElem?_append_left hget⟩)
                by_cases h : r' = r <;> [subst h; skip] <;> [rw [Function.update_self]; rw [Function.update_of_ne h]] <;> omega
              · refine Or.inr (Or.inr (Or.inl ⟨r', d', hx, ?_⟩))
                by_cases h : r' = r
                · subst h; rw [Function.update_self, hsent_new]; omega
                · rw [Function.update_of_ne h]; exact hst
              · refine Or.inr (Or.inr (Or.inr (Or.inl ⟨r', hx, ?_⟩)))
                by_cases h : r' = r <;> [subst h; skip] <;> [rw [Function.update_self, harr_eq]; rw [Function.update_of_ne h]] <;> exact hst
              · refine inr2 (inr2 (Or.inl ⟨r', hx, ?_⟩))
                by_cases h : r' = r <;> [subst h; skip] <;> [rw [Function.update_self]; rw [Function.update_of_ne h]] <;> omega
              · refine Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r', hx, ?_⟩)))))
                by_cases h : r' = r <;> [subst h; skip] <;> [rw [Function.update_self]; rw [Function.update_of_ne h]] <;> omega
              · refine Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨r', d', st', hst', hx, ?_, hist_getElem?_append_left hget⟩)))))
                by_cases h : r' = r
                · subst h; rw [Function.update_self, hsent_new]; omega
                · rw [Function.update_of_ne h]; exact hsd
            · refine Or.inr (Or.inr (Or.inl ⟨r, d₀, rfl, ?_⟩))
              rw [Function.update_self, hsent_new]; omega
          copyUnique := fun i j r' hneW hi hj => by
            rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
            · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
              · exact inv.copyUnique i j r' hneW hi' hj'
              · cases hbad
            · cases hbad
          midWaitUnique := fun i j r' hi hj => by
            rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
            · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
              · exact inv.midWaitUnique i j r' hi' hj'
              · have := congrArg Emission.event (Occurrence.issued.inj hbad).2; cases this
            · have := congrArg Emission.event (Occurrence.issued.inj hbad).2; cases this
          delivUnique := fun i j r' d' s₁ s₂ hpos hi hj => by
            rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
            · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
              · exact inv.delivUnique i j r' d' s₁ s₂ hpos hi' hj'
              · cases hbad
            · cases hbad
          pendingValid := fun o ho => by
            simp only [List.mem_cons] at ho
            rcases ho with rfl | ho'
            · refine ⟨r, d₀, rfl, rfl, by simp [Params.putTransfer], by simp, by simp [d₀], ?_, ?_, ?_⟩
              · rw [Function.update_self, hsent_new]; omega
              · rw [Function.update_self]; omega
              · intro hpos; rw [routeDelivered_append_nonDeliv (fun _ _ _ h => by cases h)]; exact hnot_deliv hpos
            · obtain ⟨r', d', h1, h2, h3, h4, h5, h6, h7, h8⟩ := inv.pendingValid o ho'
              refine ⟨r', d', h1, h2, h3, by simp; omega, hist_getElem?_append_left h5, ?_, ?_, ?_⟩
              · by_cases h : r' = r
                · subst h; rw [Function.update_self, hsent_new]; omega
                · rw [Function.update_of_ne h]; exact h6
              · by_cases h : r' = r
                · subst h; rw [Function.update_self]; omega
                · rw [Function.update_of_ne h]; exact h7
              · intro hpos; rw [routeDelivered_append_nonDeliv (fun _ _ _ h => by cases h)]; exact h8 hpos
          pendingStartNodup := by
            simp only [List.map_cons, List.nodup_cons]
            refine ⟨?_, inv.pendingStartNodup⟩
            intro hmem'
            obtain ⟨o', ho', hst'⟩ := List.mem_map.mp hmem'
            obtain ⟨_, _, _, _, _, hlt', _, _, _, _⟩ := inv.pendingValid o' ho'
            omega
          pendingNonemptyNodup := fun o₁ ho₁ o₂ ho₂ r' d' hpos h1 h2 h3 h4 => by
            simp only [List.mem_cons] at ho₁ ho₂
            rcases ho₁ with rfl | ho₁' <;> rcases ho₂ with rfl | ho₂'
            · rfl
            · have hrEq : r' = r := rankAgent_inj h1.symm
              subst hrEq
              have hdEq := (putTransfer_inj_nonempty width hpos h2.symm).2
              subst hdEq
              exact False.elim (hnot_pend hpos o₂ ho₂' ⟨h3, h4⟩)
            · have hrEq : r' = r := rankAgent_inj h3.symm
              subst hrEq
              have hdEq := (putTransfer_inj_nonempty width hpos h4.symm).2
              subst hdEq
              exact False.elim (hnot_pend hpos o₁ ho₁' ⟨h1, h2⟩)
            · exact inv.pendingNonemptyNodup o₁ ho₁' o₂ ho₂' r' d' hpos h1 h2 h3 h4
          pendingBalance := fun t' => by
            rw [trace_of_history_append _ s _ rfl]
            simp only [Occurrence.event?, Option.toList_some, List.countP_append, List.countP_cons]
            have hbal := inv.pendingBalance t'
            by_cases ht : p.putTransfer r d₀ = t'
            · subst ht; simp; omega
            · simp [d₀, ht]; omega
          sentAccounted := fun r' d' hd' => by
            by_cases h : r' = r
            · subst h
              rw [Function.update_self, hsent_new] at hd'
              by_cases hdeq : d'.val = d₀.val
              · have hdEq : d' = d₀ := Fin.ext hdeq
                subst hdEq
                exact Or.inl ⟨o₀, List.mem_cons_self, rfl, rfl⟩
              · have hlt' : d'.val < stageSent p.W (stage r') := by omega
                rcases inv.sentAccounted r' d' hlt' with ⟨o', ho', h1, h2⟩ | hdel
                · exact Or.inl ⟨o', List.mem_cons_of_mem _ ho', h1, h2⟩
                · exact Or.inr (routeDelivered_append hdel)
            · rw [Function.update_of_ne h] at hd'
              rcases inv.sentAccounted r' d' hd' with ⟨o', ho', h1, h2⟩ | hdel
              · exact Or.inl ⟨o', List.mem_cons_of_mem _ ho', h1, h2⟩
              · exact Or.inr (routeDelivered_append hdel)
          midArrivedWitness := fun r' hr' => by
            have hr'' : 2 * p.W + 2 ≤ stage r' := by
              by_cases h : r' = r
              · subst h; rw [Function.update_self] at hr'; omega
              · rw [Function.update_of_ne h] at hr'; exact hr'
            obtain ⟨ra, hra, harr, hdels⟩ := inv.midArrivedWitness r' hr''
            have hralt : ra < s.history.length := (List.getElem?_eq_some_iff.mp hra).1
            refine ⟨ra, hist_getElem?_append_left hra, ?_, fun d' => ?_⟩
            · rw [hist_take_append_left (by omega)]; exact harr
            · obtain ⟨idel, st', h1, h2, h3, h4⟩ := hdels d'
              exact ⟨idel, st', h1, h2, hist_getElem?_append_left h3, hist_getElem?_append_left h4⟩
          midWaitedWitness := fun r' hr' => by
            have hr'' : 2 * p.W + 4 ≤ stage r' := by
              by_cases h : r' = r
              · subst h; rw [Function.update_self] at hr'; omega
              · rw [Function.update_of_ne h] at hr'; exact hr'
            obtain ⟨jw', hjw', hall⟩ := inv.midWaitedWitness r' hr''
            have hjwlt' : jw' < s.history.length := (List.getElem?_eq_some_iff.mp hjw').1
            refine ⟨jw', hist_getElem?_append_left hjw', fun s' => ?_⟩
            obtain ⟨ra, hraj, hra, ha1, ha2, hdels⟩ := hall s'
            refine ⟨ra, hraj, hist_getElem?_append_left hra, ?_, ?_, fun d' => ?_⟩
            · rw [hist_take_append_left (by omega)]; exact ha1
            · rw [hist_take_append_left (by omega)]; exact ha2
            · obtain ⟨idel, st', h1, h2, h3, h4⟩ := hdels d'
              exact ⟨idel, st', h1, h2, hist_getElem?_append_left h3, hist_getElem?_append_left h4⟩
          arrivalsCount := fun r' => by
            rw [histArrivals_append_nonBump _ (fun ae hae => by
              simp only [Occurrence.event?, Option.some.injEq] at hae; subst hae; simp [Event.bump?])]
            rw [inv.arrivalsCount r']
            by_cases h : r' = r <;> [subst h; skip] <;> [rw [Function.update_self, harr_eq]; rw [Function.update_of_ne h]]
          barCount := by
            change Counter.value _ ({ mem := s.mem,
                                      history := s.history ++ [.issued (rankAgent r) ⟨rankAgent r, .initiate (p.putTransfer r d₀), .noValue⟩],
                                      pending := o₀ :: s.pending,
                                      pc := Function.update s.pc (rankAgent r) (some (.ready (.send (stage r / 2 + 1)))) } : Config PC).toMachine.trace _ = _
            rw [htr, counterValue_append_single]
            simp only [Event.bump?, inv.barCount]
            apply sum_finRange_eq; intro r'
            by_cases h : r' = r <;> [subst h; skip] <;> [rw [Function.update_self, harr_eq]; rw [Function.update_of_ne h]]
          rosterOk := fun w' => by
            change RosterDiscipline _ ({ mem := s.mem,
                                         history := s.history ++ [.issued (rankAgent r) ⟨rankAgent r, .initiate (p.putTransfer r d₀), .noValue⟩],
                                         pending := o₀ :: s.pending,
                                         pc := Function.update s.pc (rankAgent r) (some (.ready (.send (stage r / 2 + 1)))) } : Config PC).toMachine.trace
            rw [htr]
            exact rosterDiscipline_append_nonBarrier (inv.rosterOk w')
              (fun _ hb => by simp [Event.bump?] at hb) (fun _ _ _ _ hw => by cases hw)
          memRecv := fun s' d' k hk => by
            rw [routeDelivered_append_nonDeliv (fun _ _ _ h => by cases h)]
            exact inv.memRecv s' d' k hk
          memOut := fun d' s' i hi j hj => by
            rw [inv.memOut d' s' i hi j hj]
            by_cases h : d' = r
            · subst h; rw [Function.update_self]
              have h1 : ¬ 2 * p.W + 5 ≤ stage d' + 1 := by omega
              have h2 : ¬ 2 * p.W + 5 ≤ stage d' := by omega
              simp [h1, h2]
            · rw [Function.update_of_ne h]
          memFrame := inv.memFrame }
    · -- Case 2b: `midArrive` (`stage r = 2*W + 1 -> 2*W + 2`), M6 drains all puts of `r`!
      cases hfire with
      | bump _ _ old hread =>
      have hsucc : stage r + 1 = 2 * p.W + 2 := by omega
      have hnoPend : ∀ o ∈ s.pending, o.owner ≠ rankAgent r := by
        intro o ho hown
        apply hordered
        refine Or.inr ⟨⟨1, .release, rfl⟩, o, ho, hown, ?_⟩
        obtain ⟨r', d', _, htr, _, _, _, _, _, _⟩ := inv.pendingValid o ho
        rw [htr]; rfl
      have hallDeliv : ∀ d : Fin p.W, ∃ idel st, st < idel ∧ idel < s.history.length ∧
          s.history[st]? = some (.issued (rankAgent r) ⟨rankAgent r, .initiate (p.putTransfer r d), .noValue⟩) ∧
          s.history[idel]? = some (.delivered (rankAgent r) (p.putTransfer r d) st) := by
        intro d
        have hdlt : d.val < stageSent p.W (stage r) := by simp [stageSent, h2w1]; omega
        rcases inv.sentAccounted r d hdlt with ⟨o, ho, hown, _⟩ | ⟨idel, st', hdel⟩
        · exact absurd hown (hnoPend o ho)
        · have hidlt : idel < s.history.length := (List.getElem?_eq_some_iff.mp hdel).1
          rcases inv.histShape idel _ hdel with ⟨_, hbad⟩ | ⟨_, hbad, _⟩ | ⟨_, _, hbad, _⟩ |
            ⟨_, hbad, _⟩ | ⟨_, hbad, _⟩ | ⟨_, hbad, _⟩ | ⟨r', d', st'', hstlt, hbad, _, hinit⟩
          all_goals try cases hbad
          obtain ⟨hrEq, htrEq, hstEq⟩ := Occurrence.delivered.inj hbad
          have hrEq' : r' = r := rankAgent_inj hrEq.symm
          subst hrEq'; subst hstEq
          rw [← htrEq] at hinit
          exact ⟨idel, st', hstlt, hidlt, hinit, hdel⟩
      have hmemEq : bumpMem (launch p reach w).cells s.mem ⟨barCounter, .add, 1, .shmem .release⟩ old = s.mem := rfl
      have hpcNext : some (.ready .midWait) = cursorOfStage p r (2 * p.W + 2) := by
        unfold cursorOfStage
        have h1 : ¬ 2 * p.W + 2 < 2 * p.W := by omega
        simp [h1]
      have htr : ({ mem := bumpMem w s.mem ⟨barCounter, .add, 1, .shmem .release⟩ old,
                    history := s.history ++ [.issued (rankAgent r) ⟨rankAgent r, arriveEv, .noValue⟩],
                    pending := s.pending,
                    pc := Function.update s.pc (rankAgent r) (some (.ready .midWait)) } : Config PC).toMachine.trace =
          s.toMachine.trace ++ [(rankAgent r, arriveEv)] := by
        simp [Machine.trace, List.filterMap_append, Occurrence.event?]
      have hsum_step : ((List.finRange p.W).map (fun r' => stageArrivals p.W (Function.update stage r (stage r + 1) r'))).sum =
          ((List.finRange p.W).map (fun r' => stageArrivals p.W (stage r'))).sum + 1 := by
        have hfn : (fun r' => stageArrivals p.W (Function.update stage r (stage r + 1) r')) =
            Function.update (fun r' => stageArrivals p.W (stage r')) r 1 := by
          funext r'
          by_cases h : r' = r
          · subst h; simp [Function.update_self, hsucc, stageArrivals]
          · simp [Function.update_of_ne h]
        rw [hfn]
        have hupd := sum_finRange_update (fun r' => stageArrivals p.W (stage r')) r 1
        have h0 : stageArrivals p.W (stage r) = 0 := by simp [stageArrivals, h2w1]
        omega
      refine ⟨Function.update stage r (stage r + 1), ?_, workMeasure_stage_succ hrlt (by simp)⟩
      refine
        { stageLe := fun r' => by
            by_cases h : r' = r <;> [subst h; skip] <;> [rw [Function.update_self]; rw [Function.update_of_ne h]]
            · omega
            · exact inv.stageLe r'
          pcRank := fun r' => by
            dsimp only
            by_cases h : r' = r
            · subst h; rw [Function.update_self, Function.update_self, hsucc]; exact hpcNext
            · have hneA : rankAgent r' ≠ rankAgent r := fun heq => h (rankAgent_inj heq)
              rw [Function.update_of_ne hneA, Function.update_of_ne h]; exact inv.pcRank r'
          pcOther := fun b hb => by
            dsimp only
            have hneA : b ≠ rankAgent r := fun heq => hb (heq ▸ mem_participants_iff.mpr ⟨r, rfl⟩)
            rw [Function.update_of_ne hneA]; exact inv.pcOther b hb
          histShape := fun i x hi => by
            rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨rfl, rfl⟩
            · rcases inv.histShape i x hi' with h1 | ⟨r', hx, hst, jw', hjw', hget⟩ |
                ⟨r', d', hx, hst⟩ | ⟨r', hx, hst⟩ | ⟨r', hx, hst⟩ | ⟨r', hx, hst⟩ |
                ⟨r', d', st', hst', hx, hsd, hget⟩
              · exact Or.inl h1
              · refine Or.inr (Or.inl ⟨r', hx, ?_, jw', hjw', hist_getElem?_append_left hget⟩)
                by_cases h : r' = r <;> [subst h; skip] <;> [rw [Function.update_self]; rw [Function.update_of_ne h]] <;> omega
              · refine Or.inr (Or.inr (Or.inl ⟨r', d', hx, ?_⟩))
                by_cases h : r' = r
                · subst h; rw [Function.update_self, hsucc]; simp only [stageSent] at hst ⊢; omega
                · rw [Function.update_of_ne h]; exact hst
              · refine Or.inr (Or.inr (Or.inr (Or.inl ⟨r', hx, ?_⟩)))
                by_cases h : r' = r
                · subst h; rw [Function.update_self, hsucc]; simp [stageArrivals]
                · rw [Function.update_of_ne h]; exact hst
              · refine inr2 (inr2 (Or.inl ⟨r', hx, ?_⟩))
                by_cases h : r' = r <;> [subst h; skip] <;> [rw [Function.update_self]; rw [Function.update_of_ne h]] <;> omega
              · refine Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r', hx, ?_⟩)))))
                by_cases h : r' = r <;> [subst h; skip] <;> [rw [Function.update_self]; rw [Function.update_of_ne h]] <;> omega
              · refine Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨r', d', st', hst', hx, ?_, hist_getElem?_append_left hget⟩)))))
                by_cases h : r' = r
                · subst h; rw [Function.update_self, hsucc]; simp only [stageSent] at hsd ⊢; omega
                · rw [Function.update_of_ne h]; exact hsd
            · refine Or.inr (Or.inr (Or.inr (Or.inl ⟨r, rfl, ?_⟩)))
              rw [Function.update_self, hsucc]; simp [stageArrivals]
          copyUnique := fun i j r' hneW hi hj => by
            rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
            · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
              · exact inv.copyUnique i j r' hneW hi' hj'
              · cases hbad
            · cases hbad
          midWaitUnique := fun i j r' hi hj => by
            rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
            · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
              · exact inv.midWaitUnique i j r' hi' hj'
              · have := congrArg Emission.event (Occurrence.issued.inj hbad).2; cases this
            · have := congrArg Emission.event (Occurrence.issued.inj hbad).2; cases this
          delivUnique := fun i j r' d' s₁ s₂ hpos hi hj => by
            rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
            · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
              · exact inv.delivUnique i j r' d' s₁ s₂ hpos hi' hj'
              · cases hbad
            · cases hbad
          pendingValid := fun o ho => by
            obtain ⟨r', d', h1, h2, h3, h4, h5, h6, h7, h8⟩ := inv.pendingValid o ho
            have hne : r' ≠ r := fun heq => hnoPend o ho (heq ▸ h1)
            refine ⟨r', d', h1, h2, h3, by simp; omega, hist_getElem?_append_left h5, ?_, ?_, ?_⟩
            · rw [Function.update_of_ne hne]; exact h6
            · rw [Function.update_of_ne hne]; exact h7
            · intro hpos; rw [routeDelivered_append_nonDeliv (fun _ _ _ h => by cases h)]; exact h8 hpos
          pendingStartNodup := inv.pendingStartNodup
          pendingNonemptyNodup := inv.pendingNonemptyNodup
          pendingBalance := fun t' => by
            rw [trace_of_history_append _ s _ rfl]
            simp only [Occurrence.event?, Option.toList_some, List.countP_append]
            simp [arriveEv, inv.pendingBalance t']
          sentAccounted := fun r' d' hd' => by
            have hlt' : d'.val < stageSent p.W (stage r') := by
              by_cases h : r' = r
              · subst h; rw [Function.update_self, hsucc] at hd'; simp only [stageSent, h2w1] at hd' ⊢; omega
              · rw [Function.update_of_ne h] at hd'; exact hd'
            rcases inv.sentAccounted r' d' hlt' with h1 | h2
            · exact Or.inl h1
            · exact Or.inr (routeDelivered_append h2)
          midArrivedWitness := fun r' hr' => by
            by_cases h : r' = r
            · subst h
              refine ⟨s.history.length, by simp, ?_, fun d' => ?_⟩
              · have hlen : (s.history ++ [Occurrence.issued (rankAgent r') ⟨rankAgent r', arriveEv, .noValue⟩]).length =
                    s.history.length + 1 := by simp
                rw [← hlen, List.take_length, histArrivals_append_arrive, inv.arrivalsCount r']
                simp [stageArrivals, h2w1]
              · obtain ⟨idel, st', h1, h2, h3, h4⟩ := hallDeliv d'
                exact ⟨idel, st', h1, h2, hist_getElem?_append_left h3, hist_getElem?_append_left h4⟩
            · rw [Function.update_of_ne h] at hr'
              obtain ⟨ra, hra, harr, hdels⟩ := inv.midArrivedWitness r' hr'
              have hralt : ra < s.history.length := (List.getElem?_eq_some_iff.mp hra).1
              refine ⟨ra, hist_getElem?_append_left hra, ?_, fun d' => ?_⟩
              · rw [hist_take_append_left (by omega)]; exact harr
              · obtain ⟨idel, st', h1, h2, h3, h4⟩ := hdels d'
                exact ⟨idel, st', h1, h2, hist_getElem?_append_left h3, hist_getElem?_append_left h4⟩
          midWaitedWitness := fun r' hr' => by
            have hr'' : 2 * p.W + 4 ≤ stage r' := by
              by_cases h : r' = r
              · subst h; rw [Function.update_self, hsucc] at hr'; omega
              · rw [Function.update_of_ne h] at hr'; exact hr'
            obtain ⟨jw', hjw', hall⟩ := inv.midWaitedWitness r' hr''
            have hjwlt' : jw' < s.history.length := (List.getElem?_eq_some_iff.mp hjw').1
            refine ⟨jw', hist_getElem?_append_left hjw', fun s' => ?_⟩
            obtain ⟨ra, hraj, hra, ha1, ha2, hdels⟩ := hall s'
            refine ⟨ra, hraj, hist_getElem?_append_left hra, ?_, ?_, fun d' => ?_⟩
            · rw [hist_take_append_left (by omega)]; exact ha1
            · rw [hist_take_append_left (by omega)]; exact ha2
            · obtain ⟨idel, st', h1, h2, h3, h4⟩ := hdels d'
              exact ⟨idel, st', h1, h2, hist_getElem?_append_left h3, hist_getElem?_append_left h4⟩
          arrivalsCount := fun r' => by
            rw [histArrivals_append_arrive, inv.arrivalsCount r']
            by_cases h : r' = r
            · subst h; rw [Function.update_self, hsucc]; simp [stageArrivals, h2w1]
            · have hneA : rankAgent r ≠ rankAgent r' := fun heq => h (rankAgent_inj heq).symm
              rw [Function.update_of_ne h, if_neg hneA, Nat.add_zero]
          barCount := by
            rw [trace_of_history_append _ s _ rfl]
            simp only [Occurrence.event?, Option.toList_some, counterValue_append_single]
            simp only [arriveEv, Event.bump?, ↓reduceIte, SignalOp.apply, inv.barCount]
            exact hsum_step.symm
          rosterOk := fun w' => by
            rw [trace_of_history_append _ s _ rfl]
            simp only [Occurrence.event?, Option.toList_some]
            refine rosterDiscipline_append (inv.rosterOk w') fun c' hc' => ⟨?_, fun _ _ _ _ hw => by cases hw⟩
            intro b hb hbc
            simp only [arriveEv, Event.bump?, Option.some.injEq] at hb
            subst hb; subst hbc
            refine ⟨participants p.W, .shmem .release, by simp [launch], participants_nodup p.W,
              rfl, mem_participants_iff.mpr ⟨r, rfl⟩, rfl, Or.inl ?_⟩
            rw [inv_trace_arrivals inv r]; simp [stageArrivals, h2w1]
          memRecv := fun s' d' k hk => by
            rw [hmemEq, routeDelivered_append_nonDeliv (fun _ _ _ h => by cases h)]
            exact inv.memRecv s' d' k hk
          memOut := fun d' s' i hi j hj => by
            rw [hmemEq, inv.memOut d' s' i hi j hj]
            by_cases h : d' = r
            · subst h; rw [Function.update_self, hsucc]
              have h1 : ¬ 2 * p.W + 5 ≤ 2 * p.W + 2 := by omega
              have h2 : ¬ 2 * p.W + 5 ≤ stage d' := by omega
              simp [h1, h2]
            · rw [Function.update_of_ne h]
          memFrame := fun q hnr hno => by rw [hmemEq]; exact inv.memFrame q hnr hno }
    · -- Case 2c: `midWait` (`stage r = 2*W + 3 -> 2*W + 4`)
      cases hfire with
      | wait _ _ _ _ _ old hread henabled =>
      have hsucc : stage r + 1 = 2 * p.W + 4 := by omega
      have hold : old = ((List.finRange p.W).map (fun r' => stageArrivals p.W (stage r'))).sum := by
        simp only [Machine.count?, launch, barCounter, Option.some.injEq] at hread
        rw [← hread]; exact inv.barCount
      have hgeW : p.W ≤ ((List.finRange p.W).map (fun r' => stageArrivals p.W (stage r'))).sum := by
        rw [← hold]; exact henabled
      have hallMid : ∀ s' : Fin p.W, 2 * p.W + 2 ≤ stage s' := inv_midArrived_of_all_ge1 inv hgeW
      have hpcNext : some (.ready .copyAll) = cursorOfStage p r (2 * p.W + 4) := by
        unfold cursorOfStage
        have h1 : ¬ 2 * p.W + 4 < 2 * p.W := by omega
        simp [h1]
      have htr : ({ mem := s.mem,
                    history := s.history ++ [.issued (rankAgent r) ⟨rankAgent r, waitEv p.W, .noValue⟩],
                    pending := s.pending,
                    pc := Function.update s.pc (rankAgent r) (some (.ready .copyAll)) } : Config PC).toMachine.trace =
          s.toMachine.trace ++ [(rankAgent r, waitEv p.W)] := by
        simp [Machine.trace, List.filterMap_append, Occurrence.event?]
      refine ⟨Function.update stage r (stage r + 1), ?_, workMeasure_stage_succ hrlt (by simp)⟩
      refine
        { stageLe := fun r' => by
            by_cases h : r' = r <;> [subst h; skip] <;> [rw [Function.update_self]; rw [Function.update_of_ne h]]
            · omega
            · exact inv.stageLe r'
          pcRank := fun r' => by
            dsimp only
            by_cases h : r' = r
            · subst h; rw [Function.update_self, Function.update_self, hsucc]; exact hpcNext
            · have hneA : rankAgent r' ≠ rankAgent r := fun heq => h (rankAgent_inj heq)
              rw [Function.update_of_ne hneA, Function.update_of_ne h]; exact inv.pcRank r'
          pcOther := fun b hb => by
            dsimp only
            have hneA : b ≠ rankAgent r := fun heq => hb (heq ▸ mem_participants_iff.mpr ⟨r, rfl⟩)
            rw [Function.update_of_ne hneA]; exact inv.pcOther b hb
          histShape := fun i x hi => by
            rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨rfl, rfl⟩
            · rcases inv.histShape i x hi' with h1 | ⟨r', hx, hst, jw', hjw', hget⟩ |
                ⟨r', d', hx, hst⟩ | ⟨r', hx, hst⟩ | ⟨r', hx, hst⟩ | ⟨r', hx, hst⟩ |
                ⟨r', d', st', hst', hx, hsd, hget⟩
              · exact Or.inl h1
              · refine Or.inr (Or.inl ⟨r', hx, ?_, jw', hjw', hist_getElem?_append_left hget⟩)
                by_cases h : r' = r <;> [subst h; skip] <;> [rw [Function.update_self]; rw [Function.update_of_ne h]] <;> omega
              · refine Or.inr (Or.inr (Or.inl ⟨r', d', hx, ?_⟩))
                by_cases h : r' = r
                · subst h; rw [Function.update_self, hsucc]; simp only [stageSent] at hst ⊢; omega
                · rw [Function.update_of_ne h]; exact hst
              · refine Or.inr (Or.inr (Or.inr (Or.inl ⟨r', hx, ?_⟩)))
                by_cases h : r' = r
                · subst h; rw [Function.update_self, hsucc]; simp [stageArrivals]
                · rw [Function.update_of_ne h]; exact hst
              · refine inr2 (inr2 (Or.inl ⟨r', hx, ?_⟩))
                by_cases h : r' = r <;> [subst h; skip] <;> [rw [Function.update_self]; rw [Function.update_of_ne h]] <;> omega
              · refine Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r', hx, ?_⟩)))))
                by_cases h : r' = r <;> [subst h; skip] <;> [rw [Function.update_self]; rw [Function.update_of_ne h]] <;> omega
              · refine Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨r', d', st', hst', hx, ?_, hist_getElem?_append_left hget⟩)))))
                by_cases h : r' = r
                · subst h; rw [Function.update_self, hsucc]; simp only [stageSent] at hsd ⊢; omega
                · rw [Function.update_of_ne h]; exact hsd
            · refine inr2 (inr2 (Or.inl ⟨r, rfl, ?_⟩))
              rw [Function.update_self, hsucc]
          copyUnique := fun i j r' hneW hi hj => by
            rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
            · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
              · exact inv.copyUnique i j r' hneW hi' hj'
              · cases hbad
            · cases hbad
          midWaitUnique := fun i j r' hi hj => by
            rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨rfl, heqI⟩
            · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨rfl, heqJ⟩
              · exact inv.midWaitUnique i j r' hi' hj'
              · have hrEq : r' = r := rankAgent_inj (Occurrence.issued.inj heqJ).1
                subst hrEq
                rcases inv.histShape i _ hi' with ⟨_, hbad⟩ | ⟨_, hbad, _⟩ | ⟨_, _, hbad, _⟩ |
                  ⟨_, hbad, _⟩ | ⟨r'', hbad, hst⟩ | ⟨_, hbad, _⟩ | ⟨_, _, _, _, hbad, _, _⟩
                · cases hbad
                · cases hbad
                · have := congrArg Emission.event (Occurrence.issued.inj hbad).2; cases this
                · have := congrArg Emission.event (Occurrence.issued.inj hbad).2; cases this
                · have hrEq2 : r'' = r' := rankAgent_inj (Occurrence.issued.inj hbad).1.symm
                  subst hrEq2; omega
                · have := congrArg Emission.event (Occurrence.issued.inj hbad).2
                  simp [waitEv] at this; have := r'.isLt; omega
                · cases hbad
            · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨rfl, _⟩
              · have hrEq : r' = r := rankAgent_inj (Occurrence.issued.inj heqI).1
                subst hrEq
                rcases inv.histShape j _ hj' with ⟨_, hbad⟩ | ⟨_, hbad, _⟩ | ⟨_, _, hbad, _⟩ |
                  ⟨_, hbad, _⟩ | ⟨r'', hbad, hst⟩ | ⟨_, hbad, _⟩ | ⟨_, _, _, _, hbad, _, _⟩
                · cases hbad
                · cases hbad
                · have := congrArg Emission.event (Occurrence.issued.inj hbad).2; cases this
                · have := congrArg Emission.event (Occurrence.issued.inj hbad).2; cases this
                · have hrEq2 : r'' = r' := rankAgent_inj (Occurrence.issued.inj hbad).1.symm
                  subst hrEq2; omega
                · have := congrArg Emission.event (Occurrence.issued.inj hbad).2
                  simp [waitEv] at this; have := r'.isLt; omega
                · cases hbad
              · rfl
          delivUnique := fun i j r' d' s₁ s₂ hpos hi hj => by
            rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
            · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
              · exact inv.delivUnique i j r' d' s₁ s₂ hpos hi' hj'
              · cases hbad
            · cases hbad
          pendingValid := fun o ho => by
            rw [inv_no_pending_when_all_midArrived inv hallMid] at ho; cases ho
          pendingStartNodup := inv.pendingStartNodup
          pendingNonemptyNodup := inv.pendingNonemptyNodup
          pendingBalance := fun t' => by
            rw [htr, List.countP_append, List.countP_append]
            simp [waitEv, inv.pendingBalance t']
          sentAccounted := fun r' d' hd' => by
            have hlt' : d'.val < stageSent p.W (stage r') := by
              by_cases h : r' = r
              · subst h; rw [Function.update_self, hsucc] at hd'; simp only [stageSent, h2w3] at hd' ⊢; omega
              · rw [Function.update_of_ne h] at hd'; exact hd'
            rcases inv.sentAccounted r' d' hlt' with h1 | h2
            · exact Or.inl h1
            · exact Or.inr (routeDelivered_append h2)
          midArrivedWitness := fun r' hr' => by
            obtain ⟨ra, hra, harr, hdels⟩ := inv.midArrivedWitness r' (hallMid r')
            have hralt : ra < s.history.length := (List.getElem?_eq_some_iff.mp hra).1
            refine ⟨ra, hist_getElem?_append_left hra, ?_, fun d' => ?_⟩
            · rw [hist_take_append_left (by omega)]; exact harr
            · obtain ⟨idel, st', h1, h2, h3, h4⟩ := hdels d'
              exact ⟨idel, st', h1, h2, hist_getElem?_append_left h3, hist_getElem?_append_left h4⟩
          midWaitedWitness := fun r' hr' => by
            by_cases h : r' = r
            · subst h
              refine ⟨s.history.length, by simp, fun s' => ?_⟩
              obtain ⟨ra, hra, ha1, hdels⟩ := inv.midArrivedWitness s' (hallMid s')
              have hralt : ra < s.history.length := (List.getElem?_eq_some_iff.mp hra).1
              refine ⟨ra, hralt, hist_getElem?_append_left hra, ?_, ?_, fun d' => ?_⟩
              · rw [hist_take_append_left (by omega)]; exact ha1
              · rw [hist_take_append_left (Nat.le_refl _), List.take_length, inv.arrivalsCount s']
                have hs' := hallMid s'
                unfold stageArrivals; split_ifs <;> omega
              · obtain ⟨idel, st', h1, h2, h3, h4⟩ := hdels d'
                exact ⟨idel, st', h1, h2, hist_getElem?_append_left h3, hist_getElem?_append_left h4⟩
            · rw [Function.update_of_ne h] at hr'
              obtain ⟨jw', hjw', hall⟩ := inv.midWaitedWitness r' hr'
              have hjwlt' : jw' < s.history.length := (List.getElem?_eq_some_iff.mp hjw').1
              refine ⟨jw', hist_getElem?_append_left hjw', fun s' => ?_⟩
              obtain ⟨ra, hraj, hra, ha1, ha2, hdels⟩ := hall s'
              refine ⟨ra, hraj, hist_getElem?_append_left hra, ?_, ?_, fun d' => ?_⟩
              · rw [hist_take_append_left (by omega)]; exact ha1
              · rw [hist_take_append_left (by omega)]; exact ha2
              · obtain ⟨idel, st', h1, h2, h3, h4⟩ := hdels d'
                exact ⟨idel, st', h1, h2, hist_getElem?_append_left h3, hist_getElem?_append_left h4⟩
          arrivalsCount := fun r' => by
            rw [histArrivals_append_nonBump _ (fun ae hae => by
              simp only [Occurrence.event?, Option.some.injEq] at hae; subst hae; simp [waitEv, Event.bump?])]
            rw [inv.arrivalsCount r']
            by_cases h : r' = r
            · subst h; rw [Function.update_self, hsucc]; simp [stageArrivals, h2w3]
            · rw [Function.update_of_ne h]
          barCount := by
            rw [htr, counterValue_append_single]
            simp only [waitEv, Event.bump?, inv.barCount]
            apply sum_finRange_eq; intro r'
            by_cases h : r' = r
            · subst h; rw [Function.update_self, hsucc]; simp [stageArrivals, h2w3]
            · rw [Function.update_of_ne h]
          rosterOk := fun w' => by
            rw [htr]
            refine rosterDiscipline_append (inv.rosterOk w') fun c' hc' => ⟨fun _ hb => by simp [waitEv, Event.bump?] at hb, ?_⟩
            intro cmp n m members hw hros
            simp only [waitEv, Event.wait.injEq] at hw
            obtain ⟨rfl, rfl, rfl, rfl⟩ := hw
            simp only [launch, ↓reduceIte, Option.some.injEq] at hros
            subst hros
            refine ⟨mem_participants_iff.mpr ⟨r, rfl⟩, rfl, ?_, ?_⟩
            · rw [inv_trace_arrivals inv r]; simp [stageArrivals, h2w3]
            · rw [inv_trace_arrivals inv r, participants_length]; simp [stageArrivals, h2w3]
          memRecv := fun s' d' k hk => by
            rw [routeDelivered_append_nonDeliv (fun _ _ _ h => by cases h)]
            exact inv.memRecv s' d' k hk
          memOut := fun d' s' i hi j hj => by
            rw [inv.memOut d' s' i hi j hj]
            by_cases h : d' = r
            · subst h; rw [Function.update_self, hsucc]
              have h1 : ¬ 2 * p.W + 5 ≤ 2 * p.W + 4 := by omega
              have h2 : ¬ 2 * p.W + 5 ≤ stage d' := by omega
              simp [h1, h2]
            · rw [Function.update_of_ne h]
          memFrame := inv.memFrame }
    · -- Case 2d: `trailArrive` (`stage r = 2*W + 5 -> 2*W + 6`)
      cases hfire with
      | bump _ _ old hread =>
      have hsucc : stage r + 1 = 2 * p.W + 6 := by omega
      have hmemEq : bumpMem (launch p reach w).cells s.mem ⟨barCounter, .add, 1, .shmem .release⟩ old = s.mem := rfl
      have hpcNext : some (.ready .trailWait) = cursorOfStage p r (2 * p.W + 6) := by
        unfold cursorOfStage
        have h1 : ¬ 2 * p.W + 6 < 2 * p.W := by omega
        simp [h1]
      have htr : ({ mem := bumpMem w s.mem ⟨barCounter, .add, 1, .shmem .release⟩ old,
                    history := s.history ++ [.issued (rankAgent r) ⟨rankAgent r, arriveEv, .noValue⟩],
                    pending := s.pending,
                    pc := Function.update s.pc (rankAgent r) (some (.ready .trailWait)) } : Config PC).toMachine.trace =
          s.toMachine.trace ++ [(rankAgent r, arriveEv)] := by
        simp [Machine.trace, List.filterMap_append, Occurrence.event?]
      have hsum_step : ((List.finRange p.W).map (fun r' => stageArrivals p.W (Function.update stage r (stage r + 1) r'))).sum =
          ((List.finRange p.W).map (fun r' => stageArrivals p.W (stage r'))).sum + 1 := by
        have hfn : (fun r' => stageArrivals p.W (Function.update stage r (stage r + 1) r')) =
            Function.update (fun r' => stageArrivals p.W (stage r')) r 2 := by
          funext r'
          by_cases h : r' = r
          · subst h; simp [Function.update_self, hsucc, stageArrivals]
          · simp [Function.update_of_ne h]
        rw [hfn]
        have hupd := sum_finRange_update (fun r' => stageArrivals p.W (stage r')) r 2
        have h1 : stageArrivals p.W (stage r) = 1 := by simp [stageArrivals, h2w5]
        omega
      have hallMid : ∀ s' : Fin p.W, 2 * p.W + 2 ≤ stage s' :=
        inv_midArrived_of_midWaited inv (r := r) (by omega)
      refine ⟨Function.update stage r (stage r + 1), ?_, workMeasure_stage_succ hrlt (by simp)⟩
      refine
        { stageLe := fun r' => by
            by_cases h : r' = r <;> [subst h; skip] <;> [rw [Function.update_self]; rw [Function.update_of_ne h]]
            · omega
            · exact inv.stageLe r'
          pcRank := fun r' => by
            dsimp only
            by_cases h : r' = r
            · subst h; rw [Function.update_self, Function.update_self, hsucc]; exact hpcNext
            · have hneA : rankAgent r' ≠ rankAgent r := fun heq => h (rankAgent_inj heq)
              rw [Function.update_of_ne hneA, Function.update_of_ne h]; exact inv.pcRank r'
          pcOther := fun b hb => by
            dsimp only
            have hneA : b ≠ rankAgent r := fun heq => hb (heq ▸ mem_participants_iff.mpr ⟨r, rfl⟩)
            rw [Function.update_of_ne hneA]; exact inv.pcOther b hb
          histShape := fun i x hi => by
            rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨rfl, rfl⟩
            · rcases inv.histShape i x hi' with h1 | ⟨r', hx, hst, jw', hjw', hget⟩ |
                ⟨r', d', hx, hst⟩ | ⟨r', hx, hst⟩ | ⟨r', hx, hst⟩ | ⟨r', hx, hst⟩ |
                ⟨r', d', st', hst', hx, hsd, hget⟩
              · exact Or.inl h1
              · refine Or.inr (Or.inl ⟨r', hx, ?_, jw', hjw', hist_getElem?_append_left hget⟩)
                by_cases h : r' = r <;> [subst h; skip] <;> [rw [Function.update_self]; rw [Function.update_of_ne h]] <;> omega
              · refine Or.inr (Or.inr (Or.inl ⟨r', d', hx, ?_⟩))
                by_cases h : r' = r
                · subst h; rw [Function.update_self, hsucc]; simp only [stageSent] at hst ⊢; omega
                · rw [Function.update_of_ne h]; exact hst
              · refine Or.inr (Or.inr (Or.inr (Or.inl ⟨r', hx, ?_⟩)))
                by_cases h : r' = r
                · subst h; rw [Function.update_self, hsucc]; simp [stageArrivals]
                · rw [Function.update_of_ne h]; exact hst
              · refine inr2 (inr2 (Or.inl ⟨r', hx, ?_⟩))
                by_cases h : r' = r <;> [subst h; skip] <;> [rw [Function.update_self]; rw [Function.update_of_ne h]] <;> omega
              · refine Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r', hx, ?_⟩)))))
                by_cases h : r' = r <;> [subst h; skip] <;> [rw [Function.update_self]; rw [Function.update_of_ne h]] <;> omega
              · refine Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨r', d', st', hst', hx, ?_, hist_getElem?_append_left hget⟩)))))
                by_cases h : r' = r
                · subst h; rw [Function.update_self, hsucc]; simp only [stageSent] at hsd ⊢; omega
                · rw [Function.update_of_ne h]; exact hsd
            · refine Or.inr (Or.inr (Or.inr (Or.inl ⟨r, rfl, ?_⟩)))
              rw [Function.update_self, hsucc]; simp [stageArrivals]
          copyUnique := fun i j r' hneW hi hj => by
            rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
            · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
              · exact inv.copyUnique i j r' hneW hi' hj'
              · cases hbad
            · cases hbad
          midWaitUnique := fun i j r' hi hj => by
            rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
            · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
              · exact inv.midWaitUnique i j r' hi' hj'
              · have := congrArg Emission.event (Occurrence.issued.inj hbad).2; cases this
            · have := congrArg Emission.event (Occurrence.issued.inj hbad).2; cases this
          delivUnique := fun i j r' d' s₁ s₂ hpos hi hj => by
            rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
            · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
              · exact inv.delivUnique i j r' d' s₁ s₂ hpos hi' hj'
              · cases hbad
            · cases hbad
          pendingValid := fun o ho => by
            rw [inv_no_pending_when_all_midArrived inv hallMid] at ho; cases ho
          pendingStartNodup := inv.pendingStartNodup
          pendingNonemptyNodup := inv.pendingNonemptyNodup
          pendingBalance := fun t' => by
            rw [trace_of_history_append _ s _ rfl]
            simp only [Occurrence.event?, Option.toList_some, List.countP_append]
            simp [arriveEv, inv.pendingBalance t']
          sentAccounted := fun r' d' hd' => by
            have hlt' : d'.val < stageSent p.W (stage r') := by
              by_cases h : r' = r
              · subst h; rw [Function.update_self, hsucc] at hd'; simp only [stageSent, h2w5] at hd' ⊢; omega
              · rw [Function.update_of_ne h] at hd'; exact hd'
            rcases inv.sentAccounted r' d' hlt' with h1 | h2
            · exact Or.inl h1
            · exact Or.inr (routeDelivered_append h2)
          midArrivedWitness := fun r' hr' => by
            obtain ⟨ra, hra, harr, hdels⟩ := inv.midArrivedWitness r' (hallMid r')
            have hralt : ra < s.history.length := (List.getElem?_eq_some_iff.mp hra).1
            refine ⟨ra, hist_getElem?_append_left hra, ?_, fun d' => ?_⟩
            · rw [hist_take_append_left (by omega)]; exact harr
            · obtain ⟨idel, st', h1, h2, h3, h4⟩ := hdels d'
              exact ⟨idel, st', h1, h2, hist_getElem?_append_left h3, hist_getElem?_append_left h4⟩
          midWaitedWitness := fun r' hr' => by
            have hr'' : 2 * p.W + 4 ≤ stage r' := by
              by_cases h : r' = r <;> [subst h; skip]
              · omega
              · rw [Function.update_of_ne h] at hr'; exact hr'
            obtain ⟨jw', hjw', hall⟩ := inv.midWaitedWitness r' hr''
            have hjwlt' : jw' < s.history.length := (List.getElem?_eq_some_iff.mp hjw').1
            refine ⟨jw', hist_getElem?_append_left hjw', fun s' => ?_⟩
            obtain ⟨ra, hraj, hra, ha1, ha2, hdels⟩ := hall s'
            refine ⟨ra, hraj, hist_getElem?_append_left hra, ?_, ?_, fun d' => ?_⟩
            · rw [hist_take_append_left (by omega)]; exact ha1
            · rw [hist_take_append_left (by omega)]; exact ha2
            · obtain ⟨idel, st', h1, h2, h3, h4⟩ := hdels d'
              exact ⟨idel, st', h1, h2, hist_getElem?_append_left h3, hist_getElem?_append_left h4⟩
          arrivalsCount := fun r' => by
            rw [histArrivals_append_arrive, inv.arrivalsCount r']
            by_cases h : r' = r
            · subst h; rw [Function.update_self, hsucc]; simp [stageArrivals, h2w5]
            · have hneA : rankAgent r ≠ rankAgent r' := fun heq => h (rankAgent_inj heq).symm
              rw [Function.update_of_ne h, if_neg hneA, Nat.add_zero]
          barCount := by
            rw [trace_of_history_append _ s _ rfl]
            simp only [Occurrence.event?, Option.toList_some, counterValue_append_single]
            simp only [arriveEv, Event.bump?, ↓reduceIte, SignalOp.apply, inv.barCount]
            exact hsum_step.symm
          rosterOk := fun w' => by
            rw [trace_of_history_append _ s _ rfl]
            simp only [Occurrence.event?, Option.toList_some]
            refine rosterDiscipline_append (inv.rosterOk w') fun c' hc' => ⟨?_, fun _ _ _ _ hw => by cases hw⟩
            intro b hb hbc
            simp only [arriveEv, Event.bump?, Option.some.injEq] at hb
            subst hb; subst hbc
            obtain ⟨jw, hjw, _⟩ := inv.midWaitedWitness r (by omega)
            refine ⟨participants p.W, .shmem .release, by simp [launch], participants_nodup p.W,
              rfl, mem_participants_iff.mpr ⟨r, rfl⟩, rfl, Or.inr ⟨.shmem .acquire, ?_⟩⟩
            rw [inv_trace_arrivals inv r, participants_length]
            have h1 : stageArrivals p.W (stage r) = 1 := by simp [stageArrivals, h2w5]
            rw [h1, Nat.one_mul]
            exact mem_trace_of_hist hjw rfl
          memRecv := fun s' d' k hk => by
            rw [hmemEq, routeDelivered_append_nonDeliv (fun _ _ _ h => by cases h)]
            exact inv.memRecv s' d' k hk
          memOut := fun d' s' i hi j hj => by
            rw [hmemEq, inv.memOut d' s' i hi j hj]
            by_cases h : d' = r
            · subst h; rw [Function.update_self, hsucc]
              have h1 : 2 * p.W + 5 ≤ 2 * p.W + 6 := by omega
              have h2 : 2 * p.W + 5 ≤ stage d' := by omega
              simp [h1, h2]
            · rw [Function.update_of_ne h]
          memFrame := fun q hnr hno => by rw [hmemEq]; exact inv.memFrame q hnr hno }
    · -- Case 2e: `trailWait` (`stage r = 2*W + 7 -> 2*W + 8`)
      cases hfire with
      | wait _ _ _ _ _ old hread henabled =>
      have hsucc : stage r + 1 = 2 * p.W + 8 := by omega
      have hallMid : ∀ s' : Fin p.W, 2 * p.W + 2 ≤ stage s' :=
        inv_midArrived_of_midWaited inv (r := r) (by omega)
      have hpcNext : some (.ready .done) = cursorOfStage p r (2 * p.W + 8) := by
        unfold cursorOfStage
        have h1 : ¬ 2 * p.W + 8 < 2 * p.W := by omega
        simp [h1]
      have htr : ({ mem := s.mem,
                    history := s.history ++ [.issued (rankAgent r) ⟨rankAgent r, waitEv (2 * p.W), .noValue⟩],
                    pending := s.pending,
                    pc := Function.update s.pc (rankAgent r) (some (.ready .done)) } : Config PC).toMachine.trace =
          s.toMachine.trace ++ [(rankAgent r, waitEv (2 * p.W))] := by
        simp [Machine.trace, List.filterMap_append, Occurrence.event?]
      refine ⟨Function.update stage r (stage r + 1), ?_, workMeasure_stage_succ hrlt (by simp)⟩
      refine
        { stageLe := fun r' => by
            by_cases h : r' = r <;> [subst h; skip] <;> [rw [Function.update_self]; rw [Function.update_of_ne h]]
            · omega
            · exact inv.stageLe r'
          pcRank := fun r' => by
            dsimp only
            by_cases h : r' = r
            · subst h; rw [Function.update_self, Function.update_self, hsucc]; exact hpcNext
            · have hneA : rankAgent r' ≠ rankAgent r := fun heq => h (rankAgent_inj heq)
              rw [Function.update_of_ne hneA, Function.update_of_ne h]; exact inv.pcRank r'
          pcOther := fun b hb => by
            dsimp only
            have hneA : b ≠ rankAgent r := fun heq => hb (heq ▸ mem_participants_iff.mpr ⟨r, rfl⟩)
            rw [Function.update_of_ne hneA]; exact inv.pcOther b hb
          histShape := fun i x hi => by
            rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨rfl, rfl⟩
            · rcases inv.histShape i x hi' with h1 | ⟨r', hx, hst, jw', hjw', hget⟩ |
                ⟨r', d', hx, hst⟩ | ⟨r', hx, hst⟩ | ⟨r', hx, hst⟩ | ⟨r', hx, hst⟩ |
                ⟨r', d', st', hst', hx, hsd, hget⟩
              · exact Or.inl h1
              · refine Or.inr (Or.inl ⟨r', hx, ?_, jw', hjw', hist_getElem?_append_left hget⟩)
                by_cases h : r' = r <;> [subst h; skip] <;> [rw [Function.update_self]; rw [Function.update_of_ne h]] <;> omega
              · refine Or.inr (Or.inr (Or.inl ⟨r', d', hx, ?_⟩))
                by_cases h : r' = r
                · subst h; rw [Function.update_self, hsucc]; simp only [stageSent] at hst ⊢; omega
                · rw [Function.update_of_ne h]; exact hst
              · refine Or.inr (Or.inr (Or.inr (Or.inl ⟨r', hx, ?_⟩)))
                by_cases h : r' = r
                · subst h; rw [Function.update_self, hsucc]; simp [stageArrivals]
                · rw [Function.update_of_ne h]; exact hst
              · refine inr2 (inr2 (Or.inl ⟨r', hx, ?_⟩))
                by_cases h : r' = r <;> [subst h; skip] <;> [rw [Function.update_self]; rw [Function.update_of_ne h]] <;> omega
              · refine Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r', hx, ?_⟩)))))
                by_cases h : r' = r <;> [subst h; skip] <;> [rw [Function.update_self]; rw [Function.update_of_ne h]] <;> omega
              · refine Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨r', d', st', hst', hx, ?_, hist_getElem?_append_left hget⟩)))))
                by_cases h : r' = r
                · subst h; rw [Function.update_self, hsucc]; simp only [stageSent] at hsd ⊢; omega
                · rw [Function.update_of_ne h]; exact hsd
            · refine Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨r, rfl, ?_⟩)))))
              rw [Function.update_self, hsucc]
          copyUnique := fun i j r' hneW hi hj => by
            rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
            · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
              · exact inv.copyUnique i j r' hneW hi' hj'
              · cases hbad
            · cases hbad
          midWaitUnique := fun i j r' hi hj => by
            rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
            · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
              · exact inv.midWaitUnique i j r' hi' hj'
              · have := congrArg Emission.event (Occurrence.issued.inj hbad).2
                simp [waitEv] at this; have := r'.isLt; omega
            · have := congrArg Emission.event (Occurrence.issued.inj hbad).2
              simp [waitEv] at this; have := r'.isLt; omega
          delivUnique := fun i j r' d' s₁ s₂ hpos hi hj => by
            rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
            · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
              · exact inv.delivUnique i j r' d' s₁ s₂ hpos hi' hj'
              · cases hbad
            · cases hbad
          pendingValid := fun o ho => by
            rw [inv_no_pending_when_all_midArrived inv hallMid] at ho; cases ho
          pendingStartNodup := inv.pendingStartNodup
          pendingNonemptyNodup := inv.pendingNonemptyNodup
          pendingBalance := fun t' => by
            rw [htr, List.countP_append, List.countP_append]
            simp [waitEv, inv.pendingBalance t']
          sentAccounted := fun r' d' hd' => by
            have hlt' : d'.val < stageSent p.W (stage r') := by
              by_cases h : r' = r
              · subst h; rw [Function.update_self, hsucc] at hd'; simp only [stageSent, h2w7] at hd' ⊢; omega
              · rw [Function.update_of_ne h] at hd'; exact hd'
            rcases inv.sentAccounted r' d' hlt' with h1 | h2
            · exact Or.inl h1
            · exact Or.inr (routeDelivered_append h2)
          midArrivedWitness := fun r' hr' => by
            obtain ⟨ra, hra, harr, hdels⟩ := inv.midArrivedWitness r' (hallMid r')
            have hralt : ra < s.history.length := (List.getElem?_eq_some_iff.mp hra).1
            refine ⟨ra, hist_getElem?_append_left hra, ?_, fun d' => ?_⟩
            · rw [hist_take_append_left (by omega)]; exact harr
            · obtain ⟨idel, st', h1, h2, h3, h4⟩ := hdels d'
              exact ⟨idel, st', h1, h2, hist_getElem?_append_left h3, hist_getElem?_append_left h4⟩
          midWaitedWitness := fun r' hr' => by
            have hr'' : 2 * p.W + 4 ≤ stage r' := by
              by_cases h : r' = r <;> [subst h; skip]
              · omega
              · rw [Function.update_of_ne h] at hr'; exact hr'
            obtain ⟨jw', hjw', hall⟩ := inv.midWaitedWitness r' hr''
            have hjwlt' : jw' < s.history.length := (List.getElem?_eq_some_iff.mp hjw').1
            refine ⟨jw', hist_getElem?_append_left hjw', fun s' => ?_⟩
            obtain ⟨ra, hraj, hra, ha1, ha2, hdels⟩ := hall s'
            refine ⟨ra, hraj, hist_getElem?_append_left hra, ?_, ?_, fun d' => ?_⟩
            · rw [hist_take_append_left (by omega)]; exact ha1
            · rw [hist_take_append_left (by omega)]; exact ha2
            · obtain ⟨idel, st', h1, h2, h3, h4⟩ := hdels d'
              exact ⟨idel, st', h1, h2, hist_getElem?_append_left h3, hist_getElem?_append_left h4⟩
          arrivalsCount := fun r' => by
            rw [histArrivals_append_nonBump _ (fun ae hae => by
              simp only [Occurrence.event?, Option.some.injEq] at hae; subst hae; simp [waitEv, Event.bump?])]
            rw [inv.arrivalsCount r']
            by_cases h : r' = r
            · subst h; rw [Function.update_self, hsucc]; simp [stageArrivals, h2w7]
            · rw [Function.update_of_ne h]
          barCount := by
            rw [htr, counterValue_append_single]
            simp only [waitEv, Event.bump?, inv.barCount]
            apply sum_finRange_eq; intro r'
            by_cases h : r' = r
            · subst h; rw [Function.update_self, hsucc]; simp [stageArrivals, h2w7]
            · rw [Function.update_of_ne h]
          rosterOk := fun w' => by
            rw [htr]
            refine rosterDiscipline_append (inv.rosterOk w') fun c' hc' => ⟨fun _ hb => by simp [waitEv, Event.bump?] at hb, ?_⟩
            intro cmp n m members hw hros
            simp only [waitEv, Event.wait.injEq] at hw
            obtain ⟨rfl, rfl, rfl, rfl⟩ := hw
            simp only [launch, ↓reduceIte, Option.some.injEq] at hros
            subst hros
            refine ⟨mem_participants_iff.mpr ⟨r, rfl⟩, rfl, ?_, ?_⟩
            · rw [inv_trace_arrivals inv r]; simp [stageArrivals, h2w7]
            · rw [inv_trace_arrivals inv r, participants_length]; simp [stageArrivals, h2w7]
          memRecv := fun s' d' k hk => by
            rw [routeDelivered_append_nonDeliv (fun _ _ _ h => by cases h)]
            exact inv.memRecv s' d' k hk
          memOut := fun d' s' i hi j hj => by
            rw [inv.memOut d' s' i hi j hj]
            by_cases h : d' = r
            · subst h; rw [Function.update_self, hsucc]
              have h1 : 2 * p.W + 5 ≤ 2 * p.W + 8 := by omega
              have h2 : 2 * p.W + 5 ≤ stage d' := by omega
              simp [h1, h2]
            · rw [Function.update_of_ne h]
          memFrame := inv.memFrame }
  | @deliver pre post o b old outstanding bound counter ordered disjointSignal access free =>
    have hoMem : o ∈ s.pending := by rw [outstanding]; simp
    obtain ⟨r₀, d₀, hown, htrO, hvals, hstlt, hstget, hdlt, hle2w1, hnd0⟩ := inv.pendingValid o hoMem
    rcases o with ⟨actor, tr, stO, vals⟩
    dsimp only at hown htrO hvals hstlt hstget hdlt hnd0
    subst hown; subst htrO; subst hvals
    simp only [Params.putTransfer, Option.some.injEq] at bound
    subst bound
    have htr : ({ s with
                  mem := deliverMemory w s.toMachine ⟨rankAgent r₀, p.putTransfer r₀ d₀, stO, none⟩
                    ⟨.delivered (rankAgent r₀), .add, 1, .shmem .release⟩ old,
                  pending := pre ++ post,
                  history := s.history ++ [.delivered (rankAgent r₀) (p.putTransfer r₀ d₀) stO] } : Config PC).toMachine.trace =
        s.toMachine.trace ++ [(rankAgent r₀, .complete (p.putTransfer r₀ d₀))] := by
      simp [Machine.trace, List.filterMap_append, Occurrence.event?]
    have hdelNow : RouteDelivered p (s.history ++ [.delivered (rankAgent r₀) (p.putTransfer r₀ d₀) stO]) r₀ d₀ :=
      ⟨s.history.length, stO, by simp⟩
    have hdelOther : ∀ s' d' : Fin p.W, (0 < p.count s' d') → (s', d') ≠ (r₀, d₀) →
        (RouteDelivered p (s.history ++ [.delivered (rankAgent r₀) (p.putTransfer r₀ d₀) stO]) s' d' ↔
          RouteDelivered p s.history s' d') := by
      intro s' d' hpos hne
      constructor
      · rintro ⟨i, st', hi⟩
        rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, heq⟩
        · exact ⟨i, st', hi'⟩
        · obtain ⟨_, h2, _⟩ := Occurrence.delivered.inj heq
          obtain ⟨rfl, rfl⟩ := putTransfer_inj_nonempty width hpos h2
          exact False.elim (hne rfl)
      · exact routeDelivered_append
    have hsub : ∀ o' ∈ pre ++ post, o' ∈ s.pending := fun o' ho' => by
      rw [outstanding]; simp at ho' ⊢; tauto
    have hmeas : workMeasure p stage
        { s with
          mem := deliverMemory w s.toMachine ⟨rankAgent r₀, p.putTransfer r₀ d₀, stO, none⟩
            ⟨.delivered (rankAgent r₀), .add, 1, .shmem .release⟩ old,
          pending := pre ++ post,
          history := s.history ++ [.delivered (rankAgent r₀) (p.putTransfer r₀ d₀) stO] } <
        workMeasure p stage s := by
      unfold workMeasure
      rw [outstanding]; simp
    refine ⟨stage, ?_, hmeas⟩
    refine
      { stageLe := inv.stageLe
        pcRank := inv.pcRank
        pcOther := inv.pcOther
        histShape := fun i x hi => by
          rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨rfl, rfl⟩
          · rcases inv.histShape i x hi' with h1 | ⟨r', hx, hst, jw', hjw', hget⟩ |
              h3 | h4 | h5 | h6 | ⟨r', d', st', hst', hx, hsd, hget⟩
            · exact Or.inl h1
            · exact Or.inr (Or.inl ⟨r', hx, hst, jw', hjw', hist_getElem?_append_left hget⟩)
            · exact Or.inr (Or.inr (Or.inl h3))
            · exact Or.inr (Or.inr (Or.inr (Or.inl h4)))
            · exact inr2 (inr2 (Or.inl h5))
            · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl h6)))))
            · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨r', d', st', hst', hx, hsd, hist_getElem?_append_left hget⟩)))))
          · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨r₀, d₀, stO, hstlt, rfl, hdlt, hist_getElem?_append_left hstget⟩)))))
        copyUnique := fun i j r' hneW hi hj => by
          rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
          · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
            · exact inv.copyUnique i j r' hneW hi' hj'
            · cases hbad
          · cases hbad
        midWaitUnique := fun i j r' hi hj => by
          rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨_, hbad⟩
          · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨_, hbad⟩
            · exact inv.midWaitUnique i j r' hi' hj'
            · cases hbad
          · cases hbad
        delivUnique := fun i j r' d' s₁ s₂ hpos hi hj => by
          rcases hist_getElem?_append_cases hi with ⟨_, hi'⟩ | ⟨rfl, heqI⟩
          · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨rfl, heqJ⟩
            · exact inv.delivUnique i j r' d' s₁ s₂ hpos hi' hj'
            · obtain ⟨_, h2, _⟩ := Occurrence.delivered.inj heqJ
              obtain ⟨rfl, rfl⟩ := putTransfer_inj_nonempty width hpos h2
              exact False.elim (hnd0 hpos ⟨i, s₁, hi'⟩)
          · rcases hist_getElem?_append_cases hj with ⟨_, hj'⟩ | ⟨rfl, _⟩
            · obtain ⟨_, h2, _⟩ := Occurrence.delivered.inj heqI
              obtain ⟨rfl, rfl⟩ := putTransfer_inj_nonempty width hpos h2
              exact False.elim (hnd0 hpos ⟨j, s₂, hj'⟩)
            · rfl
        pendingValid := fun o' ho' => by
          obtain ⟨r', d', h1, h2, h3, h4, h5, h6, h7, h8⟩ := inv.pendingValid o' (hsub o' ho')
          refine ⟨r', d', h1, h2, h3, by simp; omega, hist_getElem?_append_left h5, h6, h7, ?_⟩
          intro hpos
          by_cases heq : (r', d') = (r₀, d₀)
          · obtain ⟨rfl, rfl⟩ := Prod.mk.inj heq
            have hsame : o' = ⟨rankAgent r', p.putTransfer r' d', stO, none⟩ :=
              inv.pendingNonemptyNodup o' (hsub o' ho') _ hoMem r' d' hpos h1 h2 rfl rfl
            have hnd := inv.pendingStartNodup
            rw [outstanding, List.map_append, List.map_cons, List.nodup_append] at hnd
            rcases List.mem_append.mp ho' with hpre | hpost
            · have hin1 : stO ∈ pre.map (·.start) :=
                List.mem_map.mpr ⟨o', hpre, congrArg Outstanding.start hsame⟩
              exact False.elim (hnd.2.2 stO hin1 stO List.mem_cons_self rfl)
            · have hin2 : stO ∈ post.map (·.start) :=
                List.mem_map.mpr ⟨o', hpost, congrArg Outstanding.start hsame⟩
              exact False.elim ((List.nodup_cons.mp hnd.2.1).1 hin2)
          · rw [hdelOther r' d' hpos heq]; exact h8 hpos
        pendingStartNodup := by
          have hnd := inv.pendingStartNodup
          rw [outstanding, List.map_append, List.map_cons] at hnd
          rw [List.map_append]
          exact hnd.sublist (List.Sublist.append (List.Sublist.refl _) (List.sublist_cons_self _ _))
        pendingNonemptyNodup := fun o₁ ho₁ o₂ ho₂ =>
          inv.pendingNonemptyNodup o₁ (hsub o₁ ho₁) o₂ (hsub o₂ ho₂)
        pendingBalance := fun t' => by
          rw [trace_of_history_append _ s _ rfl]
          simp only [Occurrence.event?, Option.toList_some, List.countP_append]
          have hbal := inv.pendingBalance t'
          rw [outstanding, List.countP_append, List.countP_cons] at hbal
          by_cases ht : p.putTransfer r₀ d₀ = t'
          · subst ht; simp at hbal ⊢; omega
          · simp [ht] at hbal ⊢; omega
        sentAccounted := fun r' d' hd' => by
          rcases inv.sentAccounted r' d' hd' with ⟨o', ho', h1, h2⟩ | hdel
          · rw [outstanding] at ho'
            simp only [List.mem_append, List.mem_cons] at ho'
            rcases ho' with hpre | rfl | hpost
            · exact Or.inl ⟨o', List.mem_append_left _ hpre, h1, h2⟩
            · dsimp only at h1 h2
              have hrEq : r' = r₀ := rankAgent_inj h1.symm
              subst hrEq
              exact Or.inr ⟨s.history.length, stO, by rw [← h2]; simp⟩
            · exact Or.inl ⟨o', List.mem_append_right _ hpost, h1, h2⟩
          · exact Or.inr (routeDelivered_append hdel)
        midArrivedWitness := fun r' hr' => by
          obtain ⟨ra, hra, harr, hdels⟩ := inv.midArrivedWitness r' hr'
          have hralt : ra < s.history.length := (List.getElem?_eq_some_iff.mp hra).1
          refine ⟨ra, hist_getElem?_append_left hra, ?_, fun d' => ?_⟩
          · rw [hist_take_append_left (by omega)]; exact harr
          · obtain ⟨idel, st', h1, h2, h3, h4⟩ := hdels d'
            exact ⟨idel, st', h1, h2, hist_getElem?_append_left h3, hist_getElem?_append_left h4⟩
        midWaitedWitness := fun r' hr' => by
          obtain ⟨jw', hjw', hall⟩ := inv.midWaitedWitness r' hr'
          have hjwlt' : jw' < s.history.length := (List.getElem?_eq_some_iff.mp hjw').1
          refine ⟨jw', hist_getElem?_append_left hjw', fun s' => ?_⟩
          obtain ⟨ra, hraj, hra, ha1, ha2, hdels⟩ := hall s'
          refine ⟨ra, hraj, hist_getElem?_append_left hra, ?_, ?_, fun d' => ?_⟩
          · rw [hist_take_append_left (by omega)]; exact ha1
          · rw [hist_take_append_left (by omega)]; exact ha2
          · obtain ⟨idel, st', h1, h2, h3, h4⟩ := hdels d'
            exact ⟨idel, st', h1, h2, hist_getElem?_append_left h3, hist_getElem?_append_left h4⟩
        arrivalsCount := fun r' => by
          rw [histArrivals_append_nonBump _ (fun ae hae => by
            simp only [Occurrence.event?, Option.some.injEq] at hae; subst hae
            simp [Event.bump?, Params.putTransfer, barCounter])]
          exact inv.arrivalsCount r'
        barCount := by
          rw [trace_of_history_append _ s _ rfl]
          simp only [Occurrence.event?, Option.toList_some, counterValue_append_single,
            Event.bump?, Params.putTransfer]
          rw [if_neg (by simp [barCounter])]
          exact inv.barCount
        rosterOk := fun w' => by
          rw [trace_of_history_append _ s _ rfl]
          simp only [Occurrence.event?, Option.toList_some]
          exact rosterDiscipline_append_nonBarrier (inv.rosterOk w')
            (fun b hb => by simp [Event.bump?, Params.putTransfer] at hb; subst hb; simp [Counter.IsBarrier])
            (fun _ _ _ _ hw => by cases hw)
        memRecv := fun s' d' k hk => by
          have hpos : 0 < p.count s' d' := by
            by_contra h0; have : p.count s' d' = 0 := by omega
            rw [this, Nat.zero_mul] at hk; omega
          by_cases heq : (s', d') = (r₀, d₀)
          · obtain ⟨rfl, rfl⟩ := Prod.mk.inj heq
            rw [if_pos hdelNow, deliverMemory_putTransfer_hit p cap width (launch p reach w).cells s.toMachine s' d' stO old hk]
            exact inv_mem_send inv s' d' k
          · rw [hdelOther s' d' hpos heq]
            rw [deliverMemory_putTransfer_frame p (launch p reach w).cells s.toMachine r₀ d₀ stO old]
            · exact inv.memRecv s' d' k hk
            · intro k' hk' hcell
              obtain ⟨rfl, rfl, _⟩ := p.recvCell_disjoint cap width hk hk' hcell
              exact heq rfl
        memOut := fun d' s' i hi j hj => by
          rw [deliverMemory_putTransfer_frame p (launch p reach w).cells s.toMachine r₀ d₀ stO old]
          · exact inv.memOut d' s' i hi j hj
          · intro k' _ hcell
            have := congrArg Addr.region hcell; simp [outAddr, Params.recvCell, recvAddr] at this
        memFrame := fun q hnr hno => by
          rw [deliverMemory_putTransfer_frame p (launch p reach w).cells s.toMachine r₀ d₀ stO old (fun k' hk' => hnr r₀ d₀ k' hk')]
          exact inv.memFrame q hnr hno }

private theorem inv_of_run {p : Params} (cap : p.FitsCapacity) (width : 0 < p.H)
    {reach : ShmemReach} {w : CellWrites} {init : DistState} {cs : Schedule} {f : Config PC}
    (run : Run (launch p reach w) ((launch p reach w).initial init) cs f) :
    ∃ stage, StateInv p reach init stage f := by
  have go : ∀ {s t : Config PC} {sched}, Run (launch p reach w) s sched t →
      (∃ st, StateInv p reach init st s) → ∃ st', StateInv p reach init st' t := by
    intro s t sched r
    induction r with
    | nil => exact id
    | cons st _ ih =>
      rintro ⟨st₀, inv₀⟩
      obtain ⟨st₁, inv₁, _⟩ := inv_step cap width inv₀ st
      exact ih ⟨st₁, inv₁⟩
  exact go run ⟨fun _ => 0, inv_initial p reach w init⟩

/-! ## Headline S4 & S7 theorems -/

/-- `SoundLaunch` holds for every `p : Params` with `0 < p.H` and `p.FitsCapacity`,
every `reach : ShmemReach`, and every `w : CellWrites`. -/
theorem sound (p : Params) (cap : p.FitsCapacity) (width : 0 < p.H)
    (reach : ShmemReach) (w : CellWrites) :
    SoundLaunch (launch p reach w) where
  localNext a pc σ τ _ _ := by
    cases a with
    | cta c =>
      rcases c with ⟨rv, pid⟩
      cases pid with
      | nil => rfl
      | cons x xs =>
        cases x with
        | zero =>
          cases xs with
          | nil => dsimp only [launch]; split_ifs <;> rfl
          | cons _ _ => rfl
        | succ _ => rfl
    | rank _ | group _ _ | thread _ _ _ => rfl
  footprints a pc := by
    cases a with
    | cta c =>
      rcases c with ⟨rv, pid⟩
      cases pid with
      | nil => exact idleSeg_footprintSound _
      | cons x xs =>
        cases x with
        | zero =>
          cases xs with
          | nil =>
            dsimp only [launch]
            split_ifs with hlt
            · cases pc with
              | copyAll => exact p.copyAllSeg_footprintSound width ⟨rv, hlt⟩ plainRegion_output
              | _ => exact idleSeg_footprintSound _
            · exact idleSeg_footprintSound _
          | cons _ _ => exact idleSeg_footprintSound _
        | succ _ => exact idleSeg_footprintSound _
    | rank _ | group _ _ | thread _ _ _ => exact idleSeg_footprintSound _
  pidLength a c hstart hcta := by
    cases a with
    | cta c' =>
      have hceq := Option.some.inj hcta
      subst hceq
      rcases c' with ⟨rv, pid⟩
      cases pid with
      | nil => simp [launch] at hstart
      | cons x xs =>
        cases x with
        | zero =>
          cases xs with
          | nil => rfl
          | cons _ _ => simp [launch] at hstart
        | succ _ => simp [launch] at hstart
    | rank _ | group _ _ | thread _ _ _ => simp [launch] at hstart
  groups a pc s h t k hnext := by
    cases a with
    | cta c =>
      rcases c with ⟨rv, pid⟩
      cases pid with
      | nil => simp [launch, dummyProgram] at hnext
      | cons x xs =>
        cases x with
        | zero =>
          cases xs with
          | nil =>
            dsimp only [launch] at hnext
            split_ifs at hnext with hlt
            · cases pc with
              | send d =>
                dsimp only [rankProgram] at hnext
                split_ifs at hnext with hd <;> cases hnext
                · refine ⟨Or.inl rfl, fun x hx => ?_⟩
                  simp only [List.mem_singleton] at hx; subst hx; rfl
                · refine ⟨Or.inl rfl, fun x hx => ?_⟩
                  simp only [List.mem_singleton] at hx; subst hx; rfl
              | midWait =>
                cases hnext; refine ⟨Or.inl rfl, fun x hx => ?_⟩
                simp only [List.mem_singleton] at hx; subst hx; rfl
              | copyAll =>
                cases hnext; refine ⟨Or.inl rfl, fun x hx => ?_⟩
                simp only [List.mem_singleton] at hx; subst hx; rfl
              | trailWait =>
                cases hnext; refine ⟨Or.inl rfl, fun x hx => ?_⟩
                simp only [List.mem_singleton] at hx; subst hx; rfl
              | done => cases hnext
            · cases hnext
          | cons _ _ => cases hnext
        | succ _ => cases hnext
    | rank _ | group _ _ | thread _ _ _ => cases hnext
  nestedPath init sched f run x hx y hy a hpx hpy := by
    obtain ⟨stage, inv⟩ := inv_of_run cap width run
    have hown : ∀ o ∈ f.history, o.program? = some a → o.owner = a ∧ ∃ r : Fin p.W, a = rankAgent r := by
      intro o ho hpa
      obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp ho
      have hi' : f.history[i]? = some f.history[i] := List.getElem?_eq_getElem hi
      rcases inv.histShape i _ hi' with ⟨r, heq⟩ | ⟨r, heq, _⟩ | ⟨r, d, heq, _⟩ |
          ⟨r, heq, _⟩ | ⟨r, heq, _⟩ | ⟨r, heq, _⟩ | ⟨r, d, st, _, heq, _, _⟩
      all_goals rw [heq] at hpa ⊢; simp [Occurrence.program?, Occurrence.owner] at hpa ⊢
      all_goals exact ⟨hpa, r, hpa.symm⟩
    obtain ⟨hxo, r, rfl⟩ := hown x hx hpx
    obtain ⟨hyo, _, _⟩ := hown y hy hpy
    rw [hxo, hyo]
    exact Or.inl (by rfl)
  uniqueThreadPath init sched f run x hx y hy c g t hxo := by
    obtain ⟨stage, inv⟩ := inv_of_run cap width run
    obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp hx
    have hi' : f.history[i]? = some f.history[i] := List.getElem?_eq_getElem hi
    rcases inv.histShape i _ hi' with ⟨r, heq⟩ | ⟨r, heq, _⟩ | ⟨r, d, heq, _⟩ |
        ⟨r, heq, _⟩ | ⟨r, heq, _⟩ | ⟨r, heq, _⟩ | ⟨r, d, st, _, heq, _, _⟩
    all_goals rw [heq] at hxo; simp [Occurrence.owner, rankAgent] at hxo
  rosters init sched f run := by
    obtain ⟨_, inv⟩ := inv_of_run cap width run
    exact inv.rosterOk w

/-- Race freedom (`DRF`) for arbitrary `p : Params` (`0 < p.H`, `p.FitsCapacity`),
arbitrary `reach : ShmemReach` (including `.ownRank`!), arbitrary `w : CellWrites`,
and arbitrary `init : DistState`. Uses M6 `BarrierCompletionEdge` + program order;
zero `CountingEdge`s! -/
theorem drf (p : Params) (cap : p.FitsCapacity) (width : 0 < p.H)
    (reach : ShmemReach) (w : CellWrites) (init : DistState) :
    DRF (launch p reach w) init := by
  intro sched f run
  obtain ⟨stage, inv⟩ := inv_of_run cap width run
  rintro ⟨i, j, x, y, q, k, k', m, m', hij, hxi, hyj, hax, hay, hwrite, _, hnoHB⟩
  have classify : ∀ (idx : Nat) (o : Occurrence) (kind : AccessKind) (mode : Mode),
      f.history[idx]? = some o → o.access q kind mode →
      (∃ r : Fin p.W, o = Occurrence.segment (rankAgent r) (p.copyAllReads r) (p.copyAllWrites r "output") ∧
        ((kind = AccessKind.load ∧ q ∈ p.copyAllReads r) ∨ (kind = AccessKind.store ∧ q ∈ p.copyAllWrites r "output")) ∧
        2 * p.W + 5 ≤ stage r ∧
        ∃ jw < idx, f.history[jw]? = some (Occurrence.issued (rankAgent r) ⟨rankAgent r, waitEv p.W, .noValue⟩)) ∨
      (∃ s' d' : Fin p.W, ∃ st < idx, o = Occurrence.delivered (rankAgent s') (p.putTransfer s' d') st ∧
        ((kind = AccessKind.store ∧ ∃ kk < p.count s' d' * p.H, q = p.recvCell s' d' kk) ∨
         (kind = AccessKind.load ∧ ∃ kk < p.count s' d' * p.H, q = p.sendCell s' d' kk))) := by
    intro idx o kind mode hidx hacc
    rcases inv.histShape idx o hidx with ⟨r, rfl⟩ | ⟨r, rfl, hst, jw, hjwlt, hjw⟩ |
        ⟨r, d, rfl, _⟩ | ⟨r, rfl, _⟩ | ⟨r, rfl, _⟩ | ⟨r, rfl, _⟩ | ⟨s', d', st, hstlt, rfl, _, _⟩
    · cases kind <;> cases mode <;> simp [Occurrence.access] at hacc
    · cases kind <;> cases mode <;> simp [Occurrence.access] at hacc
      · exact Or.inl ⟨r, rfl, Or.inl ⟨rfl, hacc⟩, hst, jw, hjwlt, hjw⟩
      · exact Or.inl ⟨r, rfl, Or.inr ⟨rfl, hacc⟩, hst, jw, hjwlt, hjw⟩
    · simp [Occurrence.access, Event.accesses, Params.putTransfer] at hacc
    · simp [Occurrence.access, arriveEv, Event.accesses, Bump.accesses, barCounter] at hacc
    · simp [Occurrence.access, waitEv, Event.accesses, barCounter] at hacc
    · simp [Occurrence.access, waitEv, Event.accesses, barCounter] at hacc
    · simp only [Occurrence.access, Event.accesses, Params.putTransfer, List.mem_append,
        List.mem_map, List.mem_range, Option.map_some, Option.getD_some, Bump.accesses,
        List.not_mem_nil, or_false] at hacc
      rcases hacc with ⟨_, ⟨kk, hkk, rfl⟩, heq⟩ | hsrc
      · cases heq; exact Or.inr ⟨s', d', st, hstlt, rfl, Or.inl ⟨rfl, kk, hkk, rfl⟩⟩
      · simp only [↓reduceIte, List.mem_map, List.mem_range] at hsrc
        rcases hsrc with ⟨_, ⟨kk, hkk, rfl⟩, heq⟩
        cases heq; exact Or.inr ⟨s', d', st, hstlt, rfl, Or.inr ⟨rfl, kk, hkk, rfl⟩⟩
  have hcx := classify i x k m hxi hax
  have hcy := classify j y k' m' hyj hay
  have hOrder : ∀ (s' d' : Fin p.W) (kk : Nat) (hkk : kk < p.count s' d' * p.H)
      (idel st jcopy jw : Nat),
      f.history[idel]? = some (.delivered (rankAgent s') (p.putTransfer s' d') st) →
      f.history[jcopy]? = some (.segment (rankAgent d') (p.copyAllReads d') (p.copyAllWrites d' "output")) →
      2 * p.W + 5 ≤ stage d' →
      jw < jcopy →
      f.history[jw]? = some (.issued (rankAgent d') ⟨rankAgent d', waitEv p.W, .noValue⟩) →
      idel < jcopy ∧ HB (launch p reach w) f.history (p.recvCell s' d' kk) idel jcopy := by
    intro s' d' kk hkk idel st jcopy jw hdel hseg hst5 hjwlt hjw
    have hpos : 0 < p.count s' d' := by
      by_contra h0; have : p.count s' d' = 0 := by omega
      rw [this, Nat.zero_mul] at hkk; omega
    obtain ⟨jw', hjw', hall⟩ := inv.midWaitedWitness d' (by omega)
    have hjwEq : jw' = jw := inv.midWaitUnique jw' jw d' hjw' hjw
    subst hjwEq
    obtain ⟨ra, hraj, hra, ha1, _, hdels⟩ := hall s'
    obtain ⟨idel', st', hst'lt, hidel'lt, _, hdel'⟩ := hdels d'
    have hidelEq : idel = idel' := inv.delivUnique idel idel' s' d' st st' hpos hdel hdel'
    subst hidelEq
    have hstEq : st = st' := by
      rw [hdel] at hdel'; exact (Occurrence.delivered.inj (Option.some.inj hdel')).2.2
    subst hstEq
    have hround : RoundEdge (launch p reach w) f.history (p.recvCell s' d' kk) ra jw' := by
      refine ⟨barCounter, rankAgent s', rankAgent d', .shmem .release, .shmem .acquire,
        participants p.W, 1, trivial, by simp [launch], participants_nodup p.W,
        mem_participants_iff.mpr ⟨s', rfl⟩, mem_participants_iff.mpr ⟨d', rfl⟩,
        rfl, Nat.zero_lt_one, hraj, ?_, ?_, ?_, ?_, ?_⟩
      · rw [hra]; rfl
      · rw [hjw']; simp [waitEv, participants_length, Occurrence.event?]
      · intro occ hocc ae hae b hb hbc
        have hmemH : occ ∈ f.history := List.mem_of_mem_take hocc
        have hmemT : ae ∈ f.toMachine.trace := List.mem_filterMap.mpr ⟨occ, hmemH, hae⟩
        obtain ⟨⟨r'', hr''⟩, _⟩ := inv_only_arrive_bumps inv ae hmemT b hb hbc
        refine ⟨mem_participants_iff.mpr ⟨r'', hr''⟩, ?_⟩
        obtain ⟨idx, hidx, rfl⟩ := List.mem_iff_getElem.mp hmemH
        have hidx' : f.history[idx]? = some f.history[idx] := List.getElem?_eq_getElem hidx
        rcases inv.histShape idx _ hidx' with ⟨_, heq⟩ | ⟨_, heq, _⟩ | ⟨_, _, heq, _⟩ |
            ⟨_, heq, _⟩ | ⟨_, heq, _⟩ | ⟨_, heq, _⟩ | ⟨_, _, _, _, heq, _, _⟩
        all_goals rw [heq] at hae; simp only [Occurrence.event?, Option.mem_def, Option.some.injEq] at hae
        · cases hae
        · cases hae
        · subst hae; simp [Event.bump?] at hb
        · subst hae; rfl
        · subst hae; simp [waitEv, Event.bump?] at hb
        · subst hae; simp [waitEv, Event.bump?] at hb
        · subst hae; simp [Event.bump?, Params.putTransfer] at hb; subst hb; simp [barCounter] at hbc
      · refine ⟨ha1, fun who hwho => ?_⟩
        obtain ⟨s'', rfl⟩ := mem_participants_iff.mp hwho
        obtain ⟨_, _, _, _, hs''a, _⟩ := hall s''
        exact hs''a
      · simp only [Mode.Pairs, MemOrder.releases, MemOrder.acquires, true_and]
        exact Or.inr rfl
    have hBCE : BarrierCompletionEdge (launch p reach w) f.history (p.recvCell s' d' kk) idel jw' :=
      ⟨rankAgent s', p.putTransfer s' d', st, ra, 1, .release, hdel, Nat.lt_trans hst'lt hidel'lt,
        by rw [hra]; rfl, hround⟩
    have hD1 : DirectHB (launch p reach w) f.history (p.recvCell s' d' kk) idel jw' :=
      ⟨_, _, hdel, hjw', Nat.lt_trans hidel'lt hraj,
        Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl hBCE)))))⟩
    have hD2 : DirectHB (launch p reach w) f.history (p.recvCell s' d' kk) jw' jcopy :=
      ⟨_, _, hjw', hseg, hjwlt, Or.inl ⟨rankAgent d', rfl, rfl⟩⟩
    exact ⟨Nat.lt_trans (Nat.lt_trans hidel'lt hraj) hjwlt, HB.trans (.single hD1) (.single hD2)⟩
  rcases hcx with ⟨rx, rfl, hrx, hstx, jwx, hjwxlt, hjwx⟩ | ⟨sx, dx, stx, _, rfl, hdx⟩
  · rcases hcy with ⟨ry, rfl, hry, hsty, jwy, hjwylt, hjwy⟩ | ⟨sy, dy, sty, _, rfl, hdy⟩
    · have hsameR : rx = ry := by
        rcases hrx with ⟨_, ⟨s₁, i₁, hi₁, j₁, hj₁, hq1⟩⟩ | ⟨_, ⟨s₁, i₁, hi₁, j₁, hj₁, hq1⟩⟩ <;>
        rcases hry with ⟨_, ⟨s₂, i₂, hi₂, j₂, hj₂, hq2⟩⟩ | ⟨_, ⟨s₂, i₂, hi₂, j₂, hj₂, hq2⟩⟩
        all_goals
          have hsp := congrArg Addr.space (hq1.symm.trans hq2)
          exact Fin.ext (Space.global.inj hsp)
      subst hsameR
      have hneW : (p.copyAllWrites rx "output").Nonempty := by
        rcases hrx with ⟨_, ⟨s₁, i₁, hi₁, j₁, hj₁, _⟩⟩ | ⟨_, hq1⟩
        · exact ⟨_, s₁, i₁, hi₁, j₁, hj₁, rfl⟩
        · exact ⟨q, hq1⟩
      have hij' := inv.copyUnique i j rx hneW hxi hyj
      omega
    · rcases hrx with ⟨rfl, ⟨s₁, i₁, hi₁, j₁, hj₁, hq1⟩⟩ | ⟨rfl, ⟨s₁, i₁, hi₁, j₁, hj₁, hq1⟩⟩
      · rcases hdy with ⟨rfl, kk, hkk, hq2⟩ | ⟨rfl, kk, hkk, hq2⟩
        · have heq := hq1.symm.trans hq2
          have hcell : recvAddr rx ((s₁.val * p.M + i₁) * p.H + j₁) = p.recvCell s₁ rx (i₁ * p.H + j₁) := by
            simp only [Params.recvCell, recvAddr]; congr 1; rw [Nat.add_mul, Nat.add_assoc]
          rw [hcell] at heq
          have hk1 : i₁ * p.H + j₁ < p.count s₁ rx * p.H :=
            lt_of_lt_of_le (show i₁ * p.H + j₁ < (i₁ + 1) * p.H by rw [Nat.succ_mul]; omega)
              (Nat.mul_le_mul_right p.H hi₁)
          obtain ⟨rfl, rfl, rfl⟩ := p.recvCell_disjoint cap width hk1 hkk heq
          have ⟨hji, _⟩ := hOrder s₁ rx (i₁ * p.H + j₁) hk1 j sty i jwx hyj hxi hstx hjwxlt hjwx
          omega
        · have hreg := congrArg Addr.region (hq1.symm.trans hq2)
          simp [recvAddr, Params.sendCell, sendAddr] at hreg
      · rcases hdy with ⟨rfl, kk, hkk, hq2⟩ | ⟨rfl, kk, hkk, hq2⟩
        · have hreg := congrArg Addr.region (hq1.symm.trans hq2)
          simp [regAddr, Params.recvCell, recvAddr] at hreg
        · have hreg := congrArg Addr.region (hq1.symm.trans hq2)
          simp [regAddr, Params.sendCell, sendAddr] at hreg
  · rcases hcy with ⟨ry, rfl, hry, hsty, jwy, hjwylt, hjwy⟩ | ⟨sy, dy, sty, _, rfl, hdy⟩
    · rcases hdx with ⟨rfl, kk, hkk, hq1⟩ | ⟨rfl, kk, hkk, hq1⟩
      · rcases hry with ⟨rfl, ⟨s₂, i₂, hi₂, j₂, hj₂, hq2⟩⟩ | ⟨rfl, ⟨s₂, i₂, hi₂, j₂, hj₂, hq2⟩⟩
        · have heq := hq1.symm.trans hq2
          have hcell : recvAddr ry ((s₂.val * p.M + i₂) * p.H + j₂) = p.recvCell s₂ ry (i₂ * p.H + j₂) := by
            simp only [Params.recvCell, recvAddr]; congr 1; rw [Nat.add_mul, Nat.add_assoc]
          rw [hcell] at heq
          have hk2 : i₂ * p.H + j₂ < p.count s₂ ry * p.H :=
            lt_of_lt_of_le (show i₂ * p.H + j₂ < (i₂ + 1) * p.H by rw [Nat.succ_mul]; omega)
              (Nat.mul_le_mul_right p.H hi₂)
          obtain ⟨rfl, rfl, rfl⟩ := p.recvCell_disjoint cap width hkk hk2 heq
          have ⟨_, hhb⟩ := hOrder sx dx (i₂ * p.H + j₂) hk2 i stx j jwy hxi hyj hsty hjwylt hjwy
          rw [hq1] at hnoHB
          exact hnoHB hhb
        · have hreg := congrArg Addr.region (hq1.symm.trans hq2)
          simp [Params.recvCell, recvAddr, regAddr] at hreg
      · rcases hry with ⟨rfl, ⟨s₂, i₂, hi₂, j₂, hj₂, hq2⟩⟩ | ⟨rfl, ⟨s₂, i₂, hi₂, j₂, hj₂, hq2⟩⟩
        · have hreg := congrArg Addr.region (hq1.symm.trans hq2)
          simp [Params.sendCell, sendAddr, recvAddr] at hreg
        · have hreg := congrArg Addr.region (hq1.symm.trans hq2)
          simp [Params.sendCell, sendAddr, regAddr] at hreg
    · rcases hdx with ⟨rfl, k₁, hk₁, hq1⟩ | ⟨rfl, k₁, hk₁, hq1⟩
      · rcases hdy with ⟨rfl, k₂, hk₂, hq2⟩ | ⟨rfl, k₂, hk₂, hq2⟩
        · obtain ⟨rfl, rfl, rfl⟩ := p.recvCell_disjoint cap width hk₁ hk₂ (hq1.symm.trans hq2)
          have hpos : 0 < p.count sx dx := by
            by_contra h0; have : p.count sx dx = 0 := by omega
            rw [this, Nat.zero_mul] at hk₁; omega
          have hij' := inv.delivUnique i j sx dx stx sty hpos hxi hyj
          omega
        · have hreg := congrArg Addr.region (hq1.symm.trans hq2)
          simp [Params.recvCell, recvAddr, Params.sendCell, sendAddr] at hreg
      · rcases hdy with ⟨rfl, k₂, hk₂, hq2⟩ | ⟨rfl, k₂, hk₂, hq2⟩
        · have hreg := congrArg Addr.region (hq1.symm.trans hq2)
          simp [Params.sendCell, sendAddr, Params.recvCell, recvAddr] at hreg
        · simp [AccessKind.writes] at hwrite

/-- Every reachable configuration is fault-free (`¬ Fault`). -/
theorem no_fault (p : Params) (cap : p.FitsCapacity) (width : 0 < p.H)
    (reach : ShmemReach) (w : CellWrites) (init : DistState) {sched : Schedule} {f : Config PC}
    (run : Run (launch p reach w) ((launch p reach w).initial init) sched f) :
    ¬ Fault (launch p reach w) f := by
  obtain ⟨stage, inv⟩ := inv_of_run cap width run
  rintro (⟨a, cursor, hpc, hnoStep, hcond⟩ | ⟨o, ho, hpf⟩)
  · have hmem : a ∈ participants p.W := by
      by_contra hnot
      rw [inv.pcOther a hnot] at hpc; cases hpc
    obtain ⟨r, rfl⟩ := mem_participants_iff.mp hmem
    rw [inv.pcRank r] at hpc
    cases cursor with
    | ready pc =>
      have hcases := cursorOfStage_ready_cases hpc
      by_cases hcopy : stage r = 2 * p.W + 4
      · have hpcEq : pc = .copyAll := by
          rcases hcases with ⟨h1, _, _⟩ | ⟨h1, _⟩ | ⟨h1, _⟩ | ⟨_, rfl⟩ | ⟨h1, _⟩ | ⟨h1, _⟩ <;> try omega
          rfl
        subst hpcEq
        have hallMid := inv_midArrived_of_midWaited inv (r := r) (by omega)
        have hnil := inv_no_pending_when_all_midArrived inv hallMid
        apply hnoStep
        refine ⟨_, step.segment (a := rankAgent r) (pc := .copyAll) (seg := p.copyAllSeg r "output")
          (mem := p.copyAllState r "output" f.mem) (by rw [inv.pcRank r]; exact hpc)
          (by rw [launch_program_rank]; rfl) rfl ?_ rfl⟩
        intro q hq
        refine ⟨?_, inv_not_inFlight_of_pending_nil inv hnil q⟩
        rcases hq with ⟨_, _, _, _, _, rfl⟩ | ⟨_, _, _, _, _, rfl⟩
        · exact ⟨trivial, Or.inl rfl⟩
        · exact ⟨trivial, Or.inl rfl⟩
      · have hseg : ((launch p reach w).program (rankAgent r)).segment pc = idleSeg (rankAgent r) := by
          rw [launch_program_rank]
          rcases hcases with ⟨_, _, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨h4, _⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩
          · rfl
          · rfl
          · rfl
          · exact absurd h4 hcopy
          · rfl
          · rfl
        apply hnoStep
        refine ⟨_, step.segment (a := rankAgent r) (pc := pc) (seg := idleSeg (rankAgent r))
          (mem := f.mem) (by rw [inv.pcRank r]; exact hpc) hseg.symm rfl ?_ rfl⟩
        intro q hq; simp [idleSeg] at hq
    | waiting h t k =>
      obtain ⟨rfl, hcases⟩ := cursorOfStage_waiting_cases hpc
      have hown : ∀ x ∈ ([h] : List Emission), x.actor.within (rankAgent r) := by
        intro x hx; simp only [List.mem_singleton] at hx; subst hx
        rcases hcases with ⟨_, _, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩
        all_goals rfl
      rcases hcases with ⟨hlt, hodd, rfl, rfl⟩ | ⟨h2w1, rfl, rfl⟩ | ⟨h2w3, rfl, rfl⟩ |
          ⟨h2w5, rfl, rfl⟩ | ⟨h2w7, rfl, rfl⟩
      · apply hnoStep
        refine ⟨_, step.fire (by rw [inv.pcRank r]; exact hpc) hown
          (.cons ?_ ?_ ?_ (.initiate (rankAgent r) _ (p.putTransfer_lengths r _)) (.nil _))⟩
        · intro _ _ _ ha; simp [Event.accesses, Params.putTransfer] at ha
        · intro _ _ _ ha; simp [Event.accesses, Params.putTransfer] at ha
        · rintro (⟨_, _, _, _, _, _, _, _, _, _, _, hbad, _⟩ | ⟨⟨_, _, hbad⟩, _⟩) <;> cases hbad
      · by_cases hpend : ∃ o ∈ f.pending, o.owner = rankAgent r ∧ o.transfer.completion.isSome
        · apply hcond
          refine ⟨hown, [], ⟨rankAgent r, arriveEv, .noValue⟩, [], f.toMachine, [], rfl, .nil _, ?_, ?_, ?_⟩
          · intro _ _ _ ha; simp [arriveEv, Event.accesses, Bump.accesses, barCounter] at ha
          · intro _ _ _ ha; simp [arriveEv, Event.accesses, Bump.accesses, barCounter] at ha
          · exact Or.inl (Or.inr ⟨⟨1, .release, rfl⟩, hpend⟩)
        · apply hnoStep
          refine ⟨_, step.fire (by rw [inv.pcRank r]; exact hpc) hown
            (.cons ?_ ?_ ?_ (.bump (rankAgent r) _ (Counter.value (fun _ => 0) f.toMachine.trace barCounter) (fun _ => rfl)) (.nil _))⟩
          · intro _ _ _ ha; simp [arriveEv, Event.accesses, Bump.accesses, barCounter] at ha
          · intro _ _ _ ha; simp [arriveEv, Event.accesses, Bump.accesses, barCounter] at ha
          · rintro (⟨_, _, _, _, _, _, _, _, _, _, _, hbad, hword, _⟩ | ⟨_, hp⟩)
            · simp [arriveEv] at hbad; subst hbad; simp [barCounter] at hword
            · exact hpend hp
      · let cur := Counter.value (fun _ => 0) f.toMachine.trace barCounter
        by_cases hge : p.W ≤ cur
        · apply hnoStep
          refine ⟨_, step.fire (by rw [inv.pcRank r]; exact hpc) hown
            (.cons ?_ ?_ ?_ (.wait (rankAgent r) barCounter .ge p.W (.shmem .acquire) cur rfl hge) (.nil _))⟩
          · intro _ _ _ ha; simp [waitEv, Event.accesses, barCounter] at ha
          · intro _ _ _ ha; simp [waitEv, Event.accesses, barCounter] at ha
          · rintro (⟨_, _, _, _, _, _, _, _, _, _, _, hbad, _⟩ | ⟨⟨_, _, hbad⟩, _⟩) <;> cases hbad
        · apply hcond
          refine ⟨hown, [], ⟨rankAgent r, waitEv p.W, .noValue⟩, [], f.toMachine, [], rfl, .nil _, ?_, ?_, ?_⟩
          · intro _ _ _ ha; simp [waitEv, Event.accesses, barCounter] at ha
          · intro _ _ _ ha; simp [waitEv, Event.accesses, barCounter] at ha
          · exact Or.inr ⟨barCounter, .ge, p.W, .shmem .acquire, cur, rfl, rfl, rfl, hge⟩
      · have hallMid := inv_midArrived_of_midWaited inv (r := r) (by omega)
        have hnil := inv_no_pending_when_all_midArrived inv hallMid
        apply hnoStep
        refine ⟨_, step.fire (by rw [inv.pcRank r]; exact hpc) hown
          (.cons ?_ ?_ ?_ (.bump (rankAgent r) _ (Counter.value (fun _ => 0) f.toMachine.trace barCounter) (fun _ => rfl)) (.nil _))⟩
        · intro _ _ _ ha; simp [arriveEv, Event.accesses, Bump.accesses, barCounter] at ha
        · intro _ _ _ ha; simp [arriveEv, Event.accesses, Bump.accesses, barCounter] at ha
        · rintro (⟨_, _, _, _, _, _, _, _, _, _, _, hbad, hword, _⟩ | ⟨_, _, hmem', _⟩)
          · simp [arriveEv] at hbad; subst hbad; simp [barCounter] at hword
          · rw [hnil] at hmem'; cases hmem'
      · let cur := Counter.value (fun _ => 0) f.toMachine.trace barCounter
        by_cases hge : 2 * p.W ≤ cur
        · apply hnoStep
          refine ⟨_, step.fire (by rw [inv.pcRank r]; exact hpc) hown
            (.cons ?_ ?_ ?_ (.wait (rankAgent r) barCounter .ge (2 * p.W) (.shmem .acquire) cur rfl hge) (.nil _))⟩
          · intro _ _ _ ha; simp [waitEv, Event.accesses, barCounter] at ha
          · intro _ _ _ ha; simp [waitEv, Event.accesses, barCounter] at ha
          · rintro (⟨_, _, _, _, _, _, _, _, _, _, _, hbad, _⟩ | ⟨⟨_, _, hbad⟩, _⟩) <;> cases hbad
        · apply hcond
          refine ⟨hown, [], ⟨rankAgent r, waitEv (2 * p.W), .noValue⟩, [], f.toMachine, [], rfl, .nil _, ?_, ?_, ?_⟩
          · intro _ _ _ ha; simp [waitEv, Event.accesses, barCounter] at ha
          · intro _ _ _ ha; simp [waitEv, Event.accesses, barCounter] at ha
          · exact Or.inr ⟨barCounter, .ge, 2 * p.W, .shmem .acquire, cur, rfl, rfl, rfl, hge⟩
  · obtain ⟨r', d', hown, htr, _, _, _, _, _, _⟩ := inv.pendingValid o ho
    rcases hpf with hacc | ⟨k, q, m, hmem, hdead⟩ | ⟨b, hcomp, _, hnone⟩ | ⟨b, q, hcomp, hword, _⟩
    · rw [hown, htr] at hacc
      exact hacc (p.putTransfer_accessible r' d')
    · rw [htr] at hmem
      simp only [Event.accesses, Params.putTransfer, List.mem_append, List.mem_map,
        List.mem_range, Option.map_some, Option.getD_some, Bump.accesses,
        List.not_mem_nil, or_false] at hmem
      rcases hmem with ⟨_, ⟨_, _, rfl⟩, heq⟩ | hsrc
      · cases heq; exact hdead trivial
      · simp only [↓reduceIte, List.mem_map, List.mem_range] at hsrc
        rcases hsrc with ⟨_, ⟨_, _, rfl⟩, heq⟩
        cases heq; exact hdead trivial
    · rw [htr] at hcomp; simp only [Params.putTransfer, Option.some.injEq] at hcomp
      subst hcomp; simp [Machine.count?] at hnone
    · rw [htr] at hcomp; simp only [Params.putTransfer, Option.some.injEq] at hcomp
      subst hcomp; cases hword

private theorem progress_step {p : Params} (cap : p.FitsCapacity) (width : 0 < p.H)
    {reach : ShmemReach} {w : CellWrites} {init : DistState}
    {stage : Fin p.W → Nat} {f : Config PC}
    (inv : StateInv p reach init stage f) (hnotDone : ¬ Complete f) :
    ∃ c g, step (launch p reach w) f c g ∧
      ∃ stage', StateInv p reach init stage' g ∧ workMeasure p stage' g < workMeasure p stage f := by
  cases hp : f.pending with
  | cons o rest =>
    have hoMem : o ∈ f.pending := by rw [hp]; exact List.mem_cons_self
    obtain ⟨r₀, d₀, hown, htrO, _, _, _, _, _, _⟩ := inv.pendingValid o hoMem
    have hst : step (launch p reach w) f (.delivery o.start) _ :=
      step.deliver (pre := []) (post := rest) (o := o)
        (b := ⟨.delivered (rankAgent r₀), .add, 1, .shmem .release⟩)
        (old := Counter.value (fun _ => 0) f.toMachine.trace (.delivered (rankAgent r₀)))
        hp (by rw [htrO]; rfl) (fun _ => rfl)
        (fun prior _ hfb => by rcases hfb with ⟨_, hnbi, _⟩; rw [htrO] at hnbi; cases hnbi)
        (fun _ h => by cases h)
        (by rw [hown, htrO]; exact p.putTransfer_accessible r₀ d₀)
        (fun k q m hacc other hother hmemDst => by
          have hotherMem : other ∈ f.pending := by rw [hp]; exact List.mem_cons_of_mem _ hother
          obtain ⟨r₁, d₁, hown₁, htr₁, _, _, _, _, _, _⟩ := inv.pendingValid other hotherMem
          rw [htr₁] at hmemDst; rw [htrO] at hacc
          simp only [Event.accesses, Params.putTransfer, List.mem_append, List.mem_map,
            List.mem_range, Option.map_some, Option.getD_some, Bump.accesses,
            List.not_mem_nil, or_false] at hacc
          rcases hacc with ⟨_, ⟨kk, hkk, rfl⟩, heq⟩ | hsrc
          · cases heq
            have hne : (r₀, d₀) ≠ (r₁, d₁) := by
              intro hpair; obtain ⟨rfl, rfl⟩ := Prod.mk.inj hpair
              have hpos : 0 < p.count r₀ d₀ := by
                by_contra h0; have : p.count r₀ d₀ = 0 := by omega
                rw [this, Nat.zero_mul] at hkk; omega
              have hsame := inv.pendingNonemptyNodup o hoMem other hotherMem r₀ d₀ hpos hown htrO hown₁ htr₁
              have hnd := inv.pendingStartNodup
              rw [hp, List.map_cons, List.nodup_cons] at hnd
              exact hnd.1 (hsame ▸ List.mem_map_of_mem hother)
            exact p.putTransfer_dst_disjoint cap width hne
              (by simp only [Params.putTransfer, List.mem_map, List.mem_range]; exact ⟨kk, hkk, rfl⟩)
              hmemDst
          · simp only [↓reduceIte, List.mem_map, List.mem_range] at hsrc
            rcases hsrc with ⟨_, ⟨kk, hkk, rfl⟩, heq⟩; cases heq
            exact p.putTransfer_src_ne_dst
              (by simp only [Params.putTransfer, List.mem_map, List.mem_range]; exact ⟨kk, hkk, rfl⟩)
              hmemDst)
    obtain ⟨stage', inv', hlt⟩ := inv_step cap width inv hst
    exact ⟨.delivery o.start, _, hst, stage', inv', hlt⟩
  | nil =>
    have hexIncomplete : ∃ r : Fin p.W, stage r < 2 * p.W + 9 := by
      by_contra hall
      apply hnotDone
      refine ⟨fun a => ?_, fun o ho => by rw [hp] at ho; cases ho⟩
      by_cases hmem : a ∈ participants p.W
      · obtain ⟨r, rfl⟩ := mem_participants_iff.mp hmem
        have hge : 2 * p.W + 9 ≤ stage r := Nat.le_of_not_lt (fun h => hall ⟨r, h⟩)
        have heq : stage r = 2 * p.W + 9 := Nat.le_antisymm (inv.stageLe r) hge
        rw [inv.pcRank r, (cursorOfStage_none_iff (inv.stageLe r)).mpr heq]
      · exact inv.pcOther a hmem
    obtain ⟨r₀, hr₀⟩ := hexIncomplete
    have hmin : ∃ r : Fin p.W, stage r < 2 * p.W + 9 ∧ ∀ r' : Fin p.W, stage r ≤ stage r' := by
      suffices ∀ (xs : List (Fin p.W)), xs ≠ [] → ∃ r ∈ xs, ∀ r' ∈ xs, stage r ≤ stage r' by
        obtain ⟨r, _, hle⟩ := this (List.finRange p.W) (by intro h; have := List.mem_finRange r₀; rw [h] at this; cases this)
        exact ⟨r, lt_of_le_of_lt (hle r₀ (List.mem_finRange r₀)) hr₀, fun r' => hle r' (List.mem_finRange r')⟩
      intro xs hxs
      induction xs with
      | nil => exact absurd rfl hxs
      | cons x xs ih =>
        cases xs with
        | nil => exact ⟨x, List.mem_cons_self, fun r' hr' => by simp at hr'; subst hr'; exact Nat.le_refl _⟩
        | cons y ys =>
          obtain ⟨m, hm, hle⟩ := ih (by simp)
          by_cases hxm : stage x ≤ stage m
          · refine ⟨x, List.mem_cons_self, fun r' hr' => ?_⟩
            rcases List.mem_cons.mp hr' with rfl | hr''
            · exact Nat.le_refl _
            · exact Nat.le_trans hxm (hle r' hr'')
          · refine ⟨m, List.mem_cons_of_mem _ hm, fun r' hr' => ?_⟩
            rcases List.mem_cons.mp hr' with rfl | hr''
            · omega
            · exact hle r' hr''
    obtain ⟨r, hrlt, hrmin⟩ := hmin
    have hstep_r : ∃ g, step (launch p reach w) f (.agent (rankAgent r)) g := by
      have hpc := inv.pcRank r
      cases hcur : cursorOfStage p r (stage r) with
      | none =>
        have := (cursorOfStage_none_iff (inv.stageLe r)).mp hcur; omega
      | some cur =>
        rw [hcur] at hpc
        cases cur with
        | ready pc =>
          have hcases := cursorOfStage_ready_cases hcur
          by_cases hcopy : stage r = 2 * p.W + 4
          · have hpcEq : pc = .copyAll := by
              rcases hcases with ⟨h1, _, _⟩ | ⟨h1, _⟩ | ⟨h1, _⟩ | ⟨_, rfl⟩ | ⟨h1, _⟩ | ⟨h1, _⟩ <;> try omega
              rfl
            subst hpcEq
            refine ⟨_, step.segment (mem := p.copyAllState r "output" f.mem) hpc (by rw [launch_program_rank]) rfl ?_ rfl⟩
            intro q hq
            refine ⟨?_, inv_not_inFlight_of_pending_nil inv hp q⟩
            rcases hq with ⟨_, _, _, _, _, rfl⟩ | ⟨_, _, _, _, _, rfl⟩ <;> exact ⟨trivial, Or.inl rfl⟩
          · have hseg : ((launch p reach w).program (rankAgent r)).segment pc = idleSeg (rankAgent r) := by
              rw [launch_program_rank]
              rcases hcases with ⟨_, _, rfl⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩ | ⟨h4, _⟩ | ⟨_, rfl⟩ | ⟨_, rfl⟩
              · rfl
              · rfl
              · rfl
              · exact absurd h4 hcopy
              · rfl
              · rfl
            refine ⟨_, step.segment hpc hseg.symm rfl (fun q hq => by simp [idleSeg] at hq) rfl⟩
        | waiting h t k =>
          obtain ⟨rfl, hcases⟩ := cursorOfStage_waiting_cases hcur
          have hown : ∀ x ∈ ([h] : List Emission), x.actor.within (rankAgent r) := by
            intro x hx; simp only [List.mem_singleton] at hx; subst hx
            rcases hcases with ⟨_, _, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩
            all_goals rfl
          rcases hcases with ⟨hlt, hodd, rfl, rfl⟩ | ⟨h2w1, rfl, rfl⟩ | ⟨h2w3, rfl, rfl⟩ |
              ⟨h2w5, rfl, rfl⟩ | ⟨h2w7, rfl, rfl⟩
          · refine ⟨_, step.fire hpc hown
              (.cons (fun _ _ _ ha => by simp [Event.accesses, Params.putTransfer] at ha)
                     (fun _ _ _ ha => by simp [Event.accesses, Params.putTransfer] at ha)
                     (by rintro (⟨_, _, _, _, _, _, _, _, _, _, _, hbad, _⟩ | ⟨⟨_, _, hbad⟩, _⟩) <;> cases hbad)
                     (.initiate (rankAgent r) _ (p.putTransfer_lengths r _)) (.nil _))⟩
          · refine ⟨_, step.fire hpc hown
              (.cons (fun _ _ _ ha => by simp [arriveEv, Event.accesses, Bump.accesses, barCounter] at ha)
                     (fun _ _ _ ha => by simp [arriveEv, Event.accesses, Bump.accesses, barCounter] at ha)
                     (by rintro (⟨_, _, _, _, _, _, _, _, _, _, _, hbad, hword, _⟩ | ⟨_, _, hmem', _⟩)
                         · simp [arriveEv] at hbad; subst hbad; simp [barCounter] at hword
                         · rw [hp] at hmem'; cases hmem')
                     (.bump (rankAgent r) _ (Counter.value (fun _ => 0) f.toMachine.trace barCounter) (fun _ => rfl)) (.nil _))⟩
          · have hgeW : p.W ≤ Counter.value (fun _ => 0) f.toMachine.trace barCounter := by
              rw [inv.barCount]
              have hge1 : ∀ r' : Fin p.W, 1 ≤ stageArrivals p.W (stage r') := fun r' => by
                have := hrmin r'; unfold stageArrivals; split_ifs <;> omega
              have hsum1 : ∀ (xs : List (Fin p.W)), xs.length ≤ (xs.map (fun r' => stageArrivals p.W (stage r'))).sum := by
                intro xs; induction xs with
                | nil => simp
                | cons x xs ih => simp only [List.map_cons, List.sum_cons, List.length_cons]; have := hge1 x; omega
              simpa [List.length_finRange] using hsum1 (List.finRange p.W)
            refine ⟨_, step.fire hpc hown
              (.cons (fun _ _ _ ha => by simp [waitEv, Event.accesses, barCounter] at ha)
                     (fun _ _ _ ha => by simp [waitEv, Event.accesses, barCounter] at ha)
                     (by rintro (⟨_, _, _, _, _, _, _, _, _, _, _, hbad, _⟩ | ⟨⟨_, _, hbad⟩, _⟩) <;> cases hbad)
                     (.wait (rankAgent r) barCounter .ge p.W (.shmem .acquire) _ rfl hgeW) (.nil _))⟩
          · refine ⟨_, step.fire hpc hown
              (.cons (fun _ _ _ ha => by simp [arriveEv, Event.accesses, Bump.accesses, barCounter] at ha)
                     (fun _ _ _ ha => by simp [arriveEv, Event.accesses, Bump.accesses, barCounter] at ha)
                     (by rintro (⟨_, _, _, _, _, _, _, _, _, _, _, hbad, hword, _⟩ | ⟨_, _, hmem', _⟩)
                         · simp [arriveEv] at hbad; subst hbad; simp [barCounter] at hword
                         · rw [hp] at hmem'; cases hmem')
                     (.bump (rankAgent r) _ (Counter.value (fun _ => 0) f.toMachine.trace barCounter) (fun _ => rfl)) (.nil _))⟩
          · have hge2W : 2 * p.W ≤ Counter.value (fun _ => 0) f.toMachine.trace barCounter := by
              rw [inv.barCount]
              have hge2 : ∀ r' : Fin p.W, stageArrivals p.W (stage r') = 2 := fun r' => by
                have := hrmin r'; unfold stageArrivals; split_ifs <;> omega
              rw [sum_finRange_eq _ (fun _ => 2) hge2]
              have : ∀ (xs : List (Fin p.W)), (xs.map (fun _ => 2)).sum = 2 * xs.length := by
                intro xs; induction xs with
                | nil => simp
                | cons _ xs ih => simp; omega
              rw [this, List.length_finRange]
            refine ⟨_, step.fire hpc hown
              (.cons (fun _ _ _ ha => by simp [waitEv, Event.accesses, barCounter] at ha)
                     (fun _ _ _ ha => by simp [waitEv, Event.accesses, barCounter] at ha)
                     (by rintro (⟨_, _, _, _, _, _, _, _, _, _, _, hbad, _⟩ | ⟨⟨_, _, hbad⟩, _⟩) <;> cases hbad)
                     (.wait (rankAgent r) barCounter .ge (2 * p.W) (.shmem .acquire) _ rfl hge2W) (.nil _))⟩
    obtain ⟨g, hst⟩ := hstep_r
    obtain ⟨stage', inv', hlt⟩ := inv_step cap width inv hst
    exact ⟨.agent (rankAgent r), g, hst, stage', inv', hlt⟩

private theorem complete_from_inv {p : Params} (cap : p.FitsCapacity) (width : 0 < p.H)
    {reach : ShmemReach} {w : CellWrites} {init : DistState} :
    ∀ n (stage : Fin p.W → Nat) (f : Config PC),
      StateInv p reach init stage f → workMeasure p stage f ≤ n →
      ∃ rest g, Run (launch p reach w) f rest g ∧ Complete g := by
  intro n
  induction n with
  | zero =>
    intro stage f inv hle
    by_cases hdone : Complete f
    · exact ⟨[], f, .nil f, hdone⟩
    · obtain ⟨_, _, _, _, _, hlt⟩ := progress_step cap width (w := w) inv hdone
      omega
  | succ n ih =>
    intro stage f inv hle
    by_cases hdone : Complete f
    · exact ⟨[], f, .nil f, hdone⟩
    · obtain ⟨c, g, hst, stage', inv', hlt⟩ := progress_step cap width (w := w) inv hdone
      obtain ⟨rest, fin, hrun, hfin⟩ := ih stage' g inv' (by omega)
      exact ⟨c :: rest, fin, .cons hst hrun, hfin⟩

/-- Signed progress from every reachable finite prefix (`CanCompleteFromEveryPrefix`). -/
theorem can_complete_from_every_prefix (p : Params) (cap : p.FitsCapacity) (width : 0 < p.H)
    (reach : ShmemReach) (w : CellWrites) (init : DistState) :
    CanCompleteFromEveryPrefix (launch p reach w) init := by
  intro sched f run
  obtain ⟨stage, inv⟩ := inv_of_run cap width run
  exact complete_from_inv cap width (workMeasure p stage f) stage f inv (Nat.le_refl _)

/-- Existential race-free completion (`Completes`). -/
theorem completes (p : Params) (cap : p.FitsCapacity) (width : 0 < p.H)
    (reach : ShmemReach) (w : CellWrites) (init : DistState) :
    Completes (launch p reach w) init := by
  obtain ⟨sched, fin, hrun, hdone⟩ :=
    can_complete_from_every_prefix p cap width reach w init [] _ (.nil _)
  exact ⟨sched, fin, hrun, hdone, drf p cap width reach w init sched fin hrun⟩

/-- Complete postcondition of single-call repaired D1:
1. Signed S7 `AllToAllV p.compactLayout` on final `"output"`;
2. Signed S7 `AllToAllV p.slottedLayout` on intermediate `"recv_buf"`;
3. Exact physical cell equality on every covered `"output"` and `"recv_buf"` cell;
4. Exact frame on every untouched cell (including `"send_buf"` and all uncovered rows/regions). -/
def Post (p : Params) (init : DistState) (f : Config PC) : Prop :=
  AllToAllV p.compactLayout (tensor (H := p.H) init "send_buf") (tensor (H := p.H) f.mem "output") ∧
  AllToAllV p.slottedLayout (tensor (H := p.H) init "send_buf") (tensor (H := p.H) f.mem "recv_buf") ∧
  (∀ s d : Fin p.W, ∀ i < p.count s d, ∀ j : Fin p.H,
    f.mem.cell (outAddr d ((p.recvOffset d s + i) * p.H + j.val)) =
      init.cell (sendAddr s ((p.sendOffset s d + i) * p.H + j.val))) ∧
  (∀ s d : Fin p.W, ∀ i < p.count s d, ∀ j : Fin p.H,
    f.mem.cell (recvAddr d ((s.val * p.M + i) * p.H + j.val)) =
      init.cell (sendAddr s ((p.sendOffset s d + i) * p.H + j.val))) ∧
  (∀ q : Addr,
    (∀ s d : Fin p.W, ∀ k < p.count s d * p.H, q ≠ p.recvCell s d k) →
    (∀ d s : Fin p.W, ∀ i < p.count s d, ∀ j < p.H,
      q ≠ outAddr d ((p.recvOffset d s + i) * p.H + j)) →
    f.mem.cell q = init.cell q)

/-- Full S4 + S7 judgment `ImplementsAll` for single-call repaired D1 across EVERY
completed schedule, arbitrary `p : Params` (`0 < p.H`, `p.FitsCapacity`), arbitrary
`reach : ShmemReach` (including `.ownRank`), arbitrary `w : CellWrites`, and arbitrary `init`. -/
theorem implements_all (p : Params) (cap : p.FitsCapacity) (width : 0 < p.H)
    (reach : ShmemReach) (w : CellWrites) (init : DistState) :
    ImplementsAll (launch p reach w) init (Post p init) := by
  refine ⟨⟨sound p cap width reach w, drf p cap width reach w init,
    fun _ _ run => no_fault p cap width reach w init run⟩, ?_⟩
  intro sched f run hdone
  obtain ⟨stage, inv⟩ := inv_of_run cap width run
  have hstDone : ∀ r : Fin p.W, stage r = 2 * p.W + 9 := fun r => by
    have hpc := hdone.1 (rankAgent r)
    rw [inv.pcRank r] at hpc
    exact (cursorOfStage_none_iff (inv.stageLe r)).mp hpc
  have hallDeliv : ∀ s d : Fin p.W, RouteDelivered p f.history s d := fun s d => by
    obtain ⟨_, _, _, hdels⟩ := inv.midArrivedWitness s (by rw [hstDone s]; omega)
    obtain ⟨idel, st, _, _, _, hdel⟩ := hdels d
    exact ⟨idel, st, hdel⟩
  have hOutPhys : ∀ s d : Fin p.W, ∀ i < p.count s d, ∀ j : Fin p.H,
      f.mem.cell (outAddr d ((p.recvOffset d s + i) * p.H + j.val)) =
        init.cell (sendAddr s ((p.sendOffset s d + i) * p.H + j.val)) := by
    intro s d i hi j
    rw [inv.memOut d s i hi j.val j.isLt, if_pos (by rw [hstDone d]; omega)]
    simp only [Params.sendCell, sendAddr]
    congr 1; rw [Nat.add_mul, Nat.add_assoc]
  have hRecvPhys : ∀ s d : Fin p.W, ∀ i < p.count s d, ∀ j : Fin p.H,
      f.mem.cell (recvAddr d ((s.val * p.M + i) * p.H + j.val)) =
        init.cell (sendAddr s ((p.sendOffset s d + i) * p.H + j.val)) := by
    intro s d i hi j
    have hk : i * p.H + j.val < p.count s d * p.H :=
      lt_of_lt_of_le (show i * p.H + j.val < (i + 1) * p.H by rw [Nat.succ_mul]; omega)
        (Nat.mul_le_mul_right p.H hi)
    have hcellEq : recvAddr d ((s.val * p.M + i) * p.H + j.val) = p.recvCell s d (i * p.H + j.val) := by
      simp only [Params.recvCell, recvAddr]; congr 1; rw [Nat.add_mul, Nat.add_assoc]
    rw [hcellEq, inv.memRecv s d (i * p.H + j.val) hk, if_pos (hallDeliv s d)]
    simp only [Params.sendCell, sendAddr]
    congr 1; rw [Nat.add_mul, Nat.add_assoc]
  refine ⟨?_, ?_, hOutPhys, hRecvPhys, inv.memFrame⟩
  · intro s d i hi j
    change ((f.mem.cell (outAddr d ((p.recvOffset d s + i) * p.H + j.val))).readAs .bf16).join.getD 0 =
      ((init.cell (sendAddr s ((p.sendOffset s d + i) * p.H + j.val))).readAs .bf16).join.getD 0
    rw [hOutPhys s d i hi j]
  · intro s d i hi j
    change ((f.mem.cell (recvAddr d ((s.val * p.M + i) * p.H + j.val))).readAs .bf16).join.getD 0 =
      ((init.cell (sendAddr s ((p.sendOffset s d + i) * p.H + j.val))).readAs .bf16).join.getD 0
    rw [hRecvPhys s d i hi j]

#axiomsClean sound
#axiomsClean drf
#axiomsClean no_fault
#axiomsClean can_complete_from_every_prefix
#axiomsClean completes
#axiomsClean implements_all
#print_trust_assumptions sound
#print_trust_assumptions drf
#print_trust_assumptions no_fault
#print_trust_assumptions can_complete_from_every_prefix
#print_trust_assumptions completes
#print_trust_assumptions implements_all

end VeriTile.Bench.MoeAllToAllSingle2D.SingleCall
