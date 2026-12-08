import bench.dist.tutorials.T04.Proofs.Delivered
import bench.dist.tutorials.T04.Proofs.GridSignals
import bench.dist.tutorials.T06.CounterRuns
import VeriTile.Dist.Judgment
import VeriTile.Dist.Slice

/-! Full `W × W` grid completed-schedule S7 proof for repaired K6 (`all_to_all_dispatch_repaired`
and `all_to_all_combine_repaired`), with or without per-CTA issuer quiet (`withQuiet`).

Proves for every `W`, `e`, `M`, `H > 0`, `bank`, `roundCount`, and per-rank expert counts
satisfying slot capacity (`rows e count s d ≤ M`), from any initial state whose signal words
read as natural numbers:

1. `SoundLaunch`, `DRF`, absence of `Fault`, and `ImplementsAll` against the signed S7
   `AllToAllV` specification across all `W × W` routes (raw slotted dispatch, host-packed
   compact dispatch using the delivered int32 headers, host-driven combine, and round-trip).
2. `Completes` (existential race-free completing schedule) and `CanCompleteFromEveryPrefix`
   (deadlock-freedom from every reachable finite prefix).
3. Direct source-lowering bridges to the compiled K6 quotations via `RoutedLaunch.source_data`,
   `RoutedLaunch.source_header`, `GridSignals.grid_pair`, and `GridSignals.b1_source`.
4. Full-grid issuer-quiet ordering (`withQuiet = true`: quiet blocks while any issuer transfer is
   pending and every issuer transfer is already delivered before `SET`) contrasted with the
   unquiet negative witness (`withQuiet = false`: reachable `SET` and reciprocal `EQ` while the
   issuer's payload transfer is still pending). -/

namespace VeriTile.Bench.T04.GridCompleted
open VeriTile.Triton VeriTile.Dist
open Delivered (Route payload headers headerLayout headerRead HeaderInput ReadPrefix)
open HostLayout (before rows compact slotted hostPacked headerWord)
open private runBalance balanced from bench.dist.tutorials.T06.CounterRuns
open private deliverMemory bumpMem from VeriTile.Dist.Exec
open private copy_eq copy_frame copy_hit unique_dest from bench.dist.tutorials.T04.Proofs.Delivered
open private before_mono from bench.dist.tutorials.T04.Proofs.HostLayout
noncomputable section

/-- Parameters of a full `W × W` grid communication projection of repaired K6. -/
structure Params where
  combine : Bool
  withQuiet : Bool
  W : Nat
  e : Nat
  M : Nat
  H : Nat
  bank : Nat
  roundCount : Nat
  count : Nat → Nat → Nat

namespace Params

def layout (p : Params) : AllToAllLayout p.W :=
  if p.combine then (slotted p.W p.e p.M p.count).transpose else slotted p.W p.e p.M p.count

def srcBase (p : Params) : Nat := if p.combine then p.bank * p.W * p.M else 0
def dstBase (p : Params) : Nat := if p.combine then 0 else p.bank * p.W * p.M
def putsThreshold (p : Params) : Nat := if p.combine then 1 else 2

def dataTx (p : Params) (q : Route p.W) : Transfer :=
  Delivered.transfer payload p.layout p.H p.srcBase p.dstBase q

def headerTx (p : Params) (q : Route p.W) : Transfer :=
  Delivered.transfer headers (headerLayout p.W p.e) 1 0 (p.bank * (p.W * p.e + p.W)) q

def ctaOf {W : Nat} (q : Route W) : Cta := ⟨q.1.val, [q.2.val]⟩
def phaseOf {W : Nat} (q : Route W) : Counter := .phase (ctaOf q) 0

def arrive {W : Nat} (q : Route W) : Emission :=
  ⟨Delivered.owner q, .bump ⟨phaseOf q, .add, 1, .atomic .cta .release⟩, .noValue⟩

def atPhase {W : Nat} (q : Route W) (n : Nat) : Emission :=
  ⟨Delivered.owner q, .wait (phaseOf q) .ge n (.atomic .cta .acquire), .noValue⟩

def issue {W : Nat} (q : Route W) (t : Transfer) : Emission :=
  ⟨Delivered.owner q, .initiate t, .noValue⟩

def fence {W : Nat} (q : Route W) : Emission :=
  ⟨Delivered.owner q, .fence (.shmem .release), .noValue⟩

def quietWait (p : Params) (q : Route p.W) : Emission :=
  ⟨GridSignals.elected q.1 q.2,
    .wait (.delivered (Delivered.owner q)) .ge p.putsThreshold (.shmem .acquire), .noValue⟩

def notify (p : Params) (q : Route p.W) : Emission :=
  GridSignals.notify p.bank p.roundCount q.1 q.2

def waitFor (p : Params) (q : Route p.W) : Emission :=
  GridSignals.waitFor p.bank p.roundCount q.1 q.2

/-- Communication plan of CTA `(s, p)` in repaired K6: entry CTA barrier, data put,
optional dispatch header put, NVSHMEM fence, optional b1 issuer quiet, exit CTA barrier,
thread-0 `SET` to peer `p`, and thread-0 `EQ` wait on peer `p`'s signal. -/
def ctaCode (p : Params) (q : Route p.W) : List Emission :=
  [arrive q, atPhase q 1, issue q (p.dataTx q)] ++
  (if p.combine then [] else [issue q (p.headerTx q)]) ++
  [fence q] ++
  (if p.withQuiet then [p.quietWait q] else []) ++
  [arrive q, atPhase q 2, p.notify q, p.waitFor q]

/-- Recover the grid route `(s, p)` from a CTA agent of the `W × W` launch. -/
def agentRoute (W : Nat) : Agent → Option (Route W)
  | .cta ⟨r, [k]⟩ => if h : r < W ∧ k < W then some (⟨r, h.1⟩, ⟨k, h.2⟩) else none
  | _ => none

def plan (p : Params) (a : Agent) : List Emission :=
  match agentRoute p.W a with
  | some q => p.ctaCode q
  | none => []

def symmRegion (r : RegionName) : Bool :=
  ["src", "dst", "splits_src", "splits_dst", "flag"].contains r.name

def launch (p : Params) (w : CellWrites) : Launch Nat where
  program a :=
    ⟨fun _ => ⟨a, some, fun _ => ∅, fun _ => ∅⟩,
     fun pc _ =>
       match (p.plan a)[pc]? with
       | some e => .emitGroup e [] (fun _ => pc + 1)
       | none => .finish⟩
  start a := if (agentRoute p.W a).isSome then some 0 else none
  symm := symmRegion
  reach := .global
  gridRank _ := 1
  abstractInitial _ := 0
  roster
    | .phase c 0 => some [.cta c]
    | _ => none
  cells := w

/-- Every signal word in the selected bank starts initialized as a natural number. -/
def InitializedSignals (p : Params) (init : DistState) : Prop :=
  ∀ q : Route p.W, ∃ v : Nat, (init.cell (GridSignals.word p.bank q.1 q.2)).readAs .nat = some v

/-- Slot-capacity bound ensuring every sender fits in its `M`-row receive slot. -/
def FitsCapacity (p : Params) : Prop :=
  ∀ s d : Fin p.W, rows p.e p.count s d ≤ p.M

theorem layout_wellFormed (p : Params) (cap : p.FitsCapacity) : p.layout.WellFormed := by
  unfold layout
  cases p.combine
  · exact HostLayout.capacity p.W p.e p.M p.count cap
  · exact Delivered.reverse_wellFormed p.W p.e p.M p.count

theorem agentRoute_owner {W : Nat} (q : Route W) : agentRoute W (Delivered.owner q) = some q := by
  rcases q with ⟨s, d⟩
  simp [agentRoute, Delivered.owner, s.isLt, d.isLt]

theorem owner_of_agentRoute {W : Nat} {a : Agent} {q : Route W}
    (h : agentRoute W a = some q) : a = Delivered.owner q := by
  cases a with
  | cta c =>
    rcases c with ⟨r, pids⟩
    cases pids with
    | nil => simp [agentRoute] at h
    | cons k rest =>
      cases rest with
      | nil =>
        simp only [agentRoute] at h
        split at h
        · cases h; rfl
        · cases h
      | cons _ _ => simp [agentRoute] at h
  | _ => simp [agentRoute] at h

theorem owner_inj {W : Nat} {q₁ q₂ : Route W} (h : Delivered.owner q₁ = Delivered.owner q₂) :
    q₁ = q₂ := by
  have h' := congrArg (agentRoute W) h
  rw [agentRoute_owner, agentRoute_owner] at h'
  exact Option.some.inj h'

theorem plan_owner (p : Params) (q : Route p.W) : p.plan (Delivered.owner q) = p.ctaCode q := by
  simp [plan, agentRoute_owner]

theorem dataTx_inj (p : Params) {q₁ q₂ : Route p.W} (h : p.dataTx q₁ = p.dataTx q₂) : q₁ = q₂ := by
  have hc := congrArg Transfer.completion h
  simp [dataTx, Delivered.transfer] at hc
  exact owner_inj hc

theorem headerTx_inj (p : Params) {q₁ q₂ : Route p.W} (h : p.headerTx q₁ = p.headerTx q₂) : q₁ = q₂ := by
  have hc := congrArg Transfer.completion h
  simp [headerTx, Delivered.transfer] at hc
  exact owner_inj hc

theorem dataTx_ne_headerTx (p : Params) (q₁ q₂ : Route p.W) : p.dataTx q₁ ≠ p.headerTx q₂ := by
  intro h
  have hsrc := congrArg Transfer.src h
  have hmem : Delivered.source headers (headerLayout p.W p.e) 1 0 q₂ 0 ∈ (p.headerTx q₂).src := by
    simp only [headerTx, Delivered.transfer, headerLayout, AllToAllLayout.fixedSize, List.mem_map,
      List.mem_range, Nat.mul_one]
    exact ⟨0, Nat.succ_pos p.e, rfl⟩
  rw [← hsrc] at hmem
  simp only [dataTx, Delivered.transfer, List.mem_map, List.mem_range] at hmem
  obtain ⟨k, _, hk⟩ := hmem
  have hreg := congrArg Addr.region hk
  simp [Delivered.source, payload, headers] at hreg

/-! ### Source-correspondence bridges -/

theorem dispatch_dataTx_from_source (p : Params) (BM BN : Nat) (q : Route p.W)
    (hcomb : p.combine = Bool.false) :
    RoutedLaunch.issuedPut Bool.false Bool.false p.W p.e p.M p.H BM BN p.bank q.1 q.2
      (before (p.count q.1.val)) (fun _ => 0) = some (p.dataTx q) := by
  have hmono : before (p.count q.1.val) (q.2.val * p.e) ≤ before (p.count q.1.val) ((q.2.val + 1) * p.e) :=
    before_mono (p.count q.1.val) (Nat.mul_le_mul_right p.e (Nat.le_succ _))
  rw [RoutedLaunch.source_data Bool.false p.W p.e p.M p.H BM BN p.bank q.1 q.2 _ _ hmono]
  congr 1
  simpa [dataTx, layout, srcBase, dstBase, hcomb, rows] using
    (Delivered.dispatch_definition p.W p.e p.M p.H p.bank p.count q).symm

theorem combine_dataTx_from_source (p : Params) (BM BN : Nat) (q : Route p.W)
    (hcomb : p.combine = Bool.true) (ep : 0 < p.e) :
    RoutedLaunch.issuedPut Bool.true Bool.false p.W p.e p.M p.H BM BN p.bank q.1 q.2
      (fun k => if k ≤ q.2.val * p.e then 0 else rows p.e p.count q.2.val q.1.val)
      (fun k => before (p.count k) (q.1.val * p.e)) = some (p.dataTx q) := by
  have hle : (if q.2.val * p.e ≤ q.2.val * p.e then 0 else rows p.e p.count q.2.val q.1.val) ≤
      (if (q.2.val + 1) * p.e ≤ q.2.val * p.e then 0 else rows p.e p.count q.2.val q.1.val) := by
    simp only [le_refl, ↓reduceIte]
    exact Nat.zero_le _
  have hlt : ¬ ((q.2.val + 1) * p.e ≤ q.2.val * p.e) := by
    rw [Nat.succ_mul]; omega
  rw [RoutedLaunch.source_data Bool.true p.W p.e p.M p.H BM BN p.bank q.1 q.2 _ _ hle]
  congr 1
  simp only [le_refl, ↓reduceIte, hlt, Nat.sub_zero]
  simpa [dataTx, layout, srcBase, dstBase, hcomb] using
    (Delivered.combine_definition p.W p.e p.M p.H p.bank p.count q).symm

theorem headerTx_from_source (p : Params) (BM BN : Nat) (q : Route p.W) (f g : Nat → Nat) :
    RoutedLaunch.issuedPut Bool.false Bool.true p.W p.e p.M p.H BM BN p.bank q.1 q.2 f g = some (p.headerTx q) := by
  rw [RoutedLaunch.source_header]
  congr 1
  exact (Delivered.header_definition p.W p.e p.bank q).symm

theorem signals_from_source (p : Params) (q : Route p.W) (bound : p.roundCount < 2 ^ 64) :
    GridSignals.lowered p.combine q.1 q.2 p.bank p.roundCount = some (p.notify q, p.waitFor q) ∧
    (GridSignals.repaired p.combine p.W).putsBeforeQuiet = p.putsThreshold := by
  exact ⟨GridSignals.grid_pair p.combine q.1 q.2 p.bank p.roundCount bound,
    (GridSignals.b1_source p.combine p.W).2⟩

/-! ### Position invariant and per-agent event tracking -/

private def programEvents (h : History) (a : Agent) : List Emission :=
  h.filterMap fun o =>
    match o with
    | .issued b x => if b = a then some x else none
    | _ => none

private def Position (code : List Emission) (seen : List Emission) : Option (Cursor Nat) → Prop
  | none => seen = code
  | some (.ready n) => n ≤ code.length ∧ seen = code.take n
  | some (.waiting x xs k) => ∃ n e, code[n]? = some e ∧ x = e ∧ xs = [] ∧
      k = (fun _ => n + 1) ∧ seen = code.take n

private theorem fireHistory {P} {l : Launch P} {s f : Machine} {a es vs}
    (fire : FireGroup l a s es f vs) : f.history = s.history ++ es.map (.issued a) := by
  induction fire with
  | nil => simp
  | cons _ _ _ _ _ ih => simpa using ih

private theorem keepPosition {p : Params} {w : CellWrites} {s f : Config Nat} {a : Agent} {ch}
    (prev : Position (p.plan a) (programEvents s.history a) (s.pc a))
    (one : step (p.launch w) s ch f) :
    Position (p.plan a) (programEvents f.history a) (f.pc a) := by
  cases one with
  | @segment actor pc seg mem atPC op owner access success =>
    by_cases eq : a = actor
    · cases eq
      rw [atPC] at prev
      obtain ⟨bound, seen⟩ := prev
      change Position _ (programEvents (s.history ++ [.segment a _ _]) a) (Function.update s.pc a _ a)
      rw [Function.update_self]
      simp only [programEvents, List.filterMap_append, List.filterMap_cons, List.filterMap_nil,
        List.append_nil]
      change Position _ (programEvents s.history a)
        ((match (p.plan a)[pc]? with
          | some e => Next.emitGroup e [] (fun _ => pc + 1)
          | none => Next.finish).cursor)
      cases atCode : (p.plan a)[pc]? with
      | some e => exact ⟨pc, e, atCode, rfl, rfl, rfl, seen⟩
      | none =>
        have lim := List.getElem?_eq_none_iff.mp atCode
        exact seen.trans (List.take_of_length_le lim)
    · simpa [Function.update_of_ne eq, programEvents] using prev
  | @fire actor x es k final vs atPC own grp =>
    have history := fireHistory grp
    change Position _ (programEvents final.history a) (Function.update s.pc actor _ a)
    rw [history]
    by_cases eq : a = actor
    · cases eq
      rw [atPC] at prev
      obtain ⟨n, e, atCode, rfl, rfl, rfl, seen⟩ := prev
      rw [Function.update_self]
      refine ⟨(List.getElem?_eq_some_iff.mp atCode).1, ?_⟩
      change programEvents (s.history ++ [Occurrence.issued a x]) a = _
      rw [show programEvents (s.history ++ [Occurrence.issued a x]) a =
            programEvents s.history a ++ [x] by simp [programEvents], seen]
      rw [List.take_succ_eq_append_getElem (List.getElem?_eq_some_iff.mp atCode).1,
          (List.getElem?_eq_some_iff.mp atCode).2]
    · rw [Function.update_of_ne eq]
      have seen : programEvents (s.history ++ (x :: es).map (.issued actor)) a =
          programEvents s.history a := by
        simp [programEvents, Ne.symm eq, List.filterMap_map]
      rw [seen]; exact prev
  | deliver => simpa [programEvents] using prev

private theorem runPosition {p : Params} {w : CellWrites} {init : DistState} {cs f}
    (run : Run (p.launch w) ((p.launch w).initial init) cs f) (a : Agent) :
    Position (p.plan a) (programEvents f.history a) (f.pc a) := by
  have go {u v : Config Nat} {xs} (r : Run (p.launch w) u xs v)
      (h : Position (p.plan a) (programEvents u.history a) (u.pc a)) :
      Position (p.plan a) (programEvents v.history a) (v.pc a) := by
    induction r with
    | nil => exact h
    | cons one _ ih => exact ih (keepPosition h one)
  apply go run
  unfold Launch.initial launch plan
  cases h : agentRoute p.W a with
  | none => simp [h, Position, programEvents]
  | some q => simp [h, Position, programEvents]

theorem completed_events (p : Params) (w : CellWrites) (init : DistState) {cs f}
    (run : Run (p.launch w) ((p.launch w).initial init) cs f) (done_ : Complete f) (a : Agent) :
    programEvents f.history a = p.plan a := by
  have h := runPosition run a
  simpa [done_.1 a, Position] using h

private theorem programEvents_prefix {p : Params} {w : CellWrites} {init : DistState} {cs f}
    (run : Run (p.launch w) ((p.launch w).initial init) cs f) (a : Agent) :
    ∃ n, programEvents f.history a = (p.plan a).take n := by
  have h := runPosition run a
  cases hpc : f.pc a with
  | none =>
    rw [hpc] at h
    exact ⟨(p.plan a).length, h.trans (List.take_length).symm⟩
  | some cur =>
    rw [hpc] at h
    cases cur with
    | ready n => exact ⟨n, h.2⟩
    | waiting x xs k =>
      obtain ⟨n, _, _, _, _, _, seen⟩ := h
      exact ⟨n, seen⟩

private theorem issued_mem_plan {p : Params} {w : CellWrites} {init : DistState} {cs f}
    (run : Run (p.launch w) ((p.launch w).initial init) cs f) {a : Agent} {x : Emission}
    (hmem : Occurrence.issued a x ∈ f.history) : x ∈ p.plan a := by
  obtain ⟨n, hpre⟩ := programEvents_prefix run a
  have hpe : x ∈ programEvents f.history a :=
    List.mem_filterMap.mpr ⟨.issued a x, hmem, by simp⟩
  rw [hpre] at hpe
  exact List.mem_of_mem_take hpe

private theorem emit_cases {p : Params} {q : Route p.W} {x : Emission} (hx : x ∈ p.ctaCode q) :
    x = arrive q ∨ x = atPhase q 1 ∨ x = issue q (p.dataTx q) ∨
    (p.combine = Bool.false ∧ x = issue q (p.headerTx q)) ∨
    x = fence q ∨ (p.withQuiet = Bool.true ∧ x = p.quietWait q) ∨
    x = atPhase q 2 ∨ x = p.notify q ∨ x = p.waitFor q := by
  unfold ctaCode at hx
  cases hc : p.combine <;> cases hq : p.withQuiet <;> simp [hc, hq] at hx <;> tauto

/-! ### Initiation uniqueness and transfer balance -/

private theorem countP_programEvents_eq {h : History} {a : Agent} (pred : Emission → Bool) :
    (programEvents h a).countP pred =
      h.countP (fun o => match o with | .issued b x => decide (b = a) && pred x | _ => Bool.false) := by
  induction h with
  | nil => rfl
  | cons o os ih =>
    cases o with
    | segment _ _ _ => simpa [programEvents] using ih
    | delivered _ _ _ => simpa [programEvents] using ih
    | issued b x =>
      by_cases eq : b = a
      · subst eq
        unfold programEvents at ih ⊢
        simp only [List.filterMap_cons, ↓reduceIte]
        rw [List.countP_cons, List.countP_cons, ih]
        simp
      · unfold programEvents at ih ⊢
        simp only [List.filterMap_cons, eq, ↓reduceIte]
        rw [List.countP_cons, ih]
        simp [eq]

private theorem countP_take_le {α : Type} (xs : List α) (n : Nat) (pred : α → Bool) :
    (xs.take n).countP pred ≤ xs.countP pred := by
  induction xs generalizing n with
  | nil => simp
  | cons x xs ih =>
    cases n with
    | zero => simp
    | succ n =>
      simp only [List.take_succ_cons, List.countP_cons]
      have := ih n
      cases pred x <;> omega

private theorem countP_congr_mem {α : Type} {xs : List α} {f g : α → Bool}
    (h : ∀ x ∈ xs, f x = g x) : xs.countP f = xs.countP g := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.countP_cons, h x List.mem_cons_self]
    rw [ih (fun y hy => h y (List.mem_cons_of_mem x hy))]

private theorem countP_trace_initiate (h : History) (t : Transfer) :
    (h.filterMap Occurrence.event?).countP (fun z => decide (z.2 = Event.initiate t)) =
      h.countP (fun o => match o with | .issued _ x => decide (x.event = Event.initiate t) | _ => Bool.false) := by
  induction h with
  | nil => rfl
  | cons o os ih =>
    cases o with
    | segment _ _ _ => simpa [Occurrence.event?] using ih
    | delivered a t' st =>
      change ((a, Event.complete t') :: os.filterMap Occurrence.event?).countP (fun z => decide (z.2 = Event.initiate t)) =
        ((Occurrence.delivered a t' st) :: os).countP _
      rw [List.countP_cons, List.countP_cons, ih]
      simp
    | issued b x =>
      change ((x.actor, x.event) :: os.filterMap Occurrence.event?).countP (fun z => decide (z.2 = Event.initiate t)) =
        ((Occurrence.issued b x) :: os).countP _
      rw [List.countP_cons, List.countP_cons, ih]

private theorem countP_initiate_le_one {p : Params} {w : CellWrites} {init : DistState} {cs f}
    (run : Run (p.launch w) ((p.launch w).initial init) cs f) (t : Transfer) :
    f.trace.countP (fun z => decide (z.2 = Event.initiate t)) ≤ 1 := by
  unfold Machine.trace
  rw [countP_trace_initiate]
  let pred : Occurrence → Bool := fun o =>
    match o with | .issued _ x => decide (x.event = Event.initiate t) | _ => Bool.false
  change f.history.countP pred ≤ 1
  by_cases hex : ∃ o ∈ f.history, pred o = Bool.true
  · obtain ⟨o, hmem, hpred⟩ := hex
    cases o with
    | segment _ _ _ => simp [pred] at hpred
    | delivered _ _ _ => simp [pred] at hpred
    | issued a x =>
      simp only [pred, decide_eq_true_eq] at hpred
      have hxin := issued_mem_plan run hmem
      unfold plan at hxin
      cases hq : agentRoute p.W a with
      | none => simp [hq] at hxin
      | some q =>
        rw [hq] at hxin
        have ha : a = Delivered.owner q := owner_of_agentRoute hq
        subst ha
        have htx : t = p.dataTx q ∨ (p.combine = Bool.false ∧ t = p.headerTx q) := by
          rcases emit_cases hxin with rfl | rfl | rfl | ⟨hc, rfl⟩ | rfl | ⟨_, rfl⟩ | rfl | rfl | rfl
          all_goals try (simp [arrive, atPhase, fence, quietWait, notify, waitFor,
            GridSignals.notify, GridSignals.waitFor] at hpred)
          · exact Or.inl (Event.initiate.inj hpred).symm
          · exact Or.inr ⟨hc, (Event.initiate.inj hpred).symm⟩
        have hsame_actor : ∀ o' ∈ f.history,
            pred o' =
            (match o' with | .issued b y => decide (b = Delivered.owner q) && decide (y.event = Event.initiate t) | _ => Bool.false) := by
          intro o' ho'
          cases o' with
          | segment _ _ _ => rfl
          | delivered _ _ _ => rfl
          | issued b y =>
            by_cases hye : y.event = Event.initiate t
            · simp only [pred, hye, decide_true, Bool.and_true]
              have hyin := issued_mem_plan run ho'
              unfold plan at hyin
              cases hqb : agentRoute p.W b with
              | none => simp [hqb] at hyin
              | some q' =>
                rw [hqb] at hyin
                have hb : b = Delivered.owner q' := owner_of_agentRoute hqb
                subst hb
                have htx' : t = p.dataTx q' ∨ (p.combine = Bool.false ∧ t = p.headerTx q') := by
                  rcases emit_cases hyin with rfl | rfl | rfl | ⟨hc', rfl⟩ | rfl | ⟨_, rfl⟩ | rfl | rfl | rfl
                  all_goals try (simp [arrive, atPhase, fence, quietWait, notify, waitFor,
                    GridSignals.notify, GridSignals.waitFor] at hye)
                  · exact Or.inl (Event.initiate.inj hye).symm
                  · exact Or.inr ⟨hc', (Event.initiate.inj hye).symm⟩
                have hqq : q' = q := by
                  rcases htx with rfl | ⟨_, rfl⟩ <;> rcases htx' with heq | ⟨_, heq⟩
                  · exact dataTx_inj p heq.symm
                  · exact False.elim (dataTx_ne_headerTx p q q' heq)
                  · exact False.elim (dataTx_ne_headerTx p q' q heq.symm)
                  · exact headerTx_inj p heq.symm
                subst hqq; simp
            · simp [pred, hye]
        rw [countP_congr_mem hsame_actor, ← countP_programEvents_eq]
        obtain ⟨n, hpre⟩ := programEvents_prefix run (Delivered.owner q)
        rw [hpre]
        refine (countP_take_le _ n _).trans ?_
        rw [plan_owner]
        rcases htx with rfl | ⟨hc, rfl⟩
        · unfold ctaCode
          cases p.combine <;> cases p.withQuiet <;>
            simp [arrive, atPhase, issue, fence, quietWait, notify, waitFor,
              GridSignals.notify, GridSignals.waitFor, Ne.symm (dataTx_ne_headerTx p q q)]
        · unfold ctaCode
          cases p.withQuiet <;>
            simp [hc, arrive, atPhase, issue, fence, quietWait, notify, waitFor,
              GridSignals.notify, GridSignals.waitFor, dataTx_ne_headerTx]
  · have hzero : f.history.countP pred = 0 := by
      apply List.countP_eq_zero.mpr
      intro o ho htr
      exact hex ⟨o, ho, htr⟩
    omega

private theorem complete_plus_pending_le_one {p : Params} {w : CellWrites} {init : DistState} {cs f}
    (run : Run (p.launch w) ((p.launch w).initial init) cs f) (t : Transfer) :
    f.trace.countP (fun z => decide (z.2 = Event.complete t)) +
    f.pending.countP (fun o => decide (o.transfer = t)) ≤ 1 := by
  have bal := runBalance run t (by simp [balanced, Launch.initial, Machine.trace])
  unfold balanced at bal
  rw [← bal]
  exact countP_initiate_le_one run t

/-! ### Value invariant across every reachable schedule -/

private def isDataTicket (p : Params) (o : Outstanding) : Prop :=
  ∃ q : Route p.W, o.owner = Delivered.owner q ∧ o.transfer = p.dataTx q ∧ o.values = none

private def isHeaderTicket (p : Params) (o : Outstanding) : Prop :=
  p.combine = Bool.false ∧ ∃ q : Route p.W, o.owner = Delivered.owner q ∧ o.transfer = p.headerTx q ∧ o.values = none

private structure Values (p : Params) (init : DistState) (m : Machine) : Prop where
  stableSrc : ∀ r off, m.mem.cell ⟨.global r, "src", off⟩ = init.cell ⟨.global r, "src", off⟩
  stableSplitSrc : ∀ r off, m.mem.cell ⟨.global r, "splits_src", off⟩ = init.cell ⟨.global r, "splits_src", off⟩
  tickets : ∀ o ∈ m.pending, isDataTicket p o ∨ isHeaderTicket p o
  deliveredOk : ∀ a t st, Occurrence.delivered a t st ∈ m.history →
    ∃ q : Route p.W, a = Delivered.owner q ∧ (t = p.dataTx q ∨ (p.combine = Bool.false ∧ t = p.headerTx q))
  copiedData : ∀ (q : Route p.W) (k : Nat), k < p.layout.count q.1 q.2 * p.H →
    (∃ a, (a, Event.complete (p.dataTx q)) ∈ m.trace) →
    m.mem.cell (Delivered.dest payload p.layout p.H p.dstBase q k) =
      init.cell (Delivered.source payload p.layout p.H p.srcBase q k)
  copiedHeader : p.combine = Bool.false → ∀ (q : Route p.W) (j : Nat), j ≤ p.e →
    (∃ a, (a, Event.complete (p.headerTx q)) ∈ m.trace) →
    m.mem.cell (Delivered.dest headers (headerLayout p.W p.e) 1 (p.bank * (p.W * p.e + p.W)) q j) =
      init.cell (Delivered.source headers (headerLayout p.W p.e) 1 0 q j)
  flagsNat : p.InitializedSignals init →
    ∀ q : Route p.W, ∃ v : Nat, (m.mem.cell (GridSignals.word p.bank q.1 q.2)).readAs .nat = some v
  notifiedFlag : ∀ q : Route p.W,
    Occurrence.issued (Delivered.owner q) (p.notify q) ∈ m.history →
    m.mem.cell (GridSignals.word p.bank q.1 q.2) = .of .nat p.roundCount

private theorem deliver_values {p : Params} (cap : p.FitsCapacity) (width : 0 < p.H)
    {init : DistState} {m : Machine} (w : CellWrites) {o : Outstanding} {pre post b old}
    (v : Values p init m) (queue : m.pending = pre ++ o :: post) (bind_ : o.transfer.completion = some b) :
    Values p init ⟨deliverMemory w m o b old,
      m.history ++ [Occurrence.delivered o.owner o.transfer o.start], pre ++ post⟩ := by
  have ho : o ∈ m.pending := by rw [queue]; simp
  have hsub : ∀ x ∈ pre ++ post, x ∈ m.pending := fun x hx => by
    rw [queue]; rcases List.mem_append.mp hx with h | h <;> simp [h]
  rcases v.tickets o ho with ⟨q, hown, htr, hval⟩ | ⟨hcomb, q, hown, htr, hval⟩
  · -- Data delivery for route `q`
    rw [htr] at bind_
    simp only [dataTx, Delivered.transfer, Option.some.injEq] at bind_
    subst bind_
    have hmem : deliverMemory w m o ⟨.delivered (Delivered.owner q), .add, 1, .shmem .release⟩ old =
        Delivered.copy payload p.layout p.H p.srcBase p.dstBase w m.mem q := by
      rcases o with ⟨actor, tr, st, vals⟩
      dsimp only at hown htr hval
      subst actor; subst tr; subst vals
      rfl
    have hwell := p.layout_wellFormed cap
    have hother_reg (addr : Addr) (hne : addr.region ≠ "dst") :
        (Delivered.copy payload p.layout p.H p.srcBase p.dstBase w m.mem q).cell addr = m.mem.cell addr :=
      copy_frame payload p.layout p.H p.srcBase p.dstBase w m.mem q addr (fun _ _ heq =>
        hne (by rw [heq]; rfl))
    refine ⟨?_, ?_, fun x hx => v.tickets x (hsub x hx), ?_, ?_, ?_, ?_, ?_⟩
    · intro r off; change (deliverMemory ..).cell _ = _
      rw [hmem, hother_reg _ (by simp), v.stableSrc]
    · intro r off; change (deliverMemory ..).cell _ = _
      rw [hmem, hother_reg _ (by simp), v.stableSplitSrc]
    · intro a t st hdel
      rcases List.mem_append.mp hdel with hold | hnew
      · exact v.deliveredOk a t st hold
      · simp only [List.mem_singleton, Occurrence.delivered.injEq] at hnew
        obtain ⟨rfl, rfl, rfl⟩ := hnew
        exact ⟨q, hown, Or.inl htr⟩
    · intro q' k hk ⟨a, hseen⟩
      change (deliverMemory ..).cell _ = _; rw [hmem]
      by_cases hqq : q' = q
      · subst q'
        rw [copy_hit payload p.layout p.H p.srcBase p.dstBase w m.mem q hk]
        exact v.stableSrc q.1.val _
      · have hapart : ∀ j < p.layout.count q.1 q.2 * p.H,
            Delivered.dest payload p.layout p.H p.dstBase q' k ≠
            Delivered.dest payload p.layout p.H p.dstBase q j :=
          fun j hj heq => hqq (unique_dest payload hwell width hk hj heq).1
        rw [copy_frame payload p.layout p.H p.srcBase p.dstBase w m.mem q _ hapart]
        apply v.copiedData q' k hk
        change (a, Event.complete (p.dataTx q')) ∈
          (m.history ++ [Occurrence.delivered o.owner o.transfer o.start]).filterMap Occurrence.event? at hseen
        simp only [List.filterMap_append, List.filterMap_cons, Occurrence.event?, List.filterMap_nil,
          List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at hseen
        rcases hseen with hold | heq
        · exact ⟨a, hold⟩
        · have ht := Event.complete.inj (congrArg Prod.snd heq)
          rw [htr] at ht
          exact False.elim (hqq (dataTx_inj p ht))
    · intro hc q' j hj ⟨a, hseen⟩
      change (deliverMemory ..).cell _ = _
      rw [hmem, hother_reg _ (by simp [Delivered.dest, headers])]
      apply v.copiedHeader hc q' j hj
      change (a, Event.complete (p.headerTx q')) ∈
        (m.history ++ [Occurrence.delivered o.owner o.transfer o.start]).filterMap Occurrence.event? at hseen
      simp only [List.filterMap_append, List.filterMap_cons, Occurrence.event?, List.filterMap_nil,
        List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at hseen
      rcases hseen with hold | heq
      · exact ⟨a, hold⟩
      · have ht := Event.complete.inj (congrArg Prod.snd heq)
        rw [htr] at ht
        exact False.elim (dataTx_ne_headerTx p q q' ht.symm)
    · intro hinit q'
      change ∃ val, ((deliverMemory ..).cell (GridSignals.word p.bank q'.1 q'.2)).readAs .nat = some val
      rw [hmem, hother_reg _ (by simp [GridSignals.word])]
      exact v.flagsNat hinit q'
    · intro q' hmem'
      change (deliverMemory ..).cell (GridSignals.word p.bank q'.1 q'.2) = _
      rw [hmem, hother_reg _ (by simp [GridSignals.word])]
      apply v.notifiedFlag q'
      rcases List.mem_append.mp hmem' with hold | hnew
      · exact hold
      · simp at hnew
  · -- Header delivery for route `q`
    rw [htr] at bind_
    simp only [headerTx, Delivered.transfer, Option.some.injEq] at bind_
    subst bind_
    have hmem : deliverMemory w m o ⟨.delivered (Delivered.owner q), .add, 1, .shmem .release⟩ old =
        Delivered.copy headers (headerLayout p.W p.e) 1 0 (p.bank * (p.W * p.e + p.W)) w m.mem q := by
      rcases o with ⟨actor, tr, st, vals⟩
      dsimp only at hown htr hval
      subst actor; subst tr; subst vals
      rfl
    have hwellH := AllToAllLayout.fixedSize_wellFormed p.W (p.e + 1)
    have hother_reg (addr : Addr) (hne : addr.region ≠ "splits_dst") :
        (Delivered.copy headers (headerLayout p.W p.e) 1 0 (p.bank * (p.W * p.e + p.W)) w m.mem q).cell addr =
        m.mem.cell addr :=
      copy_frame headers (headerLayout p.W p.e) 1 0 (p.bank * (p.W * p.e + p.W)) w m.mem q addr
        (fun _ _ heq => hne (by rw [heq]; rfl))
    refine ⟨?_, ?_, fun x hx => v.tickets x (hsub x hx), ?_, ?_, ?_, ?_, ?_⟩
    · intro r off; change (deliverMemory ..).cell _ = _
      rw [hmem, hother_reg _ (by simp), v.stableSrc]
    · intro r off; change (deliverMemory ..).cell _ = _
      rw [hmem, hother_reg _ (by simp), v.stableSplitSrc]
    · intro a t st hdel
      rcases List.mem_append.mp hdel with hold | hnew
      · exact v.deliveredOk a t st hold
      · simp only [List.mem_singleton, Occurrence.delivered.injEq] at hnew
        obtain ⟨rfl, rfl, rfl⟩ := hnew
        exact ⟨q, hown, Or.inr ⟨hcomb, htr⟩⟩
    · intro q' k hk ⟨a, hseen⟩
      change (deliverMemory ..).cell _ = _
      rw [hmem, hother_reg _ (by simp [Delivered.dest, payload])]
      apply v.copiedData q' k hk
      change (a, Event.complete (p.dataTx q')) ∈
        (m.history ++ [Occurrence.delivered o.owner o.transfer o.start]).filterMap Occurrence.event? at hseen
      simp only [List.filterMap_append, List.filterMap_cons, Occurrence.event?, List.filterMap_nil,
        List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at hseen
      rcases hseen with hold | heq
      · exact ⟨a, hold⟩
      · have ht := Event.complete.inj (congrArg Prod.snd heq)
        rw [htr] at ht
        exact False.elim (dataTx_ne_headerTx p q' q ht)
    · intro hc q' j hj ⟨a, hseen⟩
      change (deliverMemory ..).cell _ = _; rw [hmem]
      have hj' : j < (headerLayout p.W p.e).count q'.1 q'.2 * 1 := by
        simpa [headerLayout, AllToAllLayout.fixedSize] using Nat.lt_succ_of_le hj
      by_cases hqq : q' = q
      · subst q'
        rw [copy_hit headers (headerLayout p.W p.e) 1 0 (p.bank * (p.W * p.e + p.W)) w m.mem q hj']
        exact v.stableSplitSrc q.1.val _
      · have hapart : ∀ k < (headerLayout p.W p.e).count q.1 q.2 * 1,
            Delivered.dest headers (headerLayout p.W p.e) 1 (p.bank * (p.W * p.e + p.W)) q' j ≠
            Delivered.dest headers (headerLayout p.W p.e) 1 (p.bank * (p.W * p.e + p.W)) q k :=
          fun k hk heq => hqq (unique_dest headers hwellH (by decide) hj' hk heq).1
        rw [copy_frame headers (headerLayout p.W p.e) 1 0 (p.bank * (p.W * p.e + p.W)) w m.mem q _ hapart]
        apply v.copiedHeader hc q' j hj
        change (a, Event.complete (p.headerTx q')) ∈
          (m.history ++ [Occurrence.delivered o.owner o.transfer o.start]).filterMap Occurrence.event? at hseen
        simp only [List.filterMap_append, List.filterMap_cons, Occurrence.event?, List.filterMap_nil,
          List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at hseen
        rcases hseen with hold | heq
        · exact ⟨a, hold⟩
        · have ht := Event.complete.inj (congrArg Prod.snd heq)
          rw [htr] at ht
          exact False.elim (hqq (headerTx_inj p ht))
    · intro hinit q'
      change ∃ val, ((deliverMemory ..).cell (GridSignals.word p.bank q'.1 q'.2)).readAs .nat = some val
      rw [hmem, hother_reg _ (by simp [GridSignals.word])]
      exact v.flagsNat hinit q'
    · intro q' hmem'
      change (deliverMemory ..).cell (GridSignals.word p.bank q'.1 q'.2) = _
      rw [hmem, hother_reg _ (by simp [GridSignals.word])]
      apply v.notifiedFlag q'
      rcases List.mem_append.mp hmem' with hold | hnew
      · exact hold
      · simp at hnew

private theorem fire_values {p : Params} {init : DistState} {m : Machine} {a : Agent} {x : Emission}
    {mem : DistState} {os : List Outstanding} {ret : Option MemCell} (w : CellWrites)
    (v : Values p init m) (inPlan : x ∈ p.plan a) (fire_ : Fire (p.launch w) m x mem os ret) :
    Values p init ⟨mem, m.history ++ [Occurrence.issued a x], os⟩ := by
  unfold plan at inPlan
  cases hq : agentRoute p.W a with
  | none => simp [hq] at inPlan
  | some q =>
    rw [hq] at inPlan
    have ha : a = Delivered.owner q := owner_of_agentRoute hq
    subst ha
    have carry (untouched : ∀ addr : Addr, addr.region ≠ "flag" → mem.cell addr = m.mem.cell addr)
        (noComp : ∀ t, x.event ≠ Event.complete t)
        (htick : ∀ o ∈ os, isDataTicket p o ∨ isHeaderTicket p o)
        (hflag : p.InitializedSignals init →
          ∀ q' : Route p.W, ∃ val : Nat, (mem.cell (GridSignals.word p.bank q'.1 q'.2)).readAs .nat = some val)
        (hnot : ∀ q' : Route p.W,
          Occurrence.issued (Delivered.owner q') (p.notify q') ∈ m.history ++ [Occurrence.issued (Delivered.owner q) x] →
          mem.cell (GridSignals.word p.bank q'.1 q'.2) = .of .nat p.roundCount) :
        Values p init ⟨mem, m.history ++ [Occurrence.issued (Delivered.owner q) x], os⟩ := by
      refine ⟨fun r off => (untouched _ (by simp)).trans (v.stableSrc r off),
        fun r off => (untouched _ (by simp)).trans (v.stableSplitSrc r off), htick, ?_, ?_, ?_, hflag, hnot⟩
      · intro a' t' st' hdel
        rcases List.mem_append.mp hdel with hold | hnew
        · exact v.deliveredOk a' t' st' hold
        · simp at hnew
      · intro q' k hk ⟨b, hseen⟩
        rw [untouched _ (by simp [Delivered.dest, payload])]
        apply v.copiedData q' k hk
        change (b, Event.complete (p.dataTx q')) ∈
          (m.history ++ [Occurrence.issued (Delivered.owner q) x]).filterMap Occurrence.event? at hseen
        simp only [List.filterMap_append, List.filterMap_cons, Occurrence.event?, List.filterMap_nil,
          List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at hseen
        rcases hseen with hold | heq
        · exact ⟨b, hold⟩
        · exact False.elim (noComp _ (congrArg Prod.snd heq).symm)
      · intro hc q' j hj ⟨b, hseen⟩
        rw [untouched _ (by simp [Delivered.dest, headers])]
        apply v.copiedHeader hc q' j hj
        change (b, Event.complete (p.headerTx q')) ∈
          (m.history ++ [Occurrence.issued (Delivered.owner q) x]).filterMap Occurrence.event? at hseen
        simp only [List.filterMap_append, List.filterMap_cons, Occurrence.event?, List.filterMap_nil,
          List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at hseen
        rcases hseen with hold | heq
        · exact ⟨b, hold⟩
        · exact False.elim (noComp _ (congrArg Prod.snd heq).symm)
    have hnot_other (hne : x ≠ p.notify q) (hsame : mem = m.mem) :
        ∀ q' : Route p.W,
          Occurrence.issued (Delivered.owner q') (p.notify q') ∈ m.history ++ [Occurrence.issued (Delivered.owner q) x] →
          mem.cell (GridSignals.word p.bank q'.1 q'.2) = .of .nat p.roundCount := by
      intro q' hm
      rw [hsame]
      rcases List.mem_append.mp hm with hold | hnew
      · exact v.notifiedFlag q' hold
      · simp only [List.mem_singleton, Occurrence.issued.injEq] at hnew
        obtain ⟨hown, hxeq⟩ := hnew
        have hqq := owner_inj hown
        subst hqq
        exact False.elim (hne hxeq.symm)
    rcases emit_cases inPlan with rfl | rfl | rfl | ⟨hc, rfl⟩ | rfl | ⟨_, rfl⟩ | rfl | rfl | rfl
    · cases fire_; exact carry (fun _ _ => rfl) (fun _ e => by cases e) v.tickets v.flagsNat
        (hnot_other (by simp [arrive, notify, GridSignals.notify]) rfl)
    · cases fire_; exact carry (fun _ _ => rfl) (fun _ e => by cases e) v.tickets v.flagsNat
        (hnot_other (by simp [atPhase, notify, GridSignals.notify]) rfl)
    · cases fire_
      refine carry (fun _ _ => rfl) (fun _ e => by cases e) ?_ v.flagsNat
        (hnot_other (by simp [issue, notify, GridSignals.notify]) rfl)
      intro o ho; rcases List.mem_cons.mp ho with rfl | ho
      · exact Or.inl ⟨q, rfl, rfl, by simp [dataTx, Delivered.transfer]⟩
      · exact v.tickets o ho
    · cases fire_
      refine carry (fun _ _ => rfl) (fun _ e => by cases e) ?_ v.flagsNat
        (hnot_other (by simp [issue, notify, GridSignals.notify]) rfl)
      intro o ho; rcases List.mem_cons.mp ho with rfl | ho
      · exact Or.inr ⟨hc, q, rfl, rfl, by simp [headerTx, Delivered.transfer]⟩
      · exact v.tickets o ho
    · cases fire_; exact carry (fun _ _ => rfl) (fun _ e => by cases e) v.tickets v.flagsNat
        (hnot_other (by simp [fence, notify, GridSignals.notify]) rfl)
    · cases fire_; exact carry (fun _ _ => rfl) (fun _ e => by cases e) v.tickets v.flagsNat
        (hnot_other (by simp [quietWait, notify, GridSignals.notify]) rfl)
    · cases fire_; exact carry (fun _ _ => rfl) (fun _ e => by cases e) v.tickets v.flagsNat
        (hnot_other (by simp [atPhase, notify, GridSignals.notify]) rfl)
    · cases fire_
      refine carry ?_ (fun _ e => by cases e) v.tickets ?_ ?_
      · intro addr hne
        change (w.put m.mem (GridSignals.word p.bank q.1 q.2) _).cell addr = m.mem.cell addr
        apply w.read_other
        intro heq; exact hne (heq ▸ rfl)
      · intro hinit q'
        change ∃ val, ((w.put m.mem (GridSignals.word p.bank q.1 q.2)
          (.of .nat p.roundCount)).cell (GridSignals.word p.bank q'.1 q'.2)).readAs .nat = some val
        by_cases hsame : GridSignals.word p.bank q'.1 q'.2 = GridSignals.word p.bank q.1 q.2
        · rw [hsame, w.read_same]; exact ⟨p.roundCount, rfl⟩
        · rw [w.read_other _ _ _ _ hsame]; exact v.flagsNat hinit q'
      · intro q' hm
        change (w.put m.mem (GridSignals.word p.bank q.1 q.2) (.of .nat p.roundCount)).cell
          (GridSignals.word p.bank q'.1 q'.2) = .of .nat p.roundCount
        by_cases hsame : GridSignals.word p.bank q'.1 q'.2 = GridSignals.word p.bank q.1 q.2
        · rw [hsame, w.read_same]
        · rw [w.read_other _ _ _ _ hsame]
          apply v.notifiedFlag q'
          rcases List.mem_append.mp hm with hold | hnew
          · exact hold
          · simp only [List.mem_singleton, Occurrence.issued.injEq] at hnew
            have hqq := owner_inj hnew.1
            subst hqq
            exact False.elim (hsame rfl)
    · cases fire_; exact carry (fun _ _ => rfl) (fun _ e => by cases e) v.tickets v.flagsNat
        (hnot_other (by simp [waitFor, notify, GridSignals.notify, GridSignals.waitFor]) rfl)

private theorem appendRun {P} {l : Launch P} {a b c : Config P} {xs ys}
    (r1 : Run l a xs b) (r2 : Run l b ys c) : Run l a (xs ++ ys) c := by
  induction r1 with
  | nil => exact r2
  | cons st _ ih => exact .cons st (ih r2)

private theorem runValues {p : Params} (cap : p.FitsCapacity) (width : 0 < p.H)
    {w : CellWrites} {init : DistState} {cs f}
    (run : Run (p.launch w) ((p.launch w).initial init) cs f) : Values p init f.toMachine := by
  have go {u t : Config Nat} {pre todo}
      (past : Run (p.launch w) ((p.launch w).initial init) pre u)
      (rest : Run (p.launch w) u todo t) (v : Values p init u.toMachine) :
      Values p init t.toMachine := by
    induction rest generalizing pre with
    | nil => exact v
    | cons one _ ih =>
      apply ih (appendRun past (.cons one (.nil _)))
      cases one with
      | @segment a pc seg mem atPC code_ _ _ success =>
        subst code_
        change some _ = some mem at success
        have hmem := Option.some.inj success
        subst hmem
        refine ⟨v.stableSrc, v.stableSplitSrc, v.tickets, ?_, ?_, ?_, v.flagsNat, ?_⟩
        · intro a' t' st' hdel
          rcases List.mem_append.mp hdel with hold | hnew
          · exact v.deliveredOk a' t' st' hold
          · simp at hnew
        · intro q k hk ⟨b, hseen⟩
          exact v.copiedData q k hk ⟨b, by simpa [Machine.trace, Occurrence.event?] using hseen⟩
        · intro hc q j hj ⟨b, hseen⟩
          exact v.copiedHeader hc q j hj ⟨b, by simpa [Machine.trace, Occurrence.event?] using hseen⟩
        · intro q hm
          apply v.notifiedFlag q
          rcases List.mem_append.mp hm with hold | hnew
          · exact hold
          · simp at hnew
      | @fire a x xs k end_ vs atPC _ grp =>
        have pos := runPosition past a
        rw [atPC] at pos
        obtain ⟨n, y, idx, rfl, rfl, _, _⟩ := pos
        cases grp with
        | cons _ _ _ fire_ rest =>
          cases rest
          exact fire_values w v (List.mem_of_getElem? idx) fire_
      | deliver queue bind_ _ _ _ _ _ =>
        exact deliver_values cap width w v queue bind_
  exact go (.nil _) run
    ⟨fun _ _ => rfl, fun _ _ => rfl, by simp [Launch.initial], by simp [Launch.initial],
     by simp [Launch.initial, Machine.trace], by simp [Launch.initial, Machine.trace],
     fun h q => h q, by simp [Launch.initial]⟩

/-! ### Completion guarantees for all `W × W` routes -/

private theorem complete_transfer {p : Params} {w : CellWrites} {init : DistState} {cs f}
    (run : Run (p.launch w) ((p.launch w).initial init) cs f) (done_ : Complete f)
    (q : Route p.W) (t : Transfer) (hin : issue q t ∈ p.ctaCode q)
    (hbound : t.completion.isSome = Bool.true) :
    ∃ a, (a, Event.complete t) ∈ f.trace := by
  have hseen : issue q t ∈ programEvents f.history (Delivered.owner q) := by
    rw [completed_events p w init run done_ (Delivered.owner q), plan_owner]
    exact hin
  obtain ⟨o, hmem, heq⟩ := List.mem_filterMap.mp hseen
  have hiss : (Delivered.owner q, Event.initiate t) ∈ f.trace := by
    apply List.mem_filterMap.mpr
    refine ⟨o, hmem, ?_⟩
    cases o with
    | issued a x =>
      by_cases eq : a = Delivered.owner q <;> simp [eq] at heq
      cases heq; rfl
    | _ => cases heq
  have hpos := List.countP_pos_iff.mpr
    (show ∃ z ∈ f.trace, decide (z.2 = Event.initiate t) = Bool.true from ⟨_, hiss, by simp⟩)
  have hzero : f.pending.countP (fun o => decide (o.transfer = t)) = 0 := by
    apply List.countP_eq_zero.mpr
    intro o ho heq
    have hnone := done_.2 o ho
    rw [of_decide_eq_true heq] at hnone
    simp [hnone] at hbound
  have bal := runBalance run t (by simp [balanced, Launch.initial, Machine.trace])
  unfold balanced at bal
  rw [hzero, Nat.add_zero] at bal
  rw [bal] at hpos
  obtain ⟨⟨actor, ev⟩, hm, hEq⟩ := List.countP_pos_iff.mp hpos
  exact ⟨actor, (of_decide_eq_true hEq) ▸ hm⟩

private theorem word_bound {len i H : Nat} (row : i < len) (j : Fin H) : i * H + j.val < len * H :=
  lt_of_lt_of_le (show i * H + j.val < (i + 1) * H by rw [Nat.succ_mul]; omega)
    (Nat.mul_le_mul_right H row)

/-- Every completed schedule of `p.launch w` copies every BF16 payload cell of every route
`(s, d) : Fin W × Fin W` (and in dispatch mode, every int32 split-header cell of every route)
and executes every CTA's `SET` and `EQ`. -/
theorem completed_cells (p : Params) (cap : p.FitsCapacity) (width : 0 < p.H)
    (w : CellWrites) (init : DistState) {cs f}
    (run : Run (p.launch w) ((p.launch w).initial init) cs f) (done_ : Complete f) :
    (∀ q : Route p.W,
      Occurrence.issued (Delivered.owner q) (p.notify q) ∈ f.history ∧
      Occurrence.issued (Delivered.owner q) (p.waitFor q) ∈ f.history) ∧
    (∀ (q : Route p.W) (k : Nat), k < p.layout.count q.1 q.2 * p.H →
      f.mem.cell (Delivered.dest payload p.layout p.H p.dstBase q k) =
        init.cell (Delivered.source payload p.layout p.H p.srcBase q k)) ∧
    (p.combine = Bool.false → ∀ (q : Route p.W) (j : Nat), j ≤ p.e →
      f.mem.cell (Delivered.dest headers (headerLayout p.W p.e) 1 (p.bank * (p.W * p.e + p.W)) q j) =
        init.cell (Delivered.source headers (headerLayout p.W p.e) 1 0 q j)) := by
  have v := runValues cap width run
  refine ⟨?_, ?_, ?_⟩
  · intro q
    have hpe := completed_events p w init run done_ (Delivered.owner q)
    rw [plan_owner] at hpe
    have memOf (x : Emission) (hx : x ∈ p.ctaCode q) :
        Occurrence.issued (Delivered.owner q) x ∈ f.history := by
      rw [← hpe] at hx
      obtain ⟨o, ho, heq⟩ := List.mem_filterMap.mp hx
      cases o with
      | issued a y =>
        by_cases eq : a = Delivered.owner q <;> simp [eq] at heq
        cases eq; cases heq; exact ho
      | _ => cases heq
    exact ⟨memOf _ (by simp [ctaCode]), memOf _ (by simp [ctaCode])⟩
  · intro q k hk
    have hcomp := complete_transfer run done_ q (p.dataTx q) (by simp [ctaCode])
      (by simp [dataTx, Delivered.transfer])
    exact v.copiedData q k hk hcomp
  · intro hc q j hj
    have hcomp := complete_transfer run done_ q (p.headerTx q) (by simp [ctaCode, hc])
      (by simp [headerTx, Delivered.transfer])
    exact v.copiedHeader hc q j hj hcomp

/-- Full-grid S7 `AllToAllV` for completed dispatch schedules: the host-packed view using the
actually delivered int32 split headers equals the variable-length all-to-all of the initial
BF16 send buffer across all `W × W` routes. -/
theorem completed_dispatch_s7 (p : Params) (hcomb : p.combine = Bool.false)
    (cap : p.FitsCapacity) (width : 0 < p.H) (w : CellWrites) (init : DistState)
    (staged : HeaderInput p.W p.e p.count init) {cs f}
    (run : Run (p.launch w) ((p.launch w).initial init) cs f) (done_ : Complete f) :
    AllToAllV (compact p.W p.e p.count)
      (Delivered.tensor (H := p.H) init "src")
      (hostPacked p.e p.M p.bank (headerRead f.mem) (Delivered.tensor f.mem "dst")) := by
  obtain ⟨_, hdata, hhdr⟩ := completed_cells p cap width w init run done_
  have hread : ∀ q : Route p.W, ReadPrefix p.e p.bank p.count (headerRead f.mem) q := by
    intro q peer _ j hj
    unfold headerRead
    have hcell := hhdr hcomb (peer, q.2) j hj
    have hdest : Delivered.dest headers (headerLayout p.W p.e) 1 (p.bank * (p.W * p.e + p.W)) (peer, q.2) j =
        ⟨.global q.2.val, "splits_dst", headerWord p.W p.e p.bank peer.val j⟩ := by
      simp [Delivered.dest, headers, headerLayout, AllToAllLayout.fixedSize, headerWord]
    have hsrc : Delivered.source headers (headerLayout p.W p.e) 1 0 (peer, q.2) j =
        ⟨.global peer.val, "splits_src", q.2.val * (p.e + 1) + j⟩ := by
      simp [Delivered.source, headers, headerLayout, AllToAllLayout.fixedSize]
    rw [hdest, hsrc] at hcell
    rw [hcell, staged (peer, q.2) j hj]
    split <;> rfl
  intro s d i hi j
  change hostPacked p.e p.M p.bank (headerRead f.mem) (Delivered.tensor f.mem "dst") d
      (before (fun src => rows p.e p.count src d.val) s.val + i, j) =
    Delivered.tensor init "src" s (before (p.count s.val) (d.val * p.e) + i, j)
  rw [Delivered.packed_at p.count (headerRead f.mem) (s, d) (hread (s, d)) i hi j]
  have hk : i * p.H + j.val < p.layout.count s d * p.H := by
    have : p.layout.count s d = rows p.e p.count s d := by simp [layout, hcomb, slotted, compact]
    rw [this]; exact word_bound hi j
  have hcell := hdata (s, d) (i * p.H + j.val) hk
  apply congrArg (fun c : MemCell => (c.readAs .bf16).join.getD 0)
  simpa [Delivered.dest, Delivered.source, payload, layout, srcBase, dstBase, hcomb,
    slotted, compact, Nat.add_mul, Nat.add_assoc] using hcell

private theorem layout_eq {n : Nat} {L₁ L₂ : AllToAllLayout n}
    (hc : L₁.count = L₂.count) (hs : L₁.sendOffset = L₂.sendOffset) (hr : L₁.recvOffset = L₂.recvOffset) :
    L₁ = L₂ := by
  cases L₁; cases L₂; congr

/-- Full-grid S7 `AllToAllV` for completed combine schedules using the delivered int32 headers
from any completed dispatch run: the combine layout matches `(compact W e count).transpose`
and every returned row matches the host-packed combine input. -/
theorem completed_combine_s7 (pDisp pComb : Params)
    (hDisp : pDisp.combine = Bool.false) (hComb : pComb.combine = Bool.true)
    (hW : pComb.W = pDisp.W) (he : pComb.e = pDisp.e) (hM : pComb.M = pDisp.M)
    (hH : pComb.H = pDisp.H) (hbank : pComb.bank = pDisp.bank) (hcnt : pComb.count = pDisp.count)
    (ep : 0 < pDisp.e) (cap : pDisp.FitsCapacity) (width : 0 < pDisp.H)
    (wD wC : CellWrites) (initD initC : DistState)
    (staged : HeaderInput pDisp.W pDisp.e pDisp.count initD)
    {csD fD csC fC}
    (runD : Run (pDisp.launch wD) ((pDisp.launch wD).initial initD) csD fD) (doneD : Complete fD)
    (runC : Run (pComb.launch wC) ((pComb.launch wC).initial initC) csC fC) (doneC : Complete fC) :
    let L := HostLayout.combine pDisp.W pDisp.e pDisp.bank (headerRead fD.mem)
    L = (compact pDisp.W pDisp.e pDisp.count).transpose ∧
    AllToAllV L
      (hostPacked pDisp.e pDisp.M pDisp.bank (headerRead fD.mem) (Delivered.tensor (H := pDisp.H) initC "src"))
      (Delivered.tensor (H := pDisp.H) fC.mem "dst") := by
  cases pComb with
  | mk combC quietC WC eC MC HC bankC rcC cntC =>
    dsimp only at hComb hW he hM hH hbank hcnt
    subst combC; subst WC; subst eC; subst MC; subst HC; subst bankC; subst cntC
    obtain ⟨_, _, hhdr⟩ := completed_cells pDisp cap width wD initD runD doneD
    obtain ⟨_, hdataC, _⟩ := completed_cells
      ⟨Bool.true, quietC, pDisp.W, pDisp.e, pDisp.M, pDisp.H, pDisp.bank, rcC, pDisp.count⟩
      cap width wC initC runC doneC
    have hread : ∀ q : Route pDisp.W, ReadPrefix pDisp.e pDisp.bank pDisp.count (headerRead fD.mem) q := by
      intro q peer _ j hj
      unfold headerRead
      have hcell := hhdr hDisp (peer, q.2) j hj
      have hdest : Delivered.dest headers (headerLayout pDisp.W pDisp.e) 1
          (pDisp.bank * (pDisp.W * pDisp.e + pDisp.W)) (peer, q.2) j =
          ⟨.global q.2.val, "splits_dst", headerWord pDisp.W pDisp.e pDisp.bank peer.val j⟩ := by
        simp [Delivered.dest, headers, headerLayout, AllToAllLayout.fixedSize, headerWord]
      have hsrc : Delivered.source headers (headerLayout pDisp.W pDisp.e) 1 0 (peer, q.2) j =
          ⟨.global peer.val, "splits_src", q.2.val * (pDisp.e + 1) + j⟩ := by
        simp [Delivered.source, headers, headerLayout, AllToAllLayout.fixedSize]
      rw [hdest, hsrc] at hcell
      rw [hcell, staged (peer, q.2) j hj]
      split <;> rfl
    have hL : HostLayout.combine pDisp.W pDisp.e pDisp.bank (headerRead fD.mem) =
        (compact pDisp.W pDisp.e pDisp.count).transpose := by
      apply layout_eq
      · funext a b
        have hf := Delivered.read_return ep pDisp.count (headerRead fD.mem) (a, b) (hread (b, a))
        simpa [compact, AllToAllLayout.transpose] using hf.1
      · funext a b
        have hf := Delivered.read_return ep pDisp.count (headerRead fD.mem) (a, b) (hread (b, a))
        simpa [compact, AllToAllLayout.transpose] using hf.2.1
      · funext a b
        have hf := Delivered.read_return ep pDisp.count (headerRead fD.mem) (b, a) (hread (a, b))
        simpa [compact, AllToAllLayout.transpose] using hf.2.2
    refine ⟨hL, ?_⟩
    rw [hL]
    intro s d i hi j
    change Delivered.tensor fC.mem "dst" d (before (pDisp.count d.val) (s.val * pDisp.e) + i, j) =
      hostPacked pDisp.e pDisp.M pDisp.bank (headerRead fD.mem) (Delivered.tensor initC "src") s
        (before (fun src => rows pDisp.e pDisp.count src s.val) d.val + i, j)
    rw [Delivered.packed_at pDisp.count (headerRead fD.mem) (d, s) (hread (d, s)) i hi j]
    have hk : i * pDisp.H + j.val <
        (slotted pDisp.W pDisp.e pDisp.M pDisp.count).transpose.count s d * pDisp.H :=
      word_bound hi j
    have hcell := hdataC (s, d) (i * pDisp.H + j.val) hk
    apply congrArg (fun c : MemCell => (c.readAs .bf16).join.getD 0)
    simpa [Delivered.dest, Delivered.source, payload, layout, srcBase, dstBase,
      slotted, compact, AllToAllLayout.transpose, Nat.add_mul, Nat.add_assoc] using hcell

/-- Full-grid S7 round-trip theorem: composing any completed dispatch schedule with any
completed combine schedule (whose staged combine source equals the dispatch receive buffer)
returns every routed row `(s, d, i, j)` to rank `s`'s original expert-sorted position. -/
theorem completed_roundTrip (pDisp pComb : Params)
    (hDisp : pDisp.combine = Bool.false) (hComb : pComb.combine = Bool.true)
    (hW : pComb.W = pDisp.W) (he : pComb.e = pDisp.e) (hM : pComb.M = pDisp.M)
    (hH : pComb.H = pDisp.H) (hbank : pComb.bank = pDisp.bank) (hcnt : pComb.count = pDisp.count)
    (ep : 0 < pDisp.e) (cap : pDisp.FitsCapacity) (width : 0 < pDisp.H)
    (wD wC : CellWrites) (initD initC : DistState)
    (staged : HeaderInput pDisp.W pDisp.e pDisp.count initD)
    {csD fD csC fC}
    (runD : Run (pDisp.launch wD) ((pDisp.launch wD).initial initD) csD fD) (doneD : Complete fD)
    (runC : Run (pComb.launch wC) ((pComb.launch wC).initial initC) csC fC) (doneC : Complete fC)
    (handoff : Delivered.tensor (n := pDisp.W) (H := pDisp.H) initC "src" =
      Delivered.tensor (n := pDisp.W) (H := pDisp.H) fD.mem "dst")
    (s d : Fin pDisp.W) (i : Nat) (hi : i < rows pDisp.e pDisp.count s d) (j : Fin pDisp.H) :
    Delivered.tensor (n := pDisp.W) (H := pDisp.H) fC.mem "dst" s
        ((compact pDisp.W pDisp.e pDisp.count).sendOffset s d + i, j) =
      Delivered.tensor (n := pDisp.W) (H := pDisp.H) initD "src" s
        ((compact pDisp.W pDisp.e pDisp.count).sendOffset s d + i, j) := by
  have hfwd := completed_dispatch_s7 pDisp hDisp cap width wD initD staged runD doneD
  obtain ⟨hL, hbwd⟩ := completed_combine_s7 pDisp pComb hDisp hComb hW he hM hH hbank hcnt
    ep cap width wD wC initD initC staged runD doneD runC doneC
  rw [hL, handoff] at hbwd
  exact allToAllV_roundTrip hfwd hbwd s d i hi j

/-! ### Helper accessibility lemmas -/

private theorem owner_within_of_plan {p : Params} {a : Agent} {x : Emission} (hx : x ∈ p.plan a) :
    x.actor.within a := by
  unfold plan at hx
  cases hq : agentRoute p.W a with
  | none => simp [hq] at hx
  | some q =>
    rw [hq] at hx
    have ha := owner_of_agentRoute hq
    subst ha
    rcases emit_cases hx with rfl | rfl | rfl | ⟨_, rfl⟩ | rfl | ⟨_, rfl⟩ | rfl | rfl | rfl
    all_goals simp [arrive, atPhase, issue, fence, quietWait, notify, waitFor,
      GridSignals.notify, GridSignals.waitFor, GridSignals.elected, Delivered.owner,
      Agent.within, Agent.cta?]

private theorem accessible_of_plan {p : Params} {a : Agent} {x : Emission} (hx : x ∈ p.plan a) :
    x.event.AccessibleBy symmRegion x.actor := by
  unfold plan at hx
  cases hq : agentRoute p.W a with
  | none => simp [hq] at hx
  | some q =>
    rw [hq] at hx
    rcases emit_cases hx with rfl | rfl | rfl | ⟨_, rfl⟩ | rfl | ⟨_, rfl⟩ | rfl | rfl | rfl
    all_goals intro k addr m hacc
    all_goals simp [arrive, atPhase, issue, fence, quietWait, notify, waitFor,
      GridSignals.notify, GridSignals.waitFor, GridSignals.word, Event.accesses, Bump.accesses,
      dataTx, headerTx, Delivered.transfer] at hacc
    all_goals obtain ⟨_, rfl, _⟩ := hacc
    all_goals exact ⟨trivial, Or.inr rfl⟩

private theorem transfer_accessible {p : Params} {o : Outstanding}
    (ho : isDataTicket p o ∨ isHeaderTicket p o) :
    (Event.complete o.transfer).AccessibleBy symmRegion o.owner := by
  rcases ho with ⟨q, hown, htr, _⟩ | ⟨_, q, hown, htr, _⟩
  all_goals
    rw [hown, htr]
    intro k addr m hacc
    simp [dataTx, headerTx, Delivered.transfer, Event.accesses, Bump.accesses,
      Delivered.source, Delivered.dest, payload, headers, List.mem_map] at hacc
    rcases hacc with ⟨_, _, _, rfl, _⟩ | ⟨_, _, _, rfl, _⟩
    all_goals exact ⟨trivial, Or.inr rfl⟩

/-! ### `SoundLaunch`, `DRF`, absence of `Fault`, and signed `ImplementsAll` -/

private theorem runTicketsAndDelivered {p : Params} {w : CellWrites} {init : DistState} {cs f}
    (run : Run (p.launch w) ((p.launch w).initial init) cs f) :
    (∀ o ∈ f.pending, isDataTicket p o ∨ isHeaderTicket p o) ∧
    (∀ a t st, Occurrence.delivered a t st ∈ f.history →
      ∃ q : Route p.W, a = Delivered.owner q ∧
        (t = p.dataTx q ∨ (p.combine = Bool.false ∧ t = p.headerTx q))) := by
  have go {u v : Config Nat} {pre todo}
      (past : Run (p.launch w) ((p.launch w).initial init) pre u)
      (rest : Run (p.launch w) u todo v)
      (h : (∀ o ∈ u.pending, isDataTicket p o ∨ isHeaderTicket p o) ∧
           (∀ a t st, Occurrence.delivered a t st ∈ u.history →
             ∃ q : Route p.W, a = Delivered.owner q ∧
               (t = p.dataTx q ∨ (p.combine = Bool.false ∧ t = p.headerTx q)))) :
      (∀ o ∈ v.pending, isDataTicket p o ∨ isHeaderTicket p o) ∧
      (∀ a t st, Occurrence.delivered a t st ∈ v.history →
        ∃ q : Route p.W, a = Delivered.owner q ∧
          (t = p.dataTx q ∨ (p.combine = Bool.false ∧ t = p.headerTx q))) := by
    induction rest generalizing pre with
    | nil => exact h
    | cons one _ ih =>
      apply ih (appendRun past (.cons one (.nil _)))
      cases one with
      | segment =>
        refine ⟨h.1, fun a t st hmem => ?_⟩
        rcases List.mem_append.mp hmem with hold | hnew
        · exact h.2 a t st hold
        · simp at hnew
      | @fire a x xs k end_ vs atPC _ grp =>
        have pos := runPosition past a
        rw [atPC] at pos
        obtain ⟨n, y, idx, rfl, rfl, _, _⟩ := pos
        have hplan := List.mem_of_getElem? idx
        cases grp with
        | cons _ _ _ fire_ rest =>
          cases rest
          refine ⟨?_, fun a' t' st' hm => ?_⟩
          · unfold plan at hplan
            cases hq : agentRoute p.W a with
            | none => simp [hq] at hplan
            | some q =>
              rw [hq] at hplan
              have ha := owner_of_agentRoute hq
              subst ha
              rcases emit_cases hplan with rfl | rfl | rfl | ⟨hc, rfl⟩ | rfl | ⟨_, rfl⟩ | rfl | rfl | rfl
              all_goals cases fire_
              all_goals try exact h.1
              · intro o ho; rcases List.mem_cons.mp ho with rfl | ho
                · exact Or.inl ⟨q, rfl, rfl, by simp [dataTx, Delivered.transfer]⟩
                · exact h.1 o ho
              · intro o ho; rcases List.mem_cons.mp ho with rfl | ho
                · exact Or.inr ⟨hc, q, rfl, rfl, by simp [headerTx, Delivered.transfer]⟩
                · exact h.1 o ho
          · rcases List.mem_append.mp hm with hold | hnew
            · exact h.2 a' t' st' hold
            · simp at hnew
      | @deliver pre_ post_ o b old queue _ _ _ _ _ _ =>
        have ho' := queue.symm ▸ (by simp : o ∈ pre_ ++ o :: post_)
        refine ⟨fun x hx => h.1 x (by rw [queue]; rcases List.mem_append.mp hx with hm | hm <;> simp [hm]), ?_⟩
        intro a' t' st' hm
        rcases List.mem_append.mp hm with hold | hnew
        · exact h.2 a' t' st' hold
        · simp only [List.mem_singleton, Occurrence.delivered.injEq] at hnew
          obtain ⟨rfl, rfl, rfl⟩ := hnew
          rcases h.1 o ho' with ⟨q, hown, htr, _⟩ | ⟨hc, q, hown, htr, _⟩
          · exact ⟨q, hown, Or.inl htr⟩
          · exact ⟨q, hown, Or.inr ⟨hc, htr⟩⟩
  exact go (.nil _) run ⟨by simp [Launch.initial], by simp [Launch.initial]⟩

private theorem split_filterMap_event {h : History} {pre post : Trace} {x : Agent × Event}
    (heq : h.filterMap Occurrence.event? = pre ++ x :: post) :
    ∃ hPre o hPost, h = hPre ++ o :: hPost ∧
      hPre.filterMap Occurrence.event? = pre ∧ o.event? = some x ∧
      hPost.filterMap Occurrence.event? = post := by
  induction h generalizing pre with
  | nil => cases pre <;> simp at heq
  | cons o os ih =>
    cases hoe : o.event? with
    | none =>
      simp only [List.filterMap_cons, hoe] at heq
      obtain ⟨hPre, o', hPost, hh, hp, ho', hpo⟩ := ih heq
      exact ⟨o :: hPre, o', hPost, by simp [hh], by simp [hoe, hp], ho', hpo⟩
    | some e =>
      simp only [List.filterMap_cons, hoe] at heq
      cases pre with
      | nil =>
        simp only [List.nil_append, List.cons.injEq] at heq
        obtain ⟨rfl, rfl⟩ := heq
        exact ⟨[], o, os, rfl, rfl, hoe, rfl⟩
      | cons u us =>
        simp only [List.cons_append, List.cons.injEq] at heq
        obtain ⟨rfl, htail⟩ := heq
        obtain ⟨hPre, o', hPost, hh, hp, ho', hpo⟩ := ih htail
        exact ⟨o :: hPre, o', hPost, by simp [hh], by simp [hoe, hp], ho', hpo⟩

private theorem take_split_prefix {α : Type} {xs pre post : List α} {y : α} {n : Nat}
    (heq : pre ++ y :: post = xs.take n) :
    pre = xs.take pre.length ∧ xs[pre.length]? = some y := by
  have h1 : (pre ++ y :: post).take pre.length = pre := List.take_left' rfl
  have hlen : pre.length < n := by
    have := congrArg List.length heq
    simp only [List.length_append, List.length_cons, List.length_take] at this
    omega
  constructor
  · rw [← h1, heq, List.take_take]
    simp [Nat.min_eq_left (Nat.le_of_lt hlen)]
  · have hget := congrArg (fun l => l[pre.length]?) heq
    simp only [List.getElem?_append_right (le_refl _), Nat.sub_self, List.getElem?_cons_zero] at hget
    rw [List.getElem?_take_of_lt hlen] at hget
    exact hget.symm

private theorem arrivals_eq_countP_arrive {p : Params} {w : CellWrites} {init : DistState} {cs f}
    (run : Run (p.launch w) ((p.launch w).initial init) cs f)
    {hPre : History} (hsub : ∀ u ∈ hPre, u ∈ f.history) (q : Route p.W) :
    Trace.arrivals (hPre.filterMap Occurrence.event?) (Delivered.owner q) (phaseOf q) =
      (programEvents hPre (Delivered.owner q)).countP (fun e => decide (e.event = (arrive q).event)) := by
  have ⟨_, hdelOk⟩ := runTicketsAndDelivered run
  induction hPre with
  | nil => rfl
  | cons u us ih =>
    have ih' := ih (fun z hz => hsub z (List.mem_cons_of_mem u hz))
    have hu : u ∈ f.history := hsub u List.mem_cons_self
    cases u with
    | segment _ _ _ => simpa [Trace.arrivals, programEvents, Occurrence.event?] using ih'
    | delivered a t st =>
      obtain ⟨q', rfl, htx⟩ := hdelOk a t st hu
      have hne : ((Event.complete t).bump?.map Bump.counter = some (phaseOf q)) = False := by
        rcases htx with rfl | ⟨_, rfl⟩ <;> simp [Event.bump?, dataTx, headerTx, Delivered.transfer, phaseOf]
      change ((Delivered.owner q', Event.complete t) :: us.filterMap Occurrence.event?).countP _ =
        (programEvents us (Delivered.owner q)).countP _
      rw [List.countP_cons, ← ih']
      simp [Trace.arrivals, hne]
    | issued a y =>
      have hyin := issued_mem_plan run hu
      by_cases eq : a = Delivered.owner q
      · subst eq
        rw [plan_owner] at hyin
        have hpred : (y.actor = Delivered.owner q ∧ y.event.bump?.map Bump.counter = some (phaseOf q)) ↔
            y.event = (arrive q).event := by
          rcases emit_cases hyin with rfl | rfl | rfl | ⟨_, rfl⟩ | rfl | ⟨_, rfl⟩ | rfl | rfl | rfl
          all_goals simp [arrive, atPhase, issue, fence, quietWait, notify, waitFor,
            GridSignals.notify, GridSignals.waitFor, Event.bump?, phaseOf]
        unfold Trace.arrivals programEvents at ih' ⊢
        rw [List.filterMap_cons, List.filterMap_cons]
        dsimp only [Occurrence.event?]
        simp only [↓reduceIte]
        rw [List.countP_cons, List.countP_cons, ih']
        simp only [hpred]
      · have hnot : ¬ (y.actor = Delivered.owner q ∧ y.event.bump?.map Bump.counter = some (phaseOf q)) := by
          intro ⟨hact, _⟩
          have hwithin := owner_within_of_plan hyin
          rw [hact] at hwithin
          unfold plan at hyin
          cases hqb : agentRoute p.W a with
          | none => simp [hqb] at hyin
          | some q' =>
            have ha := owner_of_agentRoute hqb
            subst ha
            simp [Delivered.owner, Agent.within, Agent.cta?] at hwithin
            have hqq : q = q' := Prod.ext (Fin.ext hwithin.1) (Fin.ext hwithin.2)
            subst hqq; exact eq rfl
        unfold Trace.arrivals programEvents at ih' ⊢
        rw [List.filterMap_cons, List.filterMap_cons]
        dsimp only [Occurrence.event?]
        simp only [eq, ↓reduceIte]
        rw [List.countP_cons, ih']
        rw [show decide ((y.actor, y.event).1 = Delivered.owner q ∧ Option.map Bump.counter (y.actor, y.event).2.bump? = some (phaseOf q)) = Bool.false from decide_eq_false hnot]
        rfl

private theorem roster_discipline {p : Params} {w : CellWrites} {init : DistState} {cs f}
    (run : Run (p.launch w) ((p.launch w).initial init) cs f) :
    RosterDiscipline (p.launch w) f.trace := by
  have ⟨_, hdelOk⟩ := runTicketsAndDelivered run
  intro pre x post heq c hbar
  obtain ⟨hPre, o, hPost, hh, hPreTr, hoEv, _⟩ := split_filterMap_event heq
  have hoMem : o ∈ f.history := by rw [hh]; simp
  have hSub : ∀ u ∈ hPre, u ∈ f.history := fun u hu => by rw [hh]; simp [hu]
  cases o with
  | segment _ _ _ => simp [Occurrence.event?] at hoEv
  | delivered a t st =>
    simp only [Occurrence.event?, Option.some.injEq] at hoEv
    subst hoEv
    obtain ⟨q, rfl, htx⟩ := hdelOk a t st hoMem
    constructor
    · intro b hb hbc
      rcases htx with rfl | ⟨_, rfl⟩ <;>
        simp [Event.bump?, dataTx, headerTx, Delivered.transfer] at hb
      · subst hb; subst hbc; simp [Counter.IsBarrier] at hbar
      · subst hb; subst hbc; simp [Counter.IsBarrier] at hbar
    · intro cmp n m members hw; cases hw
  | issued a y =>
    simp only [Occurrence.event?, Option.some.injEq] at hoEv
    subst hoEv
    have hyin := issued_mem_plan run hoMem
    unfold plan at hyin
    cases hq : agentRoute p.W a with
    | none => simp [hq] at hyin
    | some q =>
      rw [hq] at hyin
      have ha := owner_of_agentRoute hq
      subst ha
      obtain ⟨N, hN⟩ := programEvents_prefix run (Delivered.owner q)
      rw [plan_owner] at hN
      have hpe_split : programEvents hPre (Delivered.owner q) ++ y :: programEvents hPost (Delivered.owner q) =
          (p.ctaCode q).take N := by
        rw [← hN, hh]; simp [programEvents, List.filterMap_append]
      obtain ⟨hPreEq, hAtK⟩ := take_split_prefix hpe_split
      have hArr := arrivals_eq_countP_arrive run hSub q
      rw [hPreTr, hPreEq] at hArr
      have hAtPhase1Mem (hmem : atPhase q 1 ∈ programEvents hPre (Delivered.owner q)) :
          ∃ m', (Delivered.owner q, Event.wait (phaseOf q) .ge 1 m') ∈ pre := by
        rw [← hPreTr]
        obtain ⟨u, hu, he⟩ := List.mem_filterMap.mp hmem
        cases u with
        | issued b z =>
          by_cases eb : b = Delivered.owner q <;> simp [eb] at he
          subst eb; subst he
          exact ⟨.atomic .cta .acquire, List.mem_filterMap.mpr ⟨.issued (Delivered.owner q) (atPhase q 1), hu, rfl⟩⟩
        | _ => cases he
      generalize hk_eq : (programEvents hPre (Delivered.owner q)).length = k at hPreEq hAtK hArr
      have hkLt : k < (p.ctaCode q).length := (List.getElem?_eq_some_iff.mp hAtK).1
      -- Enumerate the concrete index `k` of `y` in `p.ctaCode q` across the 4 `(combine, withQuiet)` shapes.
      constructor
      · intro b hb hbc
        rcases emit_cases hyin with rfl | rfl | rfl | ⟨_, rfl⟩ | rfl | ⟨_, rfl⟩ | rfl | rfl | rfl
        all_goals try (simp [arrive, atPhase, issue, fence, quietWait, notify, waitFor,
          GridSignals.notify, GridSignals.waitFor, Event.bump?] at hb)
        · subst hb; subst hbc
          refine ⟨[Delivered.owner q], .atomic .cta .release, rfl, List.nodup_singleton _, rfl,
            List.mem_cons_self, rfl, ?_⟩
          change Trace.arrivals pre (Delivered.owner q) (phaseOf q) = 0 ∨
            ∃ m', (Delivered.owner q, Event.wait (phaseOf q) .ge (Trace.arrivals pre (Delivered.owner q) (phaseOf q) * 1) m') ∈ pre
          rw [hArr]
          cases hc : p.combine <;> cases hqw : p.withQuiet <;>
            simp [ctaCode, hc, hqw] at hkLt hAtK ⊢
          all_goals
            have hcases : k = 0 ∨ k = 1 ∨ k = 2 ∨ k = 3 ∨ k = 4 ∨ k = 5 ∨ k = 6 ∨ k = 7 ∨ k = 8 ∨ k = 9 := by omega
            rcases hcases with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
            all_goals try (simp [arrive, atPhase, issue, fence, quietWait, notify, waitFor,
              GridSignals.notify, GridSignals.waitFor] at hAtK)
            all_goals
              simp [arrive, atPhase, issue, fence, quietWait]
            all_goals first
              | exact Or.inl rfl
              | (apply hAtPhase1Mem
                 rw [hPreEq]
                 simp [ctaCode, hc, hqw])
        · subst hb; subst hbc; simp [Counter.IsBarrier] at hbar
      · intro cmp n m members hw hros
        rcases emit_cases hyin with rfl | rfl | rfl | ⟨_, rfl⟩ | rfl | ⟨_, rfl⟩ | rfl | rfl | rfl
        all_goals try (simp [arrive, atPhase, issue, fence, quietWait, notify, waitFor,
          GridSignals.notify, GridSignals.waitFor] at hw)
        · obtain ⟨rfl, rfl, rfl, rfl⟩ := hw
          simp only [launch, phaseOf, ctaOf, Option.some.injEq] at hros
          subst members
          refine ⟨List.mem_cons_self, rfl, ?_, ?_⟩
          all_goals
            first
              | change 0 < Trace.arrivals pre (Delivered.owner q) (phaseOf q)
              | change 1 = Trace.arrivals pre (Delivered.owner q) (phaseOf q) * 1
            rw [hArr]
            cases hc : p.combine <;> cases hqw : p.withQuiet <;>
              simp [ctaCode, hc, hqw] at hkLt hAtK ⊢
            all_goals
              have hcases : k = 0 ∨ k = 1 ∨ k = 2 ∨ k = 3 ∨ k = 4 ∨ k = 5 ∨ k = 6 ∨ k = 7 ∨ k = 8 ∨ k = 9 := by omega
              rcases hcases with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
              all_goals try (simp [arrive, atPhase, issue, fence, quietWait, notify, waitFor,
                GridSignals.notify, GridSignals.waitFor] at hAtK)
              all_goals simp [arrive, atPhase, issue, fence, quietWait, notify, waitFor,
                GridSignals.notify, GridSignals.waitFor]
        · obtain ⟨rfl, rfl, rfl, rfl⟩ := hw; simp [launch] at hros
        · obtain ⟨rfl, rfl, rfl, rfl⟩ := hw
          simp only [launch, phaseOf, ctaOf, Option.some.injEq] at hros
          subst members
          refine ⟨List.mem_cons_self, rfl, ?_, ?_⟩
          all_goals
            first
              | change 0 < Trace.arrivals pre (Delivered.owner q) (phaseOf q)
              | change 2 = Trace.arrivals pre (Delivered.owner q) (phaseOf q) * 1
            rw [hArr]
            cases hc : p.combine <;> cases hqw : p.withQuiet <;>
              simp [ctaCode, hc, hqw] at hkLt hAtK ⊢
            all_goals
              have hcases : k = 0 ∨ k = 1 ∨ k = 2 ∨ k = 3 ∨ k = 4 ∨ k = 5 ∨ k = 6 ∨ k = 7 ∨ k = 8 ∨ k = 9 := by omega
              rcases hcases with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
              all_goals try (simp [arrive, atPhase, issue, fence, quietWait, notify, waitFor,
                GridSignals.notify, GridSignals.waitFor] at hAtK)
              all_goals simp [arrive, atPhase, issue, fence, quietWait, notify, waitFor,
                GridSignals.notify, GridSignals.waitFor]
        · obtain ⟨rfl, rfl, rfl, rfl⟩ := hw; simp [launch] at hros

private theorem unstarted_pc_none {p : Params} {w : CellWrites} {init : DistState} {cs f}
    (run : Run (p.launch w) ((p.launch w).initial init) cs f) {a : Agent}
    (hnone : agentRoute p.W a = none) :
    f.pc a = none ∧ ∀ r w_, Occurrence.segment a r w_ ∉ f.history := by
  have go {u v : Config Nat} {xs} (r : Run (p.launch w) u xs v)
      (h : u.pc a = none ∧ ∀ r w_, Occurrence.segment a r w_ ∉ u.history) :
      v.pc a = none ∧ ∀ r w_, Occurrence.segment a r w_ ∉ v.history := by
    induction r with
    | nil => exact h
    | cons one _ ih =>
      apply ih
      cases one with
      | @segment b pc seg mem atPC _ _ _ _ =>
        have hne : a ≠ b := fun heq => by subst heq; rw [h.1] at atPC; cases atPC
        refine ⟨by simpa [Function.update_of_ne hne] using h.1, fun r' w' hm => ?_⟩
        rcases List.mem_append.mp hm with hold | hnew
        · exact h.2 r' w' hold
        · simp only [List.mem_singleton, Occurrence.segment.injEq] at hnew
          exact hne hnew.1
      | @fire b x xs k final vs atPC _ grp =>
        have hne : a ≠ b := fun heq => by subst heq; rw [h.1] at atPC; cases atPC
        refine ⟨by simpa [Function.update_of_ne hne] using h.1, fun r' w' hm => ?_⟩
        rw [fireHistory grp] at hm
        rcases List.mem_append.mp hm with hold | hnew
        · exact h.2 r' w' hold
        · simp only [List.mem_map] at hnew
          obtain ⟨_, _, heq⟩ := hnew; cases heq
      | deliver =>
        refine ⟨h.1, fun r' w' hm => ?_⟩
        rcases List.mem_append.mp hm with hold | hnew
        · exact h.2 r' w' hold
        · simp at hnew
  exact go run ⟨by simp [Launch.initial, launch, hnone], by simp [Launch.initial]⟩

/-- `p.launch w` satisfies all signed `SoundLaunch` structural and roster obligations. -/
theorem sound_launch (p : Params) (w : CellWrites) : SoundLaunch (p.launch w) where
  localNext _ _ _ _ _ _ := rfl
  footprints a _ :=
    { frame := fun σ σ' hr _ _ => by cases hr; rfl
      confined := fun σ σ' hr => by
        cases hr
        exact ⟨⟨σ.view a, (DistState.setView_view σ a).symm⟩, fun _ _ _ => rfl⟩
      reads_determine := fun σ₁ σ₂ _ hloc =>
        ⟨rfl, rfl, fun σ₁' hr => by cases hr; exact ⟨σ₂, rfl, fun _ hp => hp.elim, hloc⟩⟩ }
  pidLength a c hstart hcta := by
    simp only [launch] at hstart
    cases hq : agentRoute p.W a with
    | none => simp [hq] at hstart
    | some q =>
      have ha := owner_of_agentRoute hq
      subst ha
      simp only [Delivered.owner, Agent.cta?, Option.some.injEq] at hcta
      subst hcta; rfl
  groups a pc s h t k hnext := by
    simp only [launch] at hnext
    cases hget : (p.plan a)[pc]? with
    | none => simp [hget] at hnext
    | some e =>
      simp only [hget, Next.emitGroup.injEq] at hnext
      obtain ⟨rfl, rfl, _⟩ := hnext
      refine ⟨Or.inl rfl, fun x hx => ?_⟩
      simp only [List.mem_singleton] at hx
      subst hx
      exact owner_within_of_plan (List.mem_of_getElem? hget)
  nestedPath s sched f run x hx y hy a hxa hya := by
    have within_self (u : Agent) : u.within u := by
      cases u <;> simp [Agent.within, Agent.cta?, Agent.rankOf]
    have owner_cases {u : Occurrence} (hu : u ∈ f.history) (hua : u.program? = some a) :
        u.owner = a ∨ ∃ q : Route p.W, a = Delivered.owner q ∧ u.owner = GridSignals.elected q.1 q.2 := by
      cases u with
      | segment b _ _ =>
        simp only [Occurrence.program?, Option.some.injEq] at hua; subst b; exact Or.inl rfl
      | delivered b _ _ => simp [Occurrence.program?] at hua
      | issued b e =>
        simp only [Occurrence.program?, Option.some.injEq] at hua; subst b
        have hin := issued_mem_plan run hu
        unfold plan at hin
        cases hq : agentRoute p.W a with
        | none => simp [hq] at hin
        | some q =>
          rw [hq] at hin
          have ha := owner_of_agentRoute hq; subst ha
          rcases emit_cases hin with rfl | rfl | rfl | ⟨_, rfl⟩ | rfl | ⟨_, rfl⟩ | rfl | rfl | rfl
          all_goals first | exact Or.inl rfl | exact Or.inr ⟨q, rfl, rfl⟩
    rcases owner_cases hx hxa with hx0 | ⟨q₁, ha1, hx1⟩ <;>
      rcases owner_cases hy hya with hy0 | ⟨q₂, ha2, hy2⟩
    · rw [hx0, hy0]; exact Or.inl (within_self a)
    · rw [hx0, ha2, hy2]; exact Or.inr (by simp [GridSignals.elected, Delivered.owner, Agent.within, Agent.cta?])
    · rw [hy0, ha1, hx1]; exact Or.inl (by simp [GridSignals.elected, Delivered.owner, Agent.within, Agent.cta?])
    · have hq : q₁ = q₂ := owner_inj (ha1.symm.trans ha2)
      subst hq; rw [hx1, hy2]; exact Or.inl (within_self _)
  uniqueThreadPath s sched f run x hx y hy c g t hxo hyo a b hxa hyb := by
    have prog_of_thread {u : Occurrence} {prog : Agent} (hu : u ∈ f.history)
        (hown : u.owner = .thread c g t) (hprog : u.program? = some prog) : prog = .cta c := by
      cases u with
      | segment prog' r' w' =>
        simp only [Occurrence.program?, Option.some.injEq] at hprog
        subst prog'
        change prog = .thread c g t at hown
        rw [hown] at hu
        exact False.elim ((unstarted_pc_none run (by rfl : agentRoute p.W (.thread c g t) = none)).2 r' w' hu)
      | delivered _ _ _ => simp [Occurrence.program?] at hprog
      | issued prog' e =>
        simp only [Occurrence.program?, Option.some.injEq] at hprog; subst prog'
        have hin := issued_mem_plan run hu
        have hwithin := owner_within_of_plan hin
        change e.actor = .thread c g t at hown
        rw [hown] at hwithin
        unfold plan at hin
        cases hq : agentRoute p.W prog with
        | none => simp [hq] at hin
        | some q =>
          have hprog_eq := owner_of_agentRoute hq
          subst hprog_eq
          simp [Delivered.owner, Agent.within, Agent.cta?] at hwithin
          exact congrArg Agent.cta hwithin.symm
    exact (prog_of_thread hx hxo hxa).trans (prog_of_thread hy hyo hyb).symm
  rosters _ _ _ run := roster_discipline run

private theorem countP_ge_two_of_indices {α : Type} {xs : List α} {pred : α → Bool}
    {i j : Nat} {x y : α} (hij : i < j) (hi : xs[i]? = some x) (hj : xs[j]? = some y)
    (hx : pred x = Bool.true) (hy : pred y = Bool.true) : 2 ≤ xs.countP pred := by
  induction xs generalizing i j with
  | nil => simp at hi
  | cons a as ih =>
    cases i with
    | zero =>
      simp only [List.getElem?_cons_zero, Option.some.injEq] at hi
      subst hi
      cases j with
      | zero => omega
      | succ j' =>
        simp only [List.getElem?_cons_succ] at hj
        have hpos : 1 ≤ as.countP pred := by
          have := List.countP_pos_iff.mpr ⟨y, List.mem_of_getElem? hj, hy⟩
          omega
        simp only [List.countP_cons, hx, ↓reduceIte]
        omega
    | succ i' =>
      cases j with
      | zero => omega
      | succ j' =>
        simp only [List.getElem?_cons_succ] at hi hj
        have := ih (Nat.lt_of_succ_lt_succ hij) hi hj
        simp only [List.countP_cons]
        cases pred a <;> omega

private theorem segment_empty {p : Params} {w : CellWrites} {init : DistState} {cs f}
    (run : Run (p.launch w) ((p.launch w).initial init) cs f)
    {a : Agent} {r w_ : Set Addr} (hmem : Occurrence.segment a r w_ ∈ f.history) :
    r = ∅ ∧ w_ = ∅ := by
  have go {u v : Config Nat} {xs} (r_ : Run (p.launch w) u xs v)
      (h : ∀ a r w_, Occurrence.segment a r w_ ∈ u.history → r = ∅ ∧ w_ = ∅) :
      ∀ a r w_, Occurrence.segment a r w_ ∈ v.history → r = ∅ ∧ w_ = ∅ := by
    induction r_ with
    | nil => exact h
    | cons one _ ih =>
      apply ih
      intro b r' w' hm
      cases one with
      | @segment actor pc seg mem _ code_ _ _ _ =>
        rcases List.mem_append.mp hm with hold | hnew
        · exact h b r' w' hold
        · simp only [List.mem_singleton, Occurrence.segment.injEq] at hnew
          subst code_
          obtain ⟨_, rfl, rfl⟩ := hnew
          exact ⟨rfl, rfl⟩
      | fire _ _ grp =>
        rw [fireHistory grp] at hm
        rcases List.mem_append.mp hm with hold | hnew
        · exact h b r' w' hold
        · simp only [List.mem_map] at hnew
          obtain ⟨_, _, heq⟩ := hnew; cases heq
      | deliver =>
        rcases List.mem_append.mp hm with hold | hnew
        · exact h b r' w' hold
        · simp at hnew
  exact go run (by simp [Launch.initial]) a r w_ hmem

private inductive AccessClass (p : Params) (addr : Addr) (ka : AccessKind) (ma : Mode) (u : Occurrence) : Prop
  | flagAtomic (hreg : addr.region = "flag") (hm : ∃ o, ma = .shmem o)
  | srcLoad (hreg : addr.region = "src") (hk : ka = .load)
  | splitSrcLoad (hreg : addr.region = "splits_src") (hk : ka = .load)
  | dataDest (q : Route p.W) (idx st : Nat)
      (hidx : idx < p.layout.count q.1 q.2 * p.H)
      (haddr : addr = Delivered.dest payload p.layout p.H p.dstBase q idx)
      (hu : u = .delivered (Delivered.owner q) (p.dataTx q) st)
  | headerDest (q : Route p.W) (idx st : Nat)
      (hidx : idx < (headerLayout p.W p.e).count q.1 q.2 * 1)
      (haddr : addr = Delivered.dest headers (headerLayout p.W p.e) 1 (p.bank * (p.W * p.e + p.W)) q idx)
      (hu : u = .delivered (Delivered.owner q) (p.headerTx q) st)

/-- Every reachable schedule of `p.launch w` is data-race-free: signal-word accesses are paired
SHMEM atomics, `"src"` / `"splits_src"` are read-only, and payload/header destinations are
pairwise disjoint across routes and delivered at most once per route. -/
theorem drf (p : Params) (cap : p.FitsCapacity) (width : 0 < p.H) (w : CellWrites) (init : DistState) :
    DRF (p.launch w) init := by
  intro sched f run hrace
  obtain ⟨i, j, x, y, addr, k, k', m, m', hij, hxi, hyj, haccX, haccY, hwr, hnotAt, _⟩ := hrace
  have hwell := p.layout_wellFormed cap
  have hwellH := AllToAllLayout.fixedSize_wellFormed p.W (p.e + 1)
  have ⟨_, hdelOk⟩ := runTicketsAndDelivered run
  -- Classify every memory-accessing occurrence in `f.history`.
  have classify {u : Occurrence} {ka : AccessKind} {ma : Mode}
      (hu : u ∈ f.history) (hacc : u.access addr ka ma) :
      AccessClass p addr ka ma u := by
    cases u with
    | segment a r w_ =>
      have hpos : r = ∅ ∧ w_ = ∅ := segment_empty run hu
      rcases hpos with ⟨rfl, rfl⟩
      cases ka <;> cases ma <;> simp [Occurrence.access] at hacc
    | issued a e =>
      have hin := issued_mem_plan run hu
      unfold plan at hin
      cases hq : agentRoute p.W a with
      | none => simp [hq] at hin
      | some q =>
        rw [hq] at hin
        simp only [Occurrence.access] at hacc
        rcases emit_cases hin with rfl | rfl | rfl | ⟨_, rfl⟩ | rfl | ⟨_, rfl⟩ | rfl | rfl | rfl
        all_goals try (simp [arrive, atPhase, phaseOf, issue, fence, quietWait, Event.accesses, Bump.accesses,
          dataTx, headerTx, Delivered.transfer] at hacc)
        · simp [notify, GridSignals.notify, GridSignals.word] at hacc
          obtain ⟨_, rfl, rfl⟩ := hacc
          exact .flagAtomic rfl ⟨.release, rfl⟩
        · simp [waitFor, GridSignals.waitFor, GridSignals.word] at hacc
          obtain ⟨_, rfl, rfl⟩ := hacc
          exact .flagAtomic rfl ⟨.acquire, rfl⟩
    | delivered a t st =>
      obtain ⟨q, rfl, htx⟩ := hdelOk a t st hu
      simp only [Occurrence.access] at hacc
      rcases htx with rfl | ⟨_, rfl⟩
      · simp [dataTx, Delivered.transfer, Event.accesses, Bump.accesses] at hacc
        rcases hacc with ⟨idx, hidx, hka, haddr, _⟩ | ⟨idx, hidx, hka, haddr, _⟩
        · exact .dataDest q idx st hidx haddr.symm rfl
        · exact .srcLoad (by rw [← haddr]; rfl) hka.symm
      · simp [headerTx, Delivered.transfer, Event.accesses, Bump.accesses] at hacc
        rcases hacc with ⟨idx, hidx, hka, haddr, _⟩ | ⟨idx, hidx, hka, haddr, _⟩
        · exact .headerDest q idx st (by simpa using hidx) haddr.symm rfl
        · exact .splitSrcLoad (by rw [← haddr]; rfl) hka.symm
  have hcx := classify (List.mem_of_getElem? hxi) haccX
  have hcy := classify (List.mem_of_getElem? hyj) haccY
  -- Every pair either shares SHMEM atomics, is read-only, has disjoint regions, or repeats a delivery.
  have hno_dup (t : Transfer) (a1 a2 : Agent) (s1 s2 : Nat)
      (hx : x = .delivered a1 t s1) (hy : y = .delivered a2 t s2) : False := by
    have hle := complete_plus_pending_le_one run t
    have hge : 2 ≤ f.trace.countP (fun z => decide (z.2 = Event.complete t)) := by
      have hgeH : 2 ≤ f.history.countP (fun o =>
          match o.event? with | some z => decide (z.2 = Event.complete t) | none => Bool.false) :=
        countP_ge_two_of_indices hij hxi hyj (by subst hx; simp [Occurrence.event?])
          (by subst hy; simp [Occurrence.event?])
      have hEq : (f.history.filterMap Occurrence.event?).countP (fun z => decide (z.2 = Event.complete t)) =
          f.history.countP (fun o =>
            match o.event? with | some z => decide (z.2 = Event.complete t) | none => Bool.false) := by
        clear hle hgeH hij hxi hyj hx hy
        induction f.history with
        | nil => rfl
        | cons u us ih =>
          cases hu : u.event? with
          | none => simp [hu, ih]
          | some z =>
            simp only [List.filterMap_cons, hu]
            rw [List.countP_cons, List.countP_cons, hu, ih]
      unfold Machine.trace
      omega
    omega
  rcases hcx with ⟨hrx, ox, rfl⟩ | ⟨hrx, rfl⟩ | ⟨hrx, rfl⟩ | ⟨qx, ix, sx, hix, hax, rfl⟩ | ⟨qx, ix, sx, hix, hax, rfl⟩ <;>
    rcases hcy with ⟨hry, oy, rfl⟩ | ⟨hry, rfl⟩ | ⟨hry, rfl⟩ | ⟨qy, iy, sy, hiy, hay, rfl⟩ | ⟨qy, iy, sy, hiy, hay, rfl⟩
  all_goals try exact hnotAt trivial
  all_goals try (simp [AccessKind.writes] at hwr)
  all_goals try (rw [hax] at hry; simp [Delivered.dest, payload, headers] at hry)
  all_goals try (rw [hay] at hrx; simp [Delivered.dest, payload, headers] at hrx)
  all_goals try (have := hrx.symm.trans hry; contradiction)
  all_goals try (have hreg := congrArg Addr.region (hax.symm.trans hay); simp [Delivered.dest, payload, headers] at hreg)
  · have hq : qx = qy := (unique_dest payload hwell width hix hiy (hax.symm.trans hay)).1
    subst hq; exact hno_dup (p.dataTx qx) _ _ sx sy rfl rfl
  · have hq : qx = qy := (unique_dest headers hwellH (by decide) hix hiy (hax.symm.trans hay)).1
    subst hq; exact hno_dup (p.headerTx qx) _ _ sx sy rfl rfl

private theorem flag_not_inFlight {p : Params} {w : CellWrites} {init : DistState} {cs f}
    (run : Run (p.launch w) ((p.launch w).initial init) cs f) {addr : Addr}
    (hreg : addr.region = "flag") : ¬ InFlight f.trace addr := by
  rintro ⟨t, hpos, hdst⟩
  have hmem : ∃ z ∈ f.trace, decide (z.2 = Event.initiate t) = Bool.true := by
    apply List.countP_pos_iff.mp
    unfold Transfer.pending at hpos
    omega
  obtain ⟨⟨a, ev⟩, hm, hEq⟩ := hmem
  have hev : ev = Event.initiate t := of_decide_eq_true hEq
  subst hev
  obtain ⟨o, ho, hoe⟩ := List.mem_filterMap.mp hm
  cases o with
  | segment _ _ _ => simp [Occurrence.event?] at hoe
  | delivered _ _ _ => simp [Occurrence.event?] at hoe
  | issued prog e =>
    simp only [Occurrence.event?, Option.some.injEq] at hoe
    have he := congrArg Prod.snd hoe
    have hin := issued_mem_plan run ho
    unfold plan at hin
    cases hq : agentRoute p.W prog with
    | none => simp [hq] at hin
    | some q =>
      rw [hq] at hin
      rcases emit_cases hin with rfl | rfl | rfl | ⟨_, rfl⟩ | rfl | ⟨_, rfl⟩ | rfl | rfl | rfl
      all_goals try (simp [arrive, atPhase, fence, quietWait, notify, waitFor,
        GridSignals.notify, GridSignals.waitFor] at he)
      · have ht := Event.initiate.inj he
        subst ht
        simp [dataTx, Delivered.transfer, Delivered.dest, payload, List.mem_map] at hdst
        obtain ⟨_, _, rfl⟩ := hdst
        simp at hreg
      · have ht := Event.initiate.inj he
        subst ht
        simp [headerTx, Delivered.transfer, Delivered.dest, headers, List.mem_map] at hdst
        obtain ⟨_, _, rfl⟩ := hdst
        simp at hreg

private theorem not_pendingFence {p : Params} {w : CellWrites} {init : DistState} {cs f} {a x}
    (run : Run (p.launch w) ((p.launch w).initial init) cs f) (hx : x ∈ p.plan a) :
    ¬ PendingFence f.toMachine x := by
  rintro (⟨o, ho, _, _, _, _, _, hnbi, _⟩ | ⟨⟨_, _, hev⟩, _⟩)
  · rcases (runTicketsAndDelivered run).1 o ho with ⟨q, _, htr, _⟩ | ⟨_, q, _, htr, _⟩
    all_goals rw [htr] at hnbi; simp [dataTx, headerTx, Delivered.transfer] at hnbi
  · -- M6 (#1228): no plan emission is a PE-barrier arrival.
    unfold plan at hx
    cases hq : agentRoute p.W a with
    | none => simp [hq] at hx
    | some q =>
      rw [hq] at hx
      rcases emit_cases hx with rfl | rfl | rfl | ⟨_, rfl⟩ | rfl | ⟨_, rfl⟩ | rfl | rfl | rfl
      all_goals simp [arrive, atPhase, phaseOf, issue, fence, quietWait, notify, waitFor,
        GridSignals.notify, GridSignals.waitFor] at hev

/-- Every reachable configuration of `p.launch w` is fault-free when signal words start
initialized as natural numbers. -/
theorem no_fault (p : Params) (cap : p.FitsCapacity) (width : 0 < p.H) (w : CellWrites)
    (init : DistState) (hinit : p.InitializedSignals init) :
    ∀ cs f, Run (p.launch w) ((p.launch w).initial init) cs f → ¬ Fault (p.launch w) f := by
  intro cs f run hfault
  have v := runValues cap width run
  rcases hfault with ⟨a, cur, hpc, hnoStep, hbad⟩ | ⟨o, ho, hpf⟩
  · cases cur with
    | ready pc =>
      have hst : step (p.launch w) f (.agent a)
          { f with
            history := f.history ++ [.segment a ∅ ∅]
            pc := Function.update f.pc a (((p.launch w).program a).next pc f.mem).cursor } :=
        step.segment hpc rfl rfl (fun p hp => by simp [launch] at hp) rfl
      exact hnoStep ⟨_, hst⟩
    | waiting x xs k =>
      have pos := runPosition run a
      rw [hpc] at pos
      obtain ⟨n, e, hget, rfl, rfl, rfl, _⟩ := pos
      have hin := List.mem_of_getElem? hget
      have hwithin := owner_within_of_plan hin
      have hacc := accessible_of_plan hin
      have hnoInFlight : ∀ k' addr m', (k', addr, m') ∈ x.event.accesses → ¬ InFlight f.trace addr := by
        intro k' addr m' hmem
        unfold plan at hin
        cases hq : agentRoute p.W a with
        | none => simp [hq] at hin
        | some q =>
          rw [hq] at hin
          rcases emit_cases hin with rfl | rfl | rfl | ⟨_, rfl⟩ | rfl | ⟨_, rfl⟩ | rfl | rfl | rfl
          all_goals simp [arrive, atPhase, issue, fence, quietWait, notify, waitFor,
            GridSignals.notify, GridSignals.waitFor, Event.accesses, Bump.accesses,
            dataTx, headerTx, Delivered.transfer] at hmem
          all_goals obtain ⟨_, rfl, _⟩ := hmem
          all_goals exact flag_not_inFlight run rfl
      have hnoFence := not_pendingFence run hin
      have canFire {mem' pend' ret} (hf : Fire (p.launch w) f.toMachine x mem' pend' ret) : False := by
        have grp : FireGroup (p.launch w) a f.toMachine [x]
            ⟨mem', f.history ++ [.issued a x], pend'⟩ [ret] :=
          .cons hacc hnoInFlight hnoFence hf (.nil _)
        exact hnoStep ⟨_, step.fire hpc (by simpa using hwithin) grp⟩
      have blocked {c cmp thresh mode actual} (hd : x.data = .noValue)
          (hev : x.event = .wait c cmp thresh mode)
          (hcnt : f.toMachine.count? (p.launch w).initialCount c = some actual)
          (hnot : ¬ cmp.holds actual thresh) : False := by
        apply hbad
        refine ⟨by simpa using hwithin, [], x, [], f.toMachine, [], rfl, .nil _,
          hacc, hnoInFlight, Or.inr ⟨c, cmp, thresh, mode, actual, hd, hev, hcnt, hnot⟩⟩
      unfold plan at hin
      cases hq : agentRoute p.W a with
      | none => simp [hq] at hin
      | some q =>
        rw [hq] at hin
        rcases emit_cases hin with rfl | rfl | rfl | ⟨_, rfl⟩ | rfl | ⟨_, rfl⟩ | rfl | rfl | rfl
        · exact canFire (.bump _ _ _ (fun _ => rfl))
        · by_cases hge : 1 ≤ Counter.value (p.launch w).initialCount f.trace (phaseOf q)
          · exact canFire (.wait _ _ _ _ _ _ rfl hge)
          · exact blocked rfl rfl rfl hge
        · exact canFire (.initiate _ _ (by simp [dataTx, Delivered.transfer]))
        · exact canFire (.initiate _ _ (by simp [headerTx, Delivered.transfer]))
        · exact canFire (.fence _ _)
        · by_cases hge : p.putsThreshold ≤ Counter.value (p.launch w).initialCount f.trace (.delivered (Delivered.owner q))
          · exact canFire (.wait _ _ _ _ _ _ rfl hge)
          · exact blocked rfl rfl rfl hge
        · by_cases hge : 2 ≤ Counter.value (p.launch w).initialCount f.trace (phaseOf q)
          · exact canFire (.wait _ _ _ _ _ _ rfl hge)
          · exact blocked rfl rfl rfl hge
        · exact canFire (.bump _ _ 0 (fun h => by cases h))
        · obtain ⟨actual, hread⟩ := v.flagsNat hinit (q.2, q.1)
          by_cases heq : actual = p.roundCount
          · exact canFire (.wait _ _ _ _ _ actual hread heq)
          · exact blocked rfl rfl hread heq
  · have htick := v.tickets o ho
    rcases hpf with hacc | ⟨k', addr, m', hmem, hdead⟩ | ⟨b, hb, hop, hnone⟩ | ⟨b, ptr, hb, hcnt, _⟩
    · exact hacc (transfer_accessible htick)
    · rcases htick with ⟨q, _, htr, _⟩ | ⟨_, q, _, htr, _⟩
      all_goals rw [htr] at hmem
      all_goals simp [dataTx, headerTx, Delivered.transfer, Event.accesses, Bump.accesses,
        Delivered.source, Delivered.dest, payload, headers, List.mem_map] at hmem
      all_goals rcases hmem with ⟨_, _, _, rfl, _⟩ | ⟨_, _, _, rfl, _⟩
      all_goals exact hdead trivial
    · rcases htick with ⟨q, _, htr, _⟩ | ⟨_, q, _, htr, _⟩
      all_goals rw [htr] at hb; simp [dataTx, headerTx, Delivered.transfer] at hb; subst hb
      all_goals simp [Machine.count?] at hnone
    · rcases htick with ⟨q, _, htr, _⟩ | ⟨_, q, _, htr, _⟩
      all_goals rw [htr] at hb; simp [dataTx, headerTx, Delivered.transfer] at hb; subst hb
      all_goals cases hcnt

/-- Full signed `Safe` judgment for `p.launch w` on arbitrary `W × W` grids. -/
theorem safe (p : Params) (cap : p.FitsCapacity) (width : 0 < p.H) (w : CellWrites)
    (init : DistState) (hinit : p.InitializedSignals init) :
    Safe (p.launch w) init :=
  ⟨sound_launch p w, drf p cap width w init, no_fault p cap width w init hinit⟩

/-- Full signed `ImplementsAll` for repaired K6 dispatch across all `W × W` routes against the
S7 variable-length `AllToAllV` specification, with host packing driven by delivered int32 headers. -/
theorem implements_all_dispatch (p : Params) (hcomb : p.combine = Bool.false)
    (cap : p.FitsCapacity) (width : 0 < p.H) (w : CellWrites) (init : DistState)
    (hinit : p.InitializedSignals init) (staged : HeaderInput p.W p.e p.count init) :
    ImplementsAll (p.launch w) init fun f =>
      AllToAllV (compact p.W p.e p.count)
        (Delivered.tensor (H := p.H) init "src")
        (hostPacked p.e p.M p.bank (headerRead f.mem) (Delivered.tensor f.mem "dst")) :=
  ⟨safe p cap width w init hinit,
   fun _ _ run done_ => completed_dispatch_s7 p hcomb cap width w init staged run done_⟩

/-- Full signed `ImplementsAll` for repaired K6 combine across all `W × W` routes against the
transposed S7 `AllToAllV` specification driven by the delivered headers of any completed dispatch. -/
theorem implements_all_combine (pDisp pComb : Params)
    (hDisp : pDisp.combine = Bool.false) (hComb : pComb.combine = Bool.true)
    (hW : pComb.W = pDisp.W) (he : pComb.e = pDisp.e) (hM : pComb.M = pDisp.M)
    (hH : pComb.H = pDisp.H) (hbank : pComb.bank = pDisp.bank) (hcnt : pComb.count = pDisp.count)
    (ep : 0 < pDisp.e) (cap : pDisp.FitsCapacity) (width : 0 < pDisp.H)
    (wD wC : CellWrites) (initD initC : DistState)
    (hinitC : pComb.InitializedSignals initC)
    (staged : HeaderInput pDisp.W pDisp.e pDisp.count initD)
    {csD fD} (runD : Run (pDisp.launch wD) ((pDisp.launch wD).initial initD) csD fD)
    (doneD : Complete fD) :
    ImplementsAll (pComb.launch wC) initC fun fC =>
      let L := HostLayout.combine pDisp.W pDisp.e pDisp.bank (headerRead fD.mem)
      L = (compact pDisp.W pDisp.e pDisp.count).transpose ∧
      AllToAllV L
        (hostPacked pDisp.e pDisp.M pDisp.bank (headerRead fD.mem) (Delivered.tensor (H := pDisp.H) initC "src"))
        (Delivered.tensor (H := pDisp.H) fC.mem "dst") := by
  have capC : pComb.FitsCapacity := by
    cases pComb; dsimp only at hW he hM hcnt; subst hW; subst he; subst hM; subst hcnt; exact cap
  have widthC : 0 < pComb.H := hH ▸ width
  exact ⟨safe pComb capC widthC wC initC hinitC,
    fun _ _ runC doneC => completed_combine_s7 pDisp pComb hDisp hComb hW he hM hH hbank hcnt
      ep cap width wD wC initD initC staged runD doneD runC doneC⟩

/-! ### Counter fold characterizations, issuer-quiet ordering, and deadlock-free completion -/

private theorem foldl_counter_shift (tr : Trace) (c : Counter)
    (hadd : ∀ x ∈ tr, ∀ b, x.2.bump? = some b → b.counter = c → b.op = .add ∧ b.amount = 1)
    (initVal : Nat) :
    Counter.value (fun _ => initVal) tr c =
    initVal + tr.countP (fun x => decide (x.2.bump?.map Bump.counter = some c)) := by
  unfold Counter.value
  induction tr generalizing initVal with
  | nil => simp
  | cons x xs ih =>
    have hxs := fun y hy => hadd y (List.mem_cons_of_mem x hy)
    simp only [List.foldl_cons, List.countP_cons]
    cases hb : x.2.bump? with
    | none =>
      have := ih hxs initVal
      simp [this]
    | some b =>
      by_cases hbc : b.counter = c
      · obtain ⟨hop, hamt⟩ := hadd x List.mem_cons_self b hb hbc
        simp only [hbc, ↓reduceIte, hop, hamt, SignalOp.apply]
        have hih := ih hxs (initVal + 1)
        simp only [hbc, Option.map_some, decide_true, ↓reduceIte]
        exact hih.trans (by omega)
      · simp only [hbc, ↓reduceIte]
        have hih := ih hxs initVal
        simp only [Option.map_some, Option.some.injEq, hbc, decide_false, Bool.false_eq_true, ↓reduceIte]
        exact hih

private theorem counter_value_delivered {p : Params} {w : CellWrites} {init : DistState} {cs f}
    (run : Run (p.launch w) ((p.launch w).initial init) cs f) (q : Route p.W) :
    Counter.value (p.launch w).initialCount f.trace (.delivered (Delivered.owner q)) =
      f.trace.countP (fun z => decide (z.2 = Event.complete (p.dataTx q))) +
      (if p.combine then 0 else f.trace.countP (fun z => decide (z.2 = Event.complete (p.headerTx q)))) := by
  have ⟨_, hdelOk⟩ := runTicketsAndDelivered run
  have htrace_mem (x : Agent × Event) (hx : x ∈ f.trace) :
      (∃ a e, Occurrence.issued a e ∈ f.history ∧ e ∈ p.plan a ∧ x = (e.actor, e.event)) ∨
      (∃ q' t st, Occurrence.delivered (Delivered.owner q') t st ∈ f.history ∧
        (t = p.dataTx q' ∨ (p.combine = Bool.false ∧ t = p.headerTx q')) ∧
        x = (Delivered.owner q', Event.complete t)) := by
    obtain ⟨o, ho, hoe⟩ := List.mem_filterMap.mp hx
    cases o with
    | segment _ _ _ => simp [Occurrence.event?] at hoe
    | issued a e =>
      simp only [Occurrence.event?, Option.some.injEq] at hoe
      exact Or.inl ⟨a, e, ho, issued_mem_plan run ho, hoe.symm⟩
    | delivered a t st =>
      simp only [Occurrence.event?, Option.some.injEq] at hoe
      obtain ⟨q', rfl, htx⟩ := hdelOk a t st ho
      exact Or.inr ⟨q', t, st, ho, htx, hoe.symm⟩
  have hadd : ∀ x ∈ f.trace, ∀ b, x.2.bump? = some b → b.counter = .delivered (Delivered.owner q) →
      b.op = .add ∧ b.amount = 1 := by
    intro x hx b hb hbc
    rcases htrace_mem x hx with ⟨a, e, _, hin, rfl⟩ | ⟨q', t, _, _, htx, rfl⟩
    · unfold plan at hin
      cases hqa : agentRoute p.W a with
      | none => simp [hqa] at hin
      | some q' =>
        rw [hqa] at hin
        rcases emit_cases hin with rfl | rfl | rfl | ⟨_, rfl⟩ | rfl | ⟨_, rfl⟩ | rfl | rfl | rfl
        all_goals simp [arrive, atPhase, issue, fence, quietWait, notify, waitFor,
          GridSignals.notify, GridSignals.waitFor, Event.bump?, phaseOf] at hb
        all_goals subst hb; simp at hbc
    · rcases htx with rfl | ⟨_, rfl⟩ <;>
        (simp [dataTx, headerTx, Delivered.transfer, Event.bump?] at hb; subst hb; exact ⟨rfl, rfl⟩)
  have hinit0 : Counter.value (p.launch w).initialCount f.trace (.delivered (Delivered.owner q)) =
      Counter.value (fun _ => 0) f.trace (.delivered (Delivered.owner q)) := rfl
  rw [hinit0, foldl_counter_shift f.trace (.delivered (Delivered.owner q)) hadd 0, Nat.zero_add]
  -- Now compare `countP` of `bump?.map counter = some (.delivered (owner q))` with data + header completions.
  have hpoint : ∀ x ∈ f.trace,
      (if decide (x.2.bump?.map Bump.counter = some (.delivered (Delivered.owner q))) then 1 else 0) =
      (if decide (x.2 = Event.complete (p.dataTx q)) then 1 else 0) +
      (if p.combine then 0 else if decide (x.2 = Event.complete (p.headerTx q)) then 1 else 0) := by
    intro x hx
    rcases htrace_mem x hx with ⟨a, e, _, hin, rfl⟩ | ⟨q', t, _, _, htx, rfl⟩
    · unfold plan at hin
      cases hqa : agentRoute p.W a with
      | none => simp [hqa] at hin
      | some q' =>
        rw [hqa] at hin
        rcases emit_cases hin with rfl | rfl | rfl | ⟨_, rfl⟩ | rfl | ⟨_, rfl⟩ | rfl | rfl | rfl
        all_goals simp [arrive, atPhase, issue, fence, quietWait, notify, waitFor,
          GridSignals.notify, GridSignals.waitFor, Event.bump?, phaseOf]
    · rcases htx with rfl | ⟨hc, rfl⟩
      · have hbump : (Event.complete (p.dataTx q')).bump? =
            some ⟨.delivered (Delivered.owner q'), .add, 1, .shmem .release⟩ := rfl
        by_cases hqq : q' = q
        · subst q'
          have hne := dataTx_ne_headerTx p q q
          cases p.combine <;> simp [hbump, Event.complete.injEq, hne]
        · have hne1 : Delivered.owner q' ≠ Delivered.owner q := fun h => hqq (owner_inj h)
          have hne2 : p.dataTx q' ≠ p.dataTx q := fun h => hqq (dataTx_inj p h)
          have hne3 := dataTx_ne_headerTx p q' q
          cases p.combine <;> simp [hbump, Event.complete.injEq, hne1, hne2, hne3]
      · have hbump : (Event.complete (p.headerTx q')).bump? =
            some ⟨.delivered (Delivered.owner q'), .add, 1, .shmem .release⟩ := rfl
        by_cases hqq : q' = q
        · subst q'
          have hne := Ne.symm (dataTx_ne_headerTx p q q)
          simp [hc, hbump, Event.complete.injEq, hne]
        · have hne1 : Delivered.owner q' ≠ Delivered.owner q := fun h => hqq (owner_inj h)
          have hne2 : p.headerTx q' ≠ p.headerTx q := fun h => hqq (headerTx_inj p h)
          have hne3 := Ne.symm (dataTx_ne_headerTx p q q')
          simp [hc, hbump, Event.complete.injEq, hne1, hne2, hne3]
  have sum_countP (xs : Trace) (hpt : ∀ x ∈ xs,
      (if decide (x.2.bump?.map Bump.counter = some (.delivered (Delivered.owner q))) then 1 else 0) =
      (if decide (x.2 = Event.complete (p.dataTx q)) then 1 else 0) +
      (if p.combine then 0 else if decide (x.2 = Event.complete (p.headerTx q)) then 1 else 0)) :
      xs.countP (fun x => decide (x.2.bump?.map Bump.counter = some (.delivered (Delivered.owner q)))) =
      xs.countP (fun z => decide (z.2 = Event.complete (p.dataTx q))) +
      (if p.combine then 0 else xs.countP (fun z => decide (z.2 = Event.complete (p.headerTx q)))) := by
    induction xs with
    | nil => cases p.combine <;> simp
    | cons x xs ih =>
      have hx := hpt x List.mem_cons_self
      have hxs := ih (fun y hy => hpt y (List.mem_cons_of_mem x hy))
      cases hc' : p.combine
      · simp only [hc', Bool.false_eq_true, ↓reduceIte] at hx hxs ⊢
        rw [List.countP_cons, List.countP_cons, List.countP_cons]
        cases h1 : decide (x.2.bump?.map Bump.counter = some (.delivered (Delivered.owner q))) <;>
          cases h2 : decide (x.2 = Event.complete (p.dataTx q)) <;>
          cases h3 : decide (x.2 = Event.complete (p.headerTx q)) <;>
          simp only [h1, h2, h3, Bool.false_eq_true, ↓reduceIte] at hx ⊢ <;> omega
      · simp only [hc', ↓reduceIte, Nat.add_zero] at hx hxs ⊢
        rw [List.countP_cons, List.countP_cons]
        cases h1 : decide (x.2.bump?.map Bump.counter = some (.delivered (Delivered.owner q))) <;>
          cases h2 : decide (x.2 = Event.complete (p.dataTx q)) <;>
          simp only [h1, h2, Bool.false_eq_true, ↓reduceIte] at hx ⊢ <;> omega
  exact sum_countP f.trace hpoint

private theorem counter_value_phase {p : Params} {w : CellWrites} {init : DistState} {cs f}
    (run : Run (p.launch w) ((p.launch w).initial init) cs f) (q : Route p.W) :
    Counter.value (p.launch w).initialCount f.trace (phaseOf q) =
      (programEvents f.history (Delivered.owner q)).countP (fun e => decide (e.event = (arrive q).event)) := by
  have ⟨_, hdelOk⟩ := runTicketsAndDelivered run
  have hadd : ∀ x ∈ f.trace, ∀ b, x.2.bump? = some b → b.counter = phaseOf q →
      b.op = .add ∧ b.amount = 1 := by
    intro x hx b hb hbc
    obtain ⟨o, ho, hoe⟩ := List.mem_filterMap.mp hx
    cases o with
    | segment _ _ _ => simp [Occurrence.event?] at hoe
    | delivered a t st =>
      simp only [Occurrence.event?, Option.some.injEq] at hoe; subst hoe
      obtain ⟨q', _, htx⟩ := hdelOk a t st ho
      rcases htx with rfl | ⟨_, rfl⟩ <;>
        (simp [dataTx, headerTx, Delivered.transfer, Event.bump?] at hb; subst hb; simp [phaseOf] at hbc)
    | issued a e =>
      simp only [Occurrence.event?, Option.some.injEq] at hoe; subst hoe
      have hin := issued_mem_plan run ho
      unfold plan at hin
      cases hqa : agentRoute p.W a with
      | none => simp [hqa] at hin
      | some q' =>
        rw [hqa] at hin
        rcases emit_cases hin with rfl | rfl | rfl | ⟨_, rfl⟩ | rfl | ⟨_, rfl⟩ | rfl | rfl | rfl
        all_goals simp [arrive, atPhase, issue, fence, quietWait, notify, waitFor,
          GridSignals.notify, GridSignals.waitFor, Event.bump?] at hb
        · subst hb; exact ⟨rfl, rfl⟩
        · subst hb; simp [phaseOf] at hbc
  have hinit0 : Counter.value (p.launch w).initialCount f.trace (phaseOf q) =
      Counter.value (fun _ => 0) f.trace (phaseOf q) := rfl
  rw [hinit0, foldl_counter_shift f.trace (phaseOf q) hadd 0, Nat.zero_add]
  have hEq : f.trace.countP (fun x => decide (x.2.bump?.map Bump.counter = some (phaseOf q))) =
      Trace.arrivals f.trace (Delivered.owner q) (phaseOf q) := by
    unfold Trace.arrivals
    apply countP_congr_mem
    intro x hx
    obtain ⟨o, ho, hoe⟩ := List.mem_filterMap.mp hx
    cases o with
    | segment _ _ _ => simp [Occurrence.event?] at hoe
    | delivered a t st =>
      simp only [Occurrence.event?, Option.some.injEq] at hoe; subst hoe
      obtain ⟨q', _, htx⟩ := hdelOk a t st ho
      rcases htx with rfl | ⟨_, rfl⟩ <;> simp [dataTx, headerTx, Delivered.transfer, Event.bump?, phaseOf]
    | issued a e =>
      simp only [Occurrence.event?, Option.some.injEq] at hoe; subst hoe
      have hin := issued_mem_plan run ho
      unfold plan at hin
      cases hqa : agentRoute p.W a with
      | none => simp [hqa] at hin
      | some q' =>
        rw [hqa] at hin
        rcases emit_cases hin with rfl | rfl | rfl | ⟨_, rfl⟩ | rfl | ⟨_, rfl⟩ | rfl | rfl | rfl
        all_goals simp [arrive, atPhase, issue, fence, quietWait, notify, waitFor,
          GridSignals.notify, GridSignals.waitFor, Event.bump?, phaseOf, ctaOf, Delivered.owner]
  rw [hEq]
  exact arrivals_eq_countP_arrive run (fun _ hu => hu) q

/-- With `withQuiet = true`, a CTA's issuer quiet cannot fire while any transfer owned by that
CTA is still pending. -/
theorem quiet_blocks_while_pending (p : Params) (_hqw : p.withQuiet = Bool.true)
    (w : CellWrites) (init : DistState) {cs f}
    (run : Run (p.launch w) ((p.launch w).initial init) cs f) (q : Route p.W) {k}
    (atQuiet : f.pc (Delivered.owner q) = some (.waiting (p.quietWait q) [] k))
    (stillPending : ∃ o ∈ f.pending, o.owner = Delivered.owner q) :
    ¬ ∃ f', step (p.launch w) f (.agent (Delivered.owner q)) f' := by
  rintro ⟨f', hstep⟩
  cases hstep with
  | segment atPC => rw [atQuiet] at atPC; cases atPC
  | fire atPC _ grp =>
    rw [atQuiet] at atPC; cases atPC
    cases grp with
    | cons _ _ _ hf _ =>
      cases hf with
      | wait _ _ _ _ _ old hread henab =>
        simp only [Machine.count?, Option.some.injEq] at hread
        subst hread
        change p.putsThreshold ≤ Counter.value (p.launch w).initialCount f.trace (.delivered (Delivered.owner q)) at henab
        rw [counter_value_delivered run q] at henab
        have hdataLe := complete_plus_pending_le_one run (p.dataTx q)
        have hhdrLe := complete_plus_pending_le_one run (p.headerTx q)
        obtain ⟨o, ho, hown⟩ := stillPending
        rcases (runTicketsAndDelivered run).1 o ho with ⟨q', hown', htr, _⟩ | ⟨hc, q', hown', htr, _⟩
        · have hqq : q' = q := owner_inj (hown'.symm.trans hown)
          subst q'
          have hpos0 : 0 < f.pending.countP (fun u => decide (u.transfer = p.dataTx q)) :=
            List.countP_pos_iff.mpr ⟨o, ho, by simp [htr]⟩
          unfold putsThreshold at henab
          cases hc' : p.combine
          · simp only [hc', Bool.false_eq_true, ↓reduceIte] at henab; omega
          · simp only [hc', ↓reduceIte, Nat.add_zero] at henab; omega
        · have hqq : q' = q := owner_inj (hown'.symm.trans hown)
          subst q'
          have hpos0 : 0 < f.pending.countP (fun u => decide (u.transfer = p.headerTx q)) :=
            List.countP_pos_iff.mpr ⟨o, ho, by simp [htr]⟩
          unfold putsThreshold at henab
          simp [hc] at henab
          omega

/-- With `withQuiet = true`, by the time CTA `q` has fired `notify` (`SET`), all of CTA `q`'s
NBI transfers (`dataTx q`, and `headerTx q` in dispatch mode) have already completed and none
of CTA `q`'s tickets remain pending. -/
theorem quiet_drains_before_notify (p : Params) (hqw : p.withQuiet = Bool.true)
    (w : CellWrites) (init : DistState) {cs f}
    (run : Run (p.launch w) ((p.launch w).initial init) cs f) (q : Route p.W)
    (notified : Occurrence.issued (Delivered.owner q) (p.notify q) ∈ f.history) :
    (∃ a, (a, Event.complete (p.dataTx q)) ∈ f.trace) ∧
    (p.combine = Bool.false → ∃ a, (a, Event.complete (p.headerTx q)) ∈ f.trace) ∧
    (∀ o ∈ f.pending, o.owner ≠ Delivered.owner q) := by
  -- Because `notify q` appears after `quietWait q` in `ctaCode q`, `quietWait q` already fired
  -- in `f.history`, so there is a prefix run ending right before `quietWait q` fired where
  -- `Counter.value ≥ putsThreshold`.
  have hqw_mem : Occurrence.issued (Delivered.owner q) (p.quietWait q) ∈ f.history := by
    obtain ⟨n, hpre⟩ := programEvents_prefix run (Delivered.owner q)
    rw [plan_owner] at hpre
    have hnot_in : p.notify q ∈ (p.ctaCode q).take n := by
      rw [← hpre]; exact List.mem_filterMap.mpr ⟨_, notified, by simp⟩
    have hge : n > (if p.combine then 4 else 5) := by
      by_contra hle
      have hle' : n ≤ (if p.combine then 4 else 5) := by omega
      have hsub : p.notify q ∈ (p.ctaCode q).take (if p.combine then 4 else 5) := by
        have htake : ((p.ctaCode q).take (if p.combine then 4 else 5)).take n = (p.ctaCode q).take n := by
          rw [List.take_take, Nat.min_eq_left hle']
        rw [← htake] at hnot_in
        exact List.mem_of_mem_take hnot_in
      cases hc : p.combine <;>
        simp [ctaCode, hc, hqw, arrive, atPhase, issue, fence, quietWait, notify,
          GridSignals.notify] at hsub
    have hq_in : p.quietWait q ∈ (p.ctaCode q).take n := by
      have hidx : (p.ctaCode q)[if p.combine then 4 else 5]? = some (p.quietWait q) := by
        cases hc : p.combine <;> simp [ctaCode, hc, hqw]
      have htake_idx : ((p.ctaCode q).take n)[if p.combine then 4 else 5]? = some (p.quietWait q) := by
        rw [List.getElem?_take_of_lt hge, hidx]
      exact List.mem_of_getElem? htake_idx
    rw [← hpre] at hq_in
    obtain ⟨o, ho, heq⟩ := List.mem_filterMap.mp hq_in
    cases o with
    | issued a y =>
      by_cases eq : a = Delivered.owner q <;> simp [eq] at heq
      subst eq; subst heq; exact ho
    | _ => cases heq
  -- Extract the exact firing step of `quietWait q` along `run`.
  have hge_thresh : p.putsThreshold ≤ Counter.value (p.launch w).initialCount f.trace (.delivered (Delivered.owner q)) := by
    have go {u v : Config Nat} {pre todo}
        (past : Run (p.launch w) ((p.launch w).initial init) pre u)
        (rest : Run (p.launch w) u todo v)
        (hm : Occurrence.issued (Delivered.owner q) (p.quietWait q) ∈ v.history)
        (hnot_u : Occurrence.issued (Delivered.owner q) (p.quietWait q) ∉ u.history) :
        p.putsThreshold ≤ Counter.value (p.launch w).initialCount v.trace (.delivered (Delivered.owner q)) := by
      induction rest generalizing pre with
      | nil => exact False.elim (hnot_u hm)
      | @cons s t end_ c cs_ one rest' ih =>
        have hpast_t := appendRun past (.cons one (.nil _))
        by_cases h_in_t : Occurrence.issued (Delivered.owner q) (p.quietWait q) ∈ t.history
        · -- `one` must be the fire of `quietWait q`; monotonicity of `.delivered` carries it to `end_`.
          have hge_t : p.putsThreshold ≤ Counter.value (p.launch w).initialCount t.trace (.delivered (Delivered.owner q)) := by
            cases one with
            | segment =>
              rcases List.mem_append.mp h_in_t with hold | hnew
              · exact False.elim (hnot_u hold)
              · simp at hnew
            | deliver =>
              rcases List.mem_append.mp h_in_t with hold | hnew
              · exact False.elim (hnot_u hold)
              · simp at hnew
            | @fire a x xs k final vs atPC _ grp =>
              rw [fireHistory grp] at h_in_t
              rcases List.mem_append.mp h_in_t with hold | hnew
              · exact False.elim (hnot_u hold)
              · have pos := runPosition past a
                rw [atPC] at pos
                obtain ⟨_, _, _, rfl, rfl, _, _⟩ := pos
                simp only [List.map_cons, List.map_nil, List.mem_singleton, Occurrence.issued.injEq] at hnew
                obtain ⟨rfl, rfl⟩ := hnew
                cases grp with
                | cons _ _ _ hf rest_ =>
                  cases rest_
                  cases hf with
                  | wait _ _ _ _ _ old hread henab =>
                    simp only [Machine.count?, Option.some.injEq] at hread
                    subst hread
                    -- Appending `.issued (owner q) (quietWait q)` does not change `.delivered` count.
                    have hsame : Counter.value (p.launch w).initialCount
                        (List.filterMap Occurrence.event? (s.history ++ [Occurrence.issued (Delivered.owner q) (p.quietWait q)]))
                        (.delivered (Delivered.owner q)) =
                        Counter.value (p.launch w).initialCount s.trace (.delivered (Delivered.owner q)) := by
                      unfold Counter.value Machine.trace
                      rw [List.filterMap_append, List.foldl_append]
                      simp [Occurrence.event?, quietWait, Event.bump?]
                    change p.putsThreshold ≤ Counter.value (p.launch w).initialCount
                        (List.filterMap Occurrence.event? (s.history ++ [Occurrence.issued (Delivered.owner q) (p.quietWait q)]))
                        (.delivered (Delivered.owner q))
                    rw [hsame]
                    exact henab
          have hpref : t.trace <+: end_.trace := by
            have hstep_pref : ∀ {u1 u2 : Config Nat} {ch}, step (p.launch w) u1 ch u2 → u1.trace <+: u2.trace := by
              intro u1 u2 ch hst
              cases hst with
              | segment =>
                exact ⟨[], by simp [Machine.trace, List.filterMap_append, Occurrence.event?]⟩
              | @fire a h_ t_ _ _ _ _ _ g =>
                refine ⟨((h_ :: t_).map (.issued a)).filterMap Occurrence.event?, ?_⟩
                change u1.trace ++ _ = List.filterMap Occurrence.event? _
                rw [fireHistory g, List.filterMap_append]; rfl
              | @deliver _ _ o_ _ _ _ _ _ _ _ _ _ =>
                refine ⟨[Occurrence.delivered o_.owner o_.transfer o_.start].filterMap Occurrence.event?, ?_⟩
                change u1.trace ++ _ = List.filterMap Occurrence.event? _
                rw [List.filterMap_append]; rfl
            have hrun_pref : ∀ {a b : Config Nat} {xs}, Run (p.launch w) a xs b → a.trace <+: b.trace := by
              intro a b xs hr_
              induction hr_ with
              | nil => exact List.prefix_refl _
              | cons st _ ihp => exact List.IsPrefix.trans (hstep_pref st) ihp
            exact hrun_pref rest'
          have hrun_end := appendRun hpast_t rest'
          rw [counter_value_delivered hpast_t q] at hge_t
          rw [counter_value_delivered hrun_end q]
          obtain ⟨suff, hsuff⟩ := hpref
          rw [← hsuff, List.countP_append, List.countP_append]
          cases hc' : p.combine <;> simp [hc'] at hge_t ⊢ <;> omega
        · exact ih hpast_t hm h_in_t
    exact go (.nil _) run hqw_mem (by simp [Launch.initial])
  rw [counter_value_delivered run q] at hge_thresh
  have hdataLe := complete_plus_pending_le_one run (p.dataTx q)
  have hhdrLe := complete_plus_pending_le_one run (p.headerTx q)
  have hdata1 : f.trace.countP (fun z => decide (z.2 = Event.complete (p.dataTx q))) = 1 := by
    unfold putsThreshold at hge_thresh
    cases hc' : p.combine
    · simp only [hc', Bool.false_eq_true, ↓reduceIte] at hge_thresh; omega
    · simp only [hc', ↓reduceIte, Nat.add_zero] at hge_thresh; omega
  have hdataMem : ∃ a, (a, Event.complete (p.dataTx q)) ∈ f.trace := by
    have hpos : 0 < f.trace.countP (fun z => decide (z.2 = Event.complete (p.dataTx q))) := by omega
    obtain ⟨⟨a, ev⟩, hm, hEq⟩ := List.countP_pos_iff.mp hpos
    exact ⟨a, (of_decide_eq_true hEq) ▸ hm⟩
  have hhdrMem : p.combine = Bool.false → ∃ a, (a, Event.complete (p.headerTx q)) ∈ f.trace := by
    intro hc
    unfold putsThreshold at hge_thresh
    simp [hc] at hge_thresh
    have hpos : 0 < f.trace.countP (fun z => decide (z.2 = Event.complete (p.headerTx q))) := by omega
    obtain ⟨⟨a, ev⟩, hm, hEq⟩ := List.countP_pos_iff.mp hpos
    exact ⟨a, (of_decide_eq_true hEq) ▸ hm⟩
  refine ⟨hdataMem, hhdrMem, fun o ho hown => ?_⟩
  rcases (runTicketsAndDelivered run).1 o ho with ⟨q', hown', htr, _⟩ | ⟨hc, q', hown', htr, _⟩
  · have hqq : q' = q := owner_inj (hown'.symm.trans hown)
    subst q'
    have hpos0 : 0 < f.pending.countP (fun u => decide (u.transfer = p.dataTx q)) :=
      List.countP_pos_iff.mpr ⟨o, ho, by simp [htr]⟩
    omega
  · have hqq : q' = q := owner_inj (hown'.symm.trans hown)
    subst q'
    have hpos0 : 0 < f.pending.countP (fun u => decide (u.transfer = p.headerTx q)) :=
      List.countP_pos_iff.mpr ⟨o, ho, by simp [htr]⟩
    unfold putsThreshold at hge_thresh
    simp [hc] at hge_thresh
    omega

/-! ### Deadlock-free completion (`CanCompleteFromEveryPrefix` and `Completes`) -/

private theorem deliver_head {p : Params} (cap : p.FitsCapacity) (width : 0 < p.H)
    {w : CellWrites} {init : DistState} {cs f}
    (run : Run (p.launch w) ((p.launch w).initial init) cs f)
    {o : Outstanding} {rest : List Outstanding} (hp : f.pending = o :: rest) :
    ∃ f', step (p.launch w) f (.delivery o.start) f' ∧ f'.pending = rest ∧ f'.pc = f.pc := by
  have hwell := p.layout_wellFormed cap
  have hwellH := AllToAllLayout.fixedSize_wellFormed p.W (p.e + 1)
  have ⟨hticks, _⟩ := runTicketsAndDelivered run
  have ho : o ∈ f.pending := by rw [hp]; simp
  have hto := hticks o ho
  have hbound : ∃ b, o.transfer.completion = some b ∧ b.op = .add ∧
      (∀ ptr, b.counter ≠ .word ptr) ∧ f.count? (p.launch w).initialCount b.counter = some (Counter.value (p.launch w).initialCount f.trace b.counter) := by
    rcases hto with ⟨q, _, htr, _⟩ | ⟨_, q, _, htr, _⟩
    · rw [htr]
      exact ⟨⟨.delivered (Delivered.owner q), .add, 1, .shmem .release⟩, rfl, rfl,
        (fun _ h => by cases h), rfl⟩
    · rw [htr]
      exact ⟨⟨.delivered (Delivered.owner q), .add, 1, .shmem .release⟩, rfl, rfl,
        (fun _ h => by cases h), rfl⟩
  obtain ⟨b, hb, _, hnotWord, hcnt⟩ := hbound
  have hfree : ∀ k addr m, (k, addr, m) ∈ (Event.complete o.transfer).accesses →
      ∀ other ∈ ([] ++ rest), addr ∉ other.transfer.dst := by
    intro k addr m hacc other hother
    simp only [List.nil_append] at hother
    have hother_in : other ∈ f.pending := by rw [hp]; simp [hother]
    have hne_tx : other.transfer ≠ o.transfer := by
      intro heq
      have hle := complete_plus_pending_le_one run o.transfer
      have hge : 2 ≤ f.pending.countP (fun u => decide (u.transfer = o.transfer)) := by
        rw [hp, List.countP_cons]
        have hpos0 : 0 < rest.countP (fun u => decide (u.transfer = o.transfer)) :=
          List.countP_pos_iff.mpr ⟨other, hother, by simp [heq]⟩
        simp only [decide_true, ↓reduceIte]
        omega
      omega
    have hother_tick := hticks other hother_in
    -- `addr` is either in `src`/`splits_src` (disjoint from all `dst`) or in `dst`/`splits_dst`
    -- (disjoint from any distinct ticket's `dst`).
    intro hadst
    rcases hto with ⟨q, _, htr, _⟩ | ⟨_, q, _, htr, _⟩ <;>
      rcases hother_tick with ⟨q', _, htr', _⟩ | ⟨_, q', _, htr', _⟩
    · rw [htr] at hacc; rw [htr'] at hadst
      have hqq : q ≠ q' := fun h => hne_tx (by rw [htr, htr', h])
      simp [dataTx, Delivered.transfer, Event.accesses, Bump.accesses] at hacc
      simp [dataTx, Delivered.transfer] at hadst
      obtain ⟨j, hj, rfl⟩ := hadst
      rcases hacc with ⟨i, hi, _, hEq, _⟩ | ⟨i, hi, _, hEq, _⟩
      · exact hqq (unique_dest payload hwell width hi hj hEq).1
      · have hreg := congrArg Addr.region hEq; simp [Delivered.source, Delivered.dest, payload] at hreg
    · rw [htr] at hacc; rw [htr'] at hadst
      simp [dataTx, Delivered.transfer, Event.accesses, Bump.accesses] at hacc
      simp [headerTx, Delivered.transfer] at hadst
      obtain ⟨j, _, rfl⟩ := hadst
      rcases hacc with ⟨i, _, _, hEq, _⟩ | ⟨i, _, _, hEq, _⟩ <;>
        (have hreg := congrArg Addr.region hEq; simp [Delivered.source, Delivered.dest, payload, headers] at hreg)
    · rw [htr] at hacc; rw [htr'] at hadst
      simp [headerTx, Delivered.transfer, Event.accesses, Bump.accesses] at hacc
      simp [dataTx, Delivered.transfer] at hadst
      obtain ⟨j, _, rfl⟩ := hadst
      rcases hacc with ⟨i, _, _, hEq, _⟩ | ⟨i, _, _, hEq, _⟩ <;>
        (have hreg := congrArg Addr.region hEq; simp [Delivered.source, Delivered.dest, payload, headers] at hreg)
    · rw [htr] at hacc; rw [htr'] at hadst
      have hqq : q ≠ q' := fun h => hne_tx (by rw [htr, htr', h])
      simp [headerTx, Delivered.transfer, Event.accesses, Bump.accesses] at hacc
      simp [headerTx, Delivered.transfer] at hadst
      obtain ⟨j, hj, rfl⟩ := hadst
      rcases hacc with ⟨i, hi, _, hEq, _⟩ | ⟨i, hi, _, hEq, _⟩
      · exact hqq (unique_dest headers hwellH (by decide) (by simpa using hi) (by simpa using hj) hEq).1
      · have hreg := congrArg Addr.region hEq; simp [Delivered.source, Delivered.dest, headers] at hreg
  have hord : ∀ prior ∈ ([] ++ rest), ¬ FencedBefore f.toMachine prior o := by
    intro prior _ hfenced
    have hnbi := hfenced.2.1
    rcases hto with ⟨q, _, htr, _⟩ | ⟨_, q, _, htr, _⟩
    all_goals rw [htr] at hnbi; simp [dataTx, headerTx, Delivered.transfer] at hnbi
  refine ⟨_, step.deliver (pre := []) (post := rest) (o := o) (b := b)
    (old := Counter.value (p.launch w).initialCount f.trace b.counter)
    hp hb (fun _ => hcnt) hord (fun ptr h => False.elim (hnotWord ptr h))
    (transfer_accessible hto) hfree, rfl, rfl⟩

private theorem drain_pending {p : Params} (cap : p.FitsCapacity) (width : 0 < p.H)
    {w : CellWrites} {init : DistState} {cs f}
    (run : Run (p.launch w) ((p.launch w).initial init) cs f) :
    ∃ rest g, Run (p.launch w) f rest g ∧ g.pending = [] ∧ g.pc = f.pc := by
  generalize hn : f.pending.length = n
  induction n generalizing cs f with
  | zero =>
    exact ⟨[], f, .nil _, List.eq_nil_of_length_eq_zero hn, rfl⟩
  | succ k ih =>
    cases hp : f.pending with
    | nil => simp [hp] at hn
    | cons o os =>
      obtain ⟨f', hst, hfp, hpc⟩ := deliver_head cap width run hp
      have hlen : f'.pending.length = k := by
        rw [hfp]; simp [hp] at hn; exact hn
      obtain ⟨rest, g, hr, hgp, hgpc⟩ := ih (appendRun run (.cons hst (.nil _))) hlen
      exact ⟨.delivery o.start :: rest, g, .cons hst hr, hgp, hgpc.trans hpc⟩

private def ctaLen (p : Params) : Nat :=
  (if p.combine then 8 else 9) + (if p.withQuiet then 1 else 0)

private theorem ctaCode_length (p : Params) (q : Route p.W) : (p.ctaCode q).length = p.ctaLen := by
  unfold ctaCode ctaLen
  cases p.combine <;> cases p.withQuiet <;> rfl

private theorem ctaCode_last (p : Params) (q : Route p.W) :
    (p.ctaCode q)[p.ctaLen - 1]? = some (p.waitFor q) := by
  unfold ctaCode ctaLen
  cases p.combine <;> cases p.withQuiet <;> rfl

private theorem ctaCode_notify (p : Params) (q : Route p.W) :
    (p.ctaCode q)[p.ctaLen - 2]? = some (p.notify q) := by
  unfold ctaCode ctaLen
  cases p.combine <;> cases p.withQuiet <;> rfl

/-- Step a single CTA `q` forward from any reachable state with `pending = []` until it has
fired `notify q` (so its cursor is `none` or right at `waitFor q`), keeping `pending = []`
and leaving all other agents' cursors unchanged. -/
private theorem advance_one_to_wait {p : Params} (cap : p.FitsCapacity) (width : 0 < p.H)
    {w : CellWrites} {init : DistState} (q : Route p.W) :
    ∀ {cs u}, Run (p.launch w) ((p.launch w).initial init) cs u → u.pending = [] →
      ∃ rest v, Run (p.launch w) u rest v ∧ v.pending = [] ∧
        Occurrence.issued (Delivered.owner q) (p.notify q) ∈ v.history ∧
        (∀ b, b ≠ Delivered.owner q → v.pc b = u.pc b) := by
  have hctaLen_ge : 8 ≤ p.ctaLen := by unfold ctaLen; cases p.combine <;> cases p.withQuiet <;> simp
  -- Use fuel on `2 * ctaLen` steps of `Delivered.owner q` up to `ready (ctaLen - 1)`.
  have step_agent_progress : ∀ fuel : Nat, ∀ {cs u},
      Run (p.launch w) ((p.launch w).initial init) cs u → u.pending = [] →
      (∀ n, u.pc (Delivered.owner q) = some (.ready n) → 2 * ((p.ctaLen - 1) - n) ≤ fuel) →
      (∀ x xs k_, u.pc (Delivered.owner q) = some (Cursor.waiting x xs k_) →
        ∀ n, (p.ctaCode q)[n]? = some x → k_ [] = n + 1 → n < p.ctaLen - 1 → 2 * ((p.ctaLen - 1) - n) ≤ fuel + 1) →
      ∃ rest v, Run (p.launch w) u rest v ∧ v.pending = [] ∧
        Occurrence.issued (Delivered.owner q) (p.notify q) ∈ v.history ∧
        (∀ b, b ≠ Delivered.owner q → v.pc b = u.pc b) := by
    intro fuel
    induction fuel with
    | zero =>
      intro cs u run hpend hready hwait
      have pos := runPosition run (Delivered.owner q)
      rw [plan_owner] at pos
      have has_notify_of_ge (n : Nat) (hge : p.ctaLen - 1 ≤ n)
          (hseen : programEvents u.history (Delivered.owner q) = (p.ctaCode q).take n) :
          Occurrence.issued (Delivered.owner q) (p.notify q) ∈ u.history := by
        have hlt : p.ctaLen - 2 < n := by omega
        have hmem : p.notify q ∈ (p.ctaCode q).take n := by
          have hget : ((p.ctaCode q).take n)[p.ctaLen - 2]? = some (p.notify q) := by
            rw [List.getElem?_take_of_lt hlt, ctaCode_notify]
          exact List.mem_of_getElem? hget
        rw [← hseen] at hmem
        obtain ⟨o, ho, he⟩ := List.mem_filterMap.mp hmem
        cases o with
        | issued b y =>
          by_cases eb : b = Delivered.owner q <;> simp [eb] at he
          subst eb; subst he; exact ho
        | _ => cases he
      cases hpc : u.pc (Delivered.owner q) with
      | none =>
        rw [hpc] at pos
        refine ⟨[], u, .nil _, hpend, ?_, fun _ _ => rfl⟩
        exact has_notify_of_ge p.ctaLen (by omega) (by rw [pos, ← ctaCode_length p q, List.take_length])
      | some cur =>
        rw [hpc] at pos
        cases cur with
        | ready n =>
          have hge : p.ctaLen - 1 ≤ n := by have := hready n hpc; omega
          exact ⟨[], u, .nil _, hpend, has_notify_of_ge n hge pos.2, fun _ _ => rfl⟩
        | waiting x xs k_ =>
          obtain ⟨n, ev, hget, rfl, rfl, rfl, hseen⟩ := pos
          have hge : p.ctaLen - 1 ≤ n := by
            by_contra hlt
            have := hwait x [] (fun _ => n + 1) hpc n hget rfl (by omega)
            omega
          exact ⟨[], u, .nil _, hpend, has_notify_of_ge n hge hseen, fun _ _ => rfl⟩
    | succ fuel ih =>
      intro cs u run hpend hready hwait
      have pos := runPosition run (Delivered.owner q)
      rw [plan_owner] at pos
      have has_notify_of_ge (n : Nat) (hge : p.ctaLen - 1 ≤ n)
          (hseen : programEvents u.history (Delivered.owner q) = (p.ctaCode q).take n) :
          Occurrence.issued (Delivered.owner q) (p.notify q) ∈ u.history := by
        have hlt : p.ctaLen - 2 < n := by omega
        have hmem : p.notify q ∈ (p.ctaCode q).take n := by
          have hget : ((p.ctaCode q).take n)[p.ctaLen - 2]? = some (p.notify q) := by
            rw [List.getElem?_take_of_lt hlt, ctaCode_notify]
          exact List.mem_of_getElem? hget
        rw [← hseen] at hmem
        obtain ⟨o, ho, he⟩ := List.mem_filterMap.mp hmem
        cases o with
        | issued b y =>
          by_cases eb : b = Delivered.owner q <;> simp [eb] at he
          subst eb; subst he; exact ho
        | _ => cases he
      cases hpc : u.pc (Delivered.owner q) with
      | none =>
        rw [hpc] at pos
        exact ⟨[], u, .nil _, hpend,
          has_notify_of_ge p.ctaLen (by omega) (by rw [pos, ← ctaCode_length p q, List.take_length]),
          fun _ _ => rfl⟩
      | some cur =>
        rw [hpc] at pos
        cases cur with
        | ready n =>
          by_cases hge : p.ctaLen - 1 ≤ n
          · exact ⟨[], u, .nil _, hpend, has_notify_of_ge n hge pos.2, fun _ _ => rfl⟩
          · have hlt : n < (p.ctaCode q).length := by rw [ctaCode_length]; omega
            let ev := (p.ctaCode q)[n]
            have hev : (p.ctaCode q)[n]? = some ev := List.getElem?_eq_getElem hlt
            have hev' : (p.plan (Delivered.owner q))[n]? = some ev := by rw [plan_owner]; exact hev
            have hst : step (p.launch w) u (.agent (Delivered.owner q))
                { u with
                  history := u.history ++ [.segment (Delivered.owner q) ∅ ∅]
                  pc := Function.update u.pc (Delivered.owner q) (some (.waiting ev [] (fun _ => n + 1))) } := by
              have h := step.segment (l := p.launch w) hpc rfl rfl (fun _ hmem => by simp [launch] at hmem) rfl
              simpa [launch, hev', Next.cursor] using h
            have hrun' := appendRun run (.cons hst (.nil _))
            obtain ⟨rest, v, hr, hvp, hvnot, hvpc⟩ := ih hrun' hpend
              (fun m hm => by simp [Function.update_self] at hm)
              (fun x xs k_ hw m hmget hkm hmlt => by
                simp only [Function.update_self, Option.some.injEq, Cursor.waiting.injEq] at hw
                obtain ⟨rfl, rfl, hk⟩ := hw
                have hmn : m = n := by
                  have h1 : (fun _ : List (Option MemCell) => n + 1) [] = k_ [] := congrFun hk []
                  dsimp only at h1
                  omega
                have := hready n hpc; omega)
            refine ⟨.agent (Delivered.owner q) :: rest, v, .cons hst hr, hvp, hvnot, fun b hb => ?_⟩
            have hup : ({ u with
                history := u.history ++ [.segment (Delivered.owner q) ∅ ∅]
                pc := Function.update u.pc (Delivered.owner q) (some (.waiting ev [] (fun _ => n + 1))) } : Config Nat).pc b = u.pc b :=
              Function.update_of_ne hb _ _
            exact (hvpc b hb).trans hup
        | waiting x xs k_ =>
          obtain ⟨n, ev, hget, rfl, rfl, rfl, hseen⟩ := pos
          by_cases hge : p.ctaLen - 1 ≤ n
          · exact ⟨[], u, .nil _, hpend, has_notify_of_ge n hge hseen, fun _ _ => rfl⟩
          · have hin : x ∈ p.plan (Delivered.owner q) := by rw [plan_owner]; exact List.mem_of_getElem? hget
            have hwithin := owner_within_of_plan hin
            have hacc := accessible_of_plan hin
            have hnoInFlight : ∀ k' addr m', (k', addr, m') ∈ x.event.accesses → ¬ InFlight u.trace addr := by
              intro k' addr m' hm
              have hcl := emit_cases (by rwa [plan_owner] at hin)
              rcases hcl with rfl | rfl | rfl | ⟨_, rfl⟩ | rfl | ⟨_, rfl⟩ | rfl | rfl | rfl
              all_goals simp [arrive, atPhase, phaseOf, issue, fence, quietWait, notify, waitFor,
                GridSignals.notify, GridSignals.waitFor, Event.accesses, Bump.accesses,
                dataTx, headerTx, Delivered.transfer] at hm
              all_goals obtain ⟨_, rfl, _⟩ := hm
              all_goals exact flag_not_inFlight run rfl
            have hnoFence := not_pendingFence run hin
            have hfire_exists : ∃ mem' pend' ret, Fire (p.launch w) u.toMachine x mem' pend' ret := by
              have hcl := emit_cases (by rwa [plan_owner] at hin)
              rcases hcl with rfl | rfl | rfl | ⟨_, rfl⟩ | rfl | ⟨_, rfl⟩ | rfl | rfl | rfl
              · exact ⟨_, _, _, .bump _ _ _ (fun _ => rfl)⟩
              · refine ⟨_, _, _, .wait _ _ _ _ _ _ rfl ?_⟩
                change 1 ≤ Counter.value (p.launch w).initialCount u.trace (phaseOf q)
                rw [counter_value_phase run q, hseen]
                have hpos : 0 < n := by
                  by_contra h0; have : n = 0 := by omega
                  subst this; simp [ctaCode, arrive, atPhase] at hget
                have hmem0 : arrive q ∈ (p.ctaCode q).take n := by
                  have : ((p.ctaCode q).take n)[0]? = some (arrive q) := by
                    rw [List.getElem?_take_of_lt hpos]; cases p.combine <;> cases p.withQuiet <;> rfl
                  exact List.mem_of_getElem? this
                have hposA : 0 < ((p.ctaCode q).take n).countP (fun e => decide (e.event = (arrive q).event)) :=
                  List.countP_pos_iff.mpr ⟨arrive q, hmem0, by simp⟩
                omega
              · exact ⟨_, _, _, .initiate _ _ (by simp [dataTx, Delivered.transfer])⟩
              · exact ⟨_, _, _, .initiate _ _ (by simp [headerTx, Delivered.transfer])⟩
              · exact ⟨_, _, _, .fence _ _⟩
              · refine ⟨_, _, _, .wait _ _ _ _ _ _ rfl ?_⟩
                change p.putsThreshold ≤ Counter.value (p.launch w).initialCount u.trace (.delivered (Delivered.owner q))
                rw [counter_value_delivered run q]
                have hcomp_eq_init (t : Transfer) (hin_take : issue q t ∈ (p.ctaCode q).take n) :
                    1 ≤ u.trace.countP (fun z => decide (z.2 = Event.complete t)) := by
                  rw [← hseen] at hin_take
                  obtain ⟨o, ho, he⟩ := List.mem_filterMap.mp hin_take
                  have hiss : (Delivered.owner q, Event.initiate t) ∈ u.trace := by
                    apply List.mem_filterMap.mpr; refine ⟨o, ho, ?_⟩
                    cases o with
                    | issued b y =>
                      by_cases eb : b = Delivered.owner q <;> simp [eb] at he
                      subst eb; subst he; rfl
                    | _ => cases he
                  have hposI : 0 < u.trace.countP (fun z => decide (z.2 = Event.initiate t)) :=
                    List.countP_pos_iff.mpr ⟨_, hiss, by simp⟩
                  have bal := runBalance run t (by simp [balanced, Launch.initial, Machine.trace])
                  unfold balanced at bal
                  rw [hpend] at bal
                  simp at bal
                  omega
                have hge_idx : (if p.combine then 4 else 5) ≤ n := by
                  by_contra hlt_i
                  have hlt_i' : n < (if p.combine then 4 else 5) := by omega
                  cases hc : p.combine <;> simp [hc] at hlt_i'
                  all_goals
                    have hcases : n = 0 ∨ n = 1 ∨ n = 2 ∨ n = 3 ∨ n = 4 := by omega
                    rcases hcases with rfl | rfl | rfl | rfl | rfl <;>
                      simp [ctaCode, hc, arrive, atPhase, issue, fence, quietWait] at hget <;> omega
                have hdata_in : issue q (p.dataTx q) ∈ (p.ctaCode q).take n := by
                  have hlt2 : 2 < n := by cases hc' : p.combine <;> simp [hc'] at hge_idx <;> omega
                  have : ((p.ctaCode q).take n)[2]? = some (issue q (p.dataTx q)) := by
                    rw [List.getElem?_take_of_lt hlt2]; cases p.combine <;> cases p.withQuiet <;> rfl
                  exact List.mem_of_getElem? this
                have hd1 := hcomp_eq_init (p.dataTx q) hdata_in
                cases hc : p.combine
                · have hhdr_in : issue q (p.headerTx q) ∈ (p.ctaCode q).take n := by
                    have hlt3 : 3 < n := by simp [hc] at hge_idx; omega
                    have : ((p.ctaCode q).take n)[3]? = some (issue q (p.headerTx q)) := by
                      rw [List.getElem?_take_of_lt hlt3]; cases p.withQuiet <;> simp [ctaCode, hc]
                    exact List.mem_of_getElem? this
                  have hh1 := hcomp_eq_init (p.headerTx q) hhdr_in
                  simp only [putsThreshold, hc, Bool.false_eq_true, ↓reduceIte]; omega
                · simp only [putsThreshold, hc, ↓reduceIte, Nat.add_zero]; omega
              · refine ⟨_, _, _, .wait _ _ _ _ _ _ rfl ?_⟩
                change 2 ≤ Counter.value (p.launch w).initialCount u.trace (phaseOf q)
                rw [counter_value_phase run q, hseen]
                have hne : ∀ k < (p.ctaCode q).length, (p.ctaCode q)[k]? = some (atPhase q 2) →
                    2 ≤ ((p.ctaCode q).take k).countP (fun z => decide (z.event = (arrive q).event)) := by
                  intro k hkl hkget
                  cases hc : p.combine <;> cases hqw : p.withQuiet <;> simp [ctaCode, hc, hqw] at hkl hkget ⊢
                  all_goals
                    have hcases : k = 0 ∨ k = 1 ∨ k = 2 ∨ k = 3 ∨ k = 4 ∨ k = 5 ∨ k = 6 ∨ k = 7 ∨ k = 8 ∨ k = 9 := by omega
                    rcases hcases with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
                    all_goals try (simp [arrive, atPhase, issue, fence, quietWait, notify, waitFor,
                      GridSignals.notify, GridSignals.waitFor] at hkget)
                    all_goals simp [arrive, atPhase, issue, fence, quietWait, notify, waitFor,
                      GridSignals.notify, GridSignals.waitFor]
                exact hne n (by rw [ctaCode_length]; omega) hget
              · exact ⟨_, _, _, .bump _ _ 0 (fun h => by cases h)⟩
              · exfalso
                cases hc : p.combine <;> cases hqw : p.withQuiet <;>
                  simp [ctaCode, ctaLen, hc, hqw] at hge hget
                all_goals
                  have hcases : n = 0 ∨ n = 1 ∨ n = 2 ∨ n = 3 ∨ n = 4 ∨ n = 5 ∨ n = 6 ∨ n = 7 ∨ n = 8 := by omega
                  rcases hcases with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
                  all_goals try omega
                  all_goals simp [arrive, atPhase, issue, fence, quietWait, notify, waitFor,
                    GridSignals.notify, GridSignals.waitFor] at hget
            obtain ⟨mem', pend', ret, hf⟩ := hfire_exists
            have grp : FireGroup (p.launch w) (Delivered.owner q) u.toMachine [x]
                ⟨mem', u.history ++ [.issued (Delivered.owner q) x], pend'⟩ [ret] :=
              .cons hacc hnoInFlight hnoFence hf (.nil _)
            have hst := step.fire hpc (by simpa using hwithin) grp
            have hrun1 := appendRun run (.cons hst (.nil _))
            obtain ⟨drainCs, u', hdrain, hu'p, hu'pc⟩ := drain_pending cap width hrun1
            have hrun2 := appendRun hrun1 hdrain
            have hu'pc_q : u'.pc (Delivered.owner q) = some (.ready (n + 1)) := by
              rw [hu'pc]; exact Function.update_self _ _ _
            obtain ⟨rest, v, hr, hvp, hvnot, hvpc⟩ := ih hrun2 hu'p
              (fun m hm => by
                rw [hu'pc_q] at hm; cases hm
                have := hwait x [] (fun _ => n + 1) hpc n hget rfl (by omega)
                omega)
              (fun _ _ _ hw => by rw [hu'pc_q] at hw; cases hw)
            refine ⟨.agent (Delivered.owner q) :: (drainCs ++ rest), v,
              .cons hst (appendRun hdrain hr), hvp, hvnot, fun b hb => ?_⟩
            rw [hvpc b hb, hu'pc]; exact Function.update_of_ne hb _ _
  intro cs u run hpend
  exact step_agent_progress (2 * p.ctaLen) run hpend (fun n _ => by omega) (fun _ _ _ _ n _ _ _ => by omega)

private theorem advance_list_to_wait {p : Params} (cap : p.FitsCapacity) (width : 0 < p.H)
    {w : CellWrites} {init : DistState} (qs : List (Route p.W)) :
    ∀ {cs u}, Run (p.launch w) ((p.launch w).initial init) cs u → u.pending = [] →
      ∃ rest v, Run (p.launch w) u rest v ∧ v.pending = [] ∧
        (∀ q ∈ qs, Occurrence.issued (Delivered.owner q) (p.notify q) ∈ v.history) := by
  induction qs with
  | nil => intro cs u _ hp; exact ⟨[], u, .nil _, hp, by simp⟩
  | cons q restQs ih =>
    intro cs u run hp
    obtain ⟨r1, v1, hrun1, hv1p, hnot1, _⟩ := advance_one_to_wait cap width q run hp
    have hrun_v1 := appendRun run hrun1
    obtain ⟨r2, v2, hrun2, hv2p, hnot2⟩ := ih hrun_v1 hv1p
    have hsub : ∀ {a b : Config Nat} {xs}, Run (p.launch w) a xs b → ∀ o ∈ a.history, o ∈ b.history := by
      intro a b xs hr_
      induction hr_ with
      | nil => exact fun _ h => h
      | cons st _ ihs =>
        intro o ho
        apply ihs
        cases st with
        | segment => exact List.mem_append.mpr (Or.inl ho)
        | fire _ _ g =>
          rw [fireHistory g]
          exact List.mem_append.mpr (Or.inl ho)
        | deliver => exact List.mem_append.mpr (Or.inl ho)
    refine ⟨r1 ++ r2, v2, appendRun hrun1 hrun2, hv2p, fun q' hq' => ?_⟩
    rcases List.mem_cons.mp hq' with rfl | hmem
    · exact hsub hrun2 _ hnot1
    · exact hnot2 q' hmem

private theorem finish_one_from_notified {p : Params} (cap : p.FitsCapacity) (width : 0 < p.H)
    {w : CellWrites} {init : DistState} (q : Route p.W) {cs u}
    (run : Run (p.launch w) ((p.launch w).initial init) cs u)
    (hp : u.pending = [])
    (hallNot : ∀ q' : Route p.W, Occurrence.issued (Delivered.owner q') (p.notify q') ∈ u.history) :
    ∃ rest v, Run (p.launch w) u rest v ∧ v.pending = [] ∧
      v.pc (Delivered.owner q) = none ∧ (∀ b, b ≠ Delivered.owner q → v.pc b = u.pc b) ∧
      (∀ q' : Route p.W, Occurrence.issued (Delivered.owner q') (p.notify q') ∈ v.history) := by
  have vval := runValues cap width run
  have hflag : u.mem.cell (GridSignals.word p.bank q.2 q.1) = .of .nat p.roundCount :=
    vval.notifiedFlag (q.2, q.1) (hallNot (q.2, q.1))
  have pos := runPosition run (Delivered.owner q)
  rw [plan_owner] at pos
  have hnot_in : p.notify q ∈ programEvents u.history (Delivered.owner q) :=
    List.mem_filterMap.mpr ⟨_, hallNot q, by simp⟩
  have hge_wait (n : Nat) (hseen : programEvents u.history (Delivered.owner q) = (p.ctaCode q).take n) :
      p.ctaLen - 1 ≤ n := by
    by_contra hlt
    have hle : n ≤ p.ctaLen - 2 := by omega
    rw [hseen] at hnot_in
    have hsub : p.notify q ∈ (p.ctaCode q).take (p.ctaLen - 2) := by
      have htake : ((p.ctaCode q).take (p.ctaLen - 2)).take n = (p.ctaCode q).take n := by
        rw [List.take_take, Nat.min_eq_left hle]
      rw [← htake] at hnot_in
      exact List.mem_of_mem_take hnot_in
    cases hc : p.combine <;> cases hqw : p.withQuiet <;>
      simp [ctaCode, ctaLen, hc, hqw, arrive, atPhase, issue, fence, quietWait, notify,
        GridSignals.notify] at hsub
  have step_finish {s : Config Nat} (hpc : s.pc (Delivered.owner q) = some (.ready p.ctaLen)) :
      step (p.launch w) s (.agent (Delivered.owner q))
        { s with
          history := s.history ++ [.segment (Delivered.owner q) ∅ ∅]
          pc := Function.update s.pc (Delivered.owner q) none } := by
    have hnone : (p.plan (Delivered.owner q))[p.ctaLen]? = none := by
      rw [plan_owner, List.getElem?_eq_none (by rw [ctaCode_length])]
    have h := step.segment (l := p.launch w) hpc rfl rfl (fun _ hm => by simp [launch] at hm) rfl
    simpa [launch, hnone, Next.cursor] using h
  have step_fire_wait {cs' s} (hrun_s : Run (p.launch w) ((p.launch w).initial init) cs' s)
      (hflag_s : s.mem.cell (GridSignals.word p.bank q.2 q.1) = .of .nat p.roundCount)
      (hpc : s.pc (Delivered.owner q) = some (.waiting (p.waitFor q) [] (fun _ => p.ctaLen))) :
      step (p.launch w) s (.agent (Delivered.owner q))
        { s with
          history := s.history ++ [.issued (Delivered.owner q) (p.waitFor q)]
          pc := Function.update s.pc (Delivered.owner q) (some (.ready p.ctaLen)) } := by
    have hin : p.waitFor q ∈ p.plan (Delivered.owner q) := by
      rw [plan_owner]; exact List.mem_of_getElem? (ctaCode_last p q)
    have hacc := accessible_of_plan hin
    have hwithin := owner_within_of_plan hin
    have hnoInFlight : ∀ k' addr m', (k', addr, m') ∈ (p.waitFor q).event.accesses → ¬ InFlight s.trace addr := by
      intro k' addr m' hm
      simp [waitFor, GridSignals.waitFor, Event.accesses] at hm
      obtain ⟨_, rfl, _⟩ := hm
      exact flag_not_inFlight hrun_s rfl
    have hread : s.toMachine.count? (p.launch w).initialCount (.word (GridSignals.word p.bank q.2 q.1)) =
        some p.roundCount := by
      change (s.mem.cell (GridSignals.word p.bank q.2 q.1)).readAs .nat = some p.roundCount
      rw [hflag_s]; rfl
    have grp : FireGroup (p.launch w) (Delivered.owner q) s.toMachine [p.waitFor q]
        ⟨s.mem, s.history ++ [.issued (Delivered.owner q) (p.waitFor q)], s.pending⟩
        [some (.of .nat p.roundCount)] :=
      .cons hacc hnoInFlight (not_pendingFence hrun_s hin) (.wait _ _ _ _ _ p.roundCount hread rfl) (.nil _)
    exact step.fire hpc (by simpa using hwithin) grp
  have carry_not {s v : Config Nat} {xs} (hr : Run (p.launch w) s xs v)
      (h : ∀ q' : Route p.W, Occurrence.issued (Delivered.owner q') (p.notify q') ∈ s.history) :
      ∀ q' : Route p.W, Occurrence.issued (Delivered.owner q') (p.notify q') ∈ v.history := by
    induction hr with
    | nil => exact h
    | cons st _ ih =>
      apply ih
      intro q'
      cases st with
      | segment => exact List.mem_append_left _ (h q')
      | fire _ _ g => rw [fireHistory g]; exact List.mem_append_left _ (h q')
      | deliver => exact List.mem_append_left _ (h q')
  cases hpc : u.pc (Delivered.owner q) with
  | none => exact ⟨[], u, .nil _, hp, hpc, fun _ _ => rfl, hallNot⟩
  | some cur =>
    rw [hpc] at pos
    cases cur with
    | ready n =>
      have hge := hge_wait n pos.2
      have hle : n ≤ p.ctaLen := by rw [← ctaCode_length p q]; exact pos.1
      by_cases hlast : n = p.ctaLen
      · subst hlast
        have hst := step_finish hpc
        refine ⟨[.agent (Delivered.owner q)], _, .cons hst (.nil _), hp,
          by simp [Function.update_self], fun b hb => by simp [Function.update_of_ne hb],
          carry_not (.cons hst (.nil _)) hallNot⟩
      · have hn : n = p.ctaLen - 1 := by omega
        subst hn
        have hget : (p.plan (Delivered.owner q))[p.ctaLen - 1]? = some (p.waitFor q) := by
          rw [plan_owner]; exact ctaCode_last p q
        let s1 : Config Nat :=
          { u with
            history := u.history ++ [.segment (Delivered.owner q) ∅ ∅]
            pc := Function.update u.pc (Delivered.owner q)
              (some (.waiting (p.waitFor q) [] (fun _ => p.ctaLen))) }
        have hst1 : step (p.launch w) u (.agent (Delivered.owner q)) s1 := by
          have h := step.segment (l := p.launch w) hpc rfl rfl (fun _ hm => by simp [launch] at hm) rfl
          have hadd : p.ctaLen - 1 + 1 = p.ctaLen := by unfold ctaLen; cases p.combine <;> cases p.withQuiet <;> simp
          simpa [s1, launch, hget, Next.cursor, hadd] using h
        have hrun1 := appendRun run (.cons hst1 (.nil _))
        let s2 : Config Nat :=
          { s1 with
            history := s1.history ++ [.issued (Delivered.owner q) (p.waitFor q)]
            pc := Function.update s1.pc (Delivered.owner q) (some (.ready p.ctaLen)) }
        have hst2 : step (p.launch w) s1 (.agent (Delivered.owner q)) s2 :=
          step_fire_wait hrun1 hflag (Function.update_self (Delivered.owner q) _ _)
        have hst3 := step_finish (s := s2) (Function.update_self (Delivered.owner q) _ _)
        have htot := Run.cons hst1 (.cons hst2 (.cons hst3 (.nil _)))
        refine ⟨_, _, htot, hp, Function.update_self (Delivered.owner q) _ _,
          fun b hb => by
            change Function.update (Function.update (Function.update u.pc _ _) _ _) _ _ b = u.pc b
            rw [Function.update_of_ne hb, Function.update_of_ne hb, Function.update_of_ne hb],
          carry_not htot hallNot⟩
    | waiting x xs k_ =>
      obtain ⟨n, ev, hget, rfl, rfl, rfl, hseen⟩ := pos
      have hge := hge_wait n hseen
      have hlt : n < p.ctaLen := by rw [← ctaCode_length p q]; exact (List.getElem?_eq_some_iff.mp hget).1
      have hn : n = p.ctaLen - 1 := by omega
      subst hn
      have heq : x = p.waitFor q := by rw [ctaCode_last] at hget; exact Option.some.inj hget.symm
      subst heq
      have hadd : p.ctaLen - 1 + 1 = p.ctaLen := by unfold ctaLen; cases p.combine <;> cases p.withQuiet <;> simp
      rw [hadd] at hpc
      let s2 : Config Nat :=
        { u with
          history := u.history ++ [.issued (Delivered.owner q) (p.waitFor q)]
          pc := Function.update u.pc (Delivered.owner q) (some (.ready p.ctaLen)) }
      have hst2 : step (p.launch w) u (.agent (Delivered.owner q)) s2 :=
        step_fire_wait run hflag hpc
      have hst3 := step_finish (s := s2) (Function.update_self (Delivered.owner q) _ _)
      have htot := Run.cons hst2 (.cons hst3 (.nil _))
      refine ⟨_, _, htot, hp, Function.update_self (Delivered.owner q) _ _,
        fun b hb => by
          change Function.update (Function.update u.pc _ _) _ _ b = u.pc b
          rw [Function.update_of_ne hb, Function.update_of_ne hb],
        carry_not htot hallNot⟩

private theorem finish_list_from_notified {p : Params} (cap : p.FitsCapacity) (width : 0 < p.H)
    {w : CellWrites} {init : DistState} (qs : List (Route p.W)) :
    ∀ {cs u}, Run (p.launch w) ((p.launch w).initial init) cs u → u.pending = [] →
      (∀ q' : Route p.W, Occurrence.issued (Delivered.owner q') (p.notify q') ∈ u.history) →
      ∃ rest v, Run (p.launch w) u rest v ∧ v.pending = [] ∧
        (∀ q ∈ qs, v.pc (Delivered.owner q) = none) ∧
        (∀ b, (∀ q ∈ qs, b ≠ Delivered.owner q) → v.pc b = u.pc b) := by
  induction qs with
  | nil => intro cs u _ hp _; exact ⟨[], u, .nil _, hp, by simp, fun _ _ => rfl⟩
  | cons q restQs ih =>
    intro cs u run hp hallNot
    obtain ⟨r1, v1, hrun1, hv1p, hv1q, hv1other, hallNot1⟩ :=
      finish_one_from_notified cap width q run hp hallNot
    obtain ⟨r2, v2, hrun2, hv2p, hv2rest, hv2other⟩ := ih (appendRun run hrun1) hv1p hallNot1
    refine ⟨r1 ++ r2, v2, appendRun hrun1 hrun2, hv2p, fun q' hq' => ?_, fun b hb => ?_⟩
    · rcases List.mem_cons.mp hq' with rfl | hmem
      · by_cases hdup : q' ∈ restQs
        · exact hv2rest q' hdup
        · rw [hv2other (Delivered.owner q') (fun q'' hq'' heq => hdup (owner_inj heq ▸ hq'')), hv1q]
      · exact hv2rest q' hmem
    · rw [hv2other b (fun q'' hq'' => hb q'' (List.mem_cons_of_mem q hq'')),
          hv1other b (hb q List.mem_cons_self)]

/-- Deadlock-freedom (`CanCompleteFromEveryPrefix`, signed #50): every reachable finite prefix
of `p.launch w` extends to a `Complete` configuration across all `W × W` routes. -/
theorem can_complete_from_every_prefix (p : Params) (cap : p.FitsCapacity) (width : 0 < p.H)
    (w : CellWrites) (init : DistState) :
    CanCompleteFromEveryPrefix (p.launch w) init := by
  intro cs f run
  obtain ⟨r1, f1, hrun1, hf1p, _⟩ := drain_pending cap width run
  have hrun_f1 := appendRun run hrun1
  obtain ⟨r2, f2, hrun2, hf2p, hf2not⟩ := advance_list_to_wait cap width (RoutedLaunch.grid p.W) hrun_f1 hf1p
  have hallNot : ∀ q : Route p.W, Occurrence.issued (Delivered.owner q) (p.notify q) ∈ f2.history :=
    fun q => hf2not q (RoutedLaunch.mem_grid q.1 q.2)
  have hrun_f2 := appendRun hrun_f1 hrun2
  obtain ⟨r3, g, hrun3, hgp, hgDone, _⟩ := finish_list_from_notified cap width (RoutedLaunch.grid p.W) hrun_f2 hf2p hallNot
  refine ⟨r1 ++ r2 ++ r3, g, appendRun (appendRun hrun1 hrun2) hrun3, ?_, by simp [hgp]⟩
  intro a
  cases hq : agentRoute p.W a with
  | none => exact (unstarted_pc_none (appendRun hrun_f2 hrun3) hq).1
  | some q =>
    rw [owner_of_agentRoute hq]
    exact hgDone q (RoutedLaunch.mem_grid q.1 q.2)

/-- Existential completion (`Completes`): `p.launch w` admits a completing, data-race-free
schedule across all `W × W` routes. -/
theorem completes (p : Params) (cap : p.FitsCapacity) (width : 0 < p.H)
    (w : CellWrites) (init : DistState) :
    Completes (p.launch w) init := by
  obtain ⟨cs, f, run, done_⟩ := can_complete_from_every_prefix p cap width w init [] _ (.nil _)
  exact ⟨cs, f, run, done_, drf p cap width w init cs f run⟩

/-! ### Negative example on arbitrary `W × W` grids: without issuer quiet, `SET` and `EQ` fire while data is still pending -/

/-- Without issuer quiet (`withQuiet = false`), for any route `q : Fin W × Fin W`, there is a
reachable schedule in which CTA `q` fires `SET` and reciprocal CTA `(q.2, q.1)` completes its
`EQ` wait while CTA `q`'s payload NBI transfer `dataTx q` is still pending (undelivered). -/
theorem unquiet_signal_before_delivery (p : Params) (hnoQ : p.withQuiet = Bool.false)
    (w : CellWrites) (init : DistState) (q : Route p.W) :
    ∃ cs f, Run (p.launch w) ((p.launch w).initial init) cs f ∧
      Occurrence.issued (Delivered.owner q) (p.notify q) ∈ f.history ∧
      Occurrence.issued (Delivered.owner (q.2, q.1)) (p.waitFor (q.2, q.1)) ∈ f.history ∧
      ∃ o ∈ f.pending, o.owner = Delivered.owner q ∧ o.transfer = p.dataTx q := by
  -- Helper: run CTA `r` from pc `0` through `notify r` without delivering any pending transfer.
  have run_cta_to_notify (r : Route p.W) {cs0 s0}
      (hrun0 : Run (p.launch w) ((p.launch w).initial init) cs0 s0)
      (hpc0 : s0.pc (Delivered.owner r) = some (.ready 0)) :
      ∃ cs1 s1, Run (p.launch w) s0 cs1 s1 ∧
        s1.pc (Delivered.owner r) = some (.ready (p.ctaLen - 1)) ∧
        Occurrence.issued (Delivered.owner r) (p.notify r) ∈ s1.history ∧
        (∃ o ∈ s1.pending, o.owner = Delivered.owner r ∧ o.transfer = p.dataTx r) ∧
        (∀ o ∈ s0.pending, o ∈ s1.pending) ∧
        (∀ o ∈ s0.history, o ∈ s1.history) ∧
        (∀ b, b ≠ Delivered.owner r → s1.pc b = s0.pc b) ∧
        (s1.mem.cell (GridSignals.word p.bank r.1 r.2) = .of .nat p.roundCount) ∧
        (∀ r' : Route p.W, r' ≠ r → s1.mem.cell (GridSignals.word p.bank r'.1 r'.2) =
          s0.mem.cell (GridSignals.word p.bank r'.1 r'.2)) := by
    have step_one (n : Nat) {cs s} (hr : Run (p.launch w) ((p.launch w).initial init) cs s)
        (hpc : s.pc (Delivered.owner r) = some (.ready n)) (ev : Emission)
        (hget : (p.ctaCode r)[n]? = some ev)
        {mem' pend' ret}
        (hf : Fire (p.launch w)
          ({ s with
             history := s.history ++ [.segment (Delivered.owner r) ∅ ∅]
             pc := Function.update s.pc (Delivered.owner r) (some (.waiting ev [] (fun _ => n + 1))) } : Config Nat).toMachine
          ev mem' pend' ret) :
        ∃ s', Run (p.launch w) s [.agent (Delivered.owner r), .agent (Delivered.owner r)] s' ∧
          s'.pc = Function.update s.pc (Delivered.owner r) (some (.ready (n + 1))) ∧
          s'.mem = mem' ∧ s'.pending = pend' ∧
          s'.history = s.history ++ [.segment (Delivered.owner r) ∅ ∅, .issued (Delivered.owner r) ev] := by
      have hget' : (p.plan (Delivered.owner r))[n]? = some ev := by rw [plan_owner]; exact hget
      let sMid : Config Nat :=
        { s with
          history := s.history ++ [.segment (Delivered.owner r) ∅ ∅]
          pc := Function.update s.pc (Delivered.owner r) (some (.waiting ev [] (fun _ => n + 1))) }
      have hst1 : step (p.launch w) s (.agent (Delivered.owner r)) sMid := by
        have h := step.segment (l := p.launch w) hpc rfl rfl (fun _ hm => by simp [launch] at hm) rfl
        simpa [sMid, launch, hget', Next.cursor] using h
      have hrun1 := appendRun hr (.cons hst1 (.nil _))
      have hin : ev ∈ p.plan (Delivered.owner r) := List.mem_of_getElem? hget'
      have hwithin := owner_within_of_plan hin
      have hacc := accessible_of_plan hin
      have hnoInFlight : ∀ k' addr m', (k', addr, m') ∈ ev.event.accesses → ¬ InFlight sMid.trace addr := by
        intro k' addr m' hm
        have hcl := emit_cases (by rwa [plan_owner] at hin)
        rcases hcl with rfl | rfl | rfl | ⟨_, rfl⟩ | rfl | ⟨_, rfl⟩ | rfl | rfl | rfl
        all_goals simp [arrive, atPhase, phaseOf, issue, fence, quietWait, notify, waitFor,
          GridSignals.notify, GridSignals.waitFor, Event.accesses, Bump.accesses,
          dataTx, headerTx, Delivered.transfer] at hm
        all_goals obtain ⟨_, rfl, _⟩ := hm
        all_goals exact flag_not_inFlight hrun1 rfl
      have grp : FireGroup (p.launch w) (Delivered.owner r) sMid.toMachine [ev]
          ⟨mem', sMid.history ++ [.issued (Delivered.owner r) ev], pend'⟩ [ret] :=
        .cons hacc hnoInFlight (not_pendingFence hrun1 hin) hf (.nil _)
      have hst2 := step.fire (l := p.launch w) (s := sMid) (Function.update_self _ _ _)
        (by simpa using hwithin) grp
      refine ⟨_, .cons hst1 (.cons hst2 (.nil _)), ?_, rfl, rfl, by simp [sMid, List.append_assoc]⟩
      funext b
      by_cases hb : b = Delivered.owner r
      · subst hb; simp [sMid, Function.update_self]
      · simp [sMid, Function.update_of_ne hb]
    have hseg_trace (s : Config Nat) (c_ : Cursor Nat) :
        ({ s with
           history := s.history ++ [.segment (Delivered.owner r) ∅ ∅]
           pc := Function.update s.pc (Delivered.owner r) (some c_) } : Config Nat).trace = s.trace := by
      simp [Machine.trace, List.filterMap_append, Occurrence.event?]
    -- Step 0: arrive
    obtain ⟨s1, hr1, hpc1, hmem1, hpend1, hhist1⟩ := step_one 0 hrun0 hpc0 (arrive r)
      (by simp [ctaCode]) (.bump _ _ _ (fun _ => rfl))
    have hrun1 := appendRun hrun0 hr1
    -- Step 1: atPhase 1
    have hph1 : 1 ≤ Counter.value (p.launch w).initialCount s1.trace (phaseOf r) := by
      rw [counter_value_phase hrun1 r, hhist1]
      have hmem : arrive r ∈ programEvents (s0.history ++ [.segment (Delivered.owner r) ∅ ∅, .issued (Delivered.owner r) (arrive r)]) (Delivered.owner r) := by
        simp [programEvents, List.filterMap_append]
      have hposA : 0 < (programEvents _ (Delivered.owner r)).countP (fun e => decide (e.event = (arrive r).event)) :=
        List.countP_pos_iff.mpr ⟨arrive r, hmem, by simp⟩
      omega
    obtain ⟨s2, hr2, hpc2, hmem2, hpend2, hhist2⟩ := step_one 1 hrun1 (by rw [hpc1, Function.update_self]) (atPhase r 1)
      (by simp [ctaCode]) (.wait _ _ _ _ _ _ rfl (by change 1 ≤ Counter.value _ _ _; rw [hseg_trace]; exact hph1))
    have hrun2 := appendRun hrun1 hr2
    -- Step 2: issue dataTx
    obtain ⟨s3, hr3, hpc3, hmem3, hpend3, hhist3⟩ := step_one 2 hrun2 (by rw [hpc2, Function.update_self]) (issue r (p.dataTx r))
      (by simp [ctaCode]) (.initiate _ _ (by simp [dataTx, Delivered.transfer]))
    have hrun3 := appendRun hrun2 hr3
    -- Branch on `p.combine` (dispatch has step 3 = headerTx; combine skips straight to fence).
    cases hc : p.combine
    · -- Dispatch (`combine = false`, `withQuiet = false`, `ctaLen = 9`, `notify` at index 7)
      obtain ⟨s4, hr4, hpc4, hmem4, hpend4, hhist4⟩ := step_one 3 hrun3 (by rw [hpc3, Function.update_self]) (issue r (p.headerTx r))
        (by simp [ctaCode, hc]) (.initiate _ _ (by simp [headerTx, Delivered.transfer]))
      have hrun4 := appendRun hrun3 hr4
      obtain ⟨s5, hr5, hpc5, hmem5, hpend5, hhist5⟩ := step_one 4 hrun4 (by rw [hpc4, Function.update_self]) (fence r)
        (by simp [ctaCode, hc, hnoQ]) (.fence _ _)
      have hrun5 := appendRun hrun4 hr5
      obtain ⟨s6, hr6, hpc6, hmem6, hpend6, hhist6⟩ := step_one 5 hrun5 (by rw [hpc5, Function.update_self]) (arrive r)
        (by simp [ctaCode, hc, hnoQ]) (.bump _ _ _ (fun _ => rfl))
      have hrun6 := appendRun hrun5 hr6
      have hph2 : 2 ≤ Counter.value (p.launch w).initialCount s6.trace (phaseOf r) := by
        rw [counter_value_phase hrun6 r]
        have hpos6 := runPosition hrun6 (Delivered.owner r)
        rw [plan_owner, hpc6, Function.update_self] at hpos6
        rw [hpos6.2]
        simp [ctaCode, hc, hnoQ, arrive, atPhase, issue, fence]
      obtain ⟨s7, hr7, hpc7, hmem7, hpend7, hhist7⟩ := step_one 6 hrun6 (by rw [hpc6, Function.update_self]) (atPhase r 2)
        (by simp [ctaCode, hc, hnoQ]) (.wait _ _ _ _ _ _ rfl (by change 2 ≤ Counter.value _ _ _; rw [hseg_trace]; exact hph2))
      have hrun7 := appendRun hrun6 hr7
      obtain ⟨s8, hr8, hpc8, hmem8, hpend8, hhist8⟩ := step_one 7 hrun7 (by rw [hpc7, Function.update_self]) (p.notify r)
        (by simp [ctaCode, hc, hnoQ]) (.bump _ _ 0 (fun h => by cases h))
      have htot := appendRun (appendRun (appendRun (appendRun (appendRun (appendRun (appendRun hr1 hr2) hr3) hr4) hr5) hr6) hr7) hr8
      refine ⟨_, s8, htot, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
      · rw [hpc8, Function.update_self]; simp [ctaLen, hc, hnoQ]
      · rw [hhist8]; simp
      · refine ⟨⟨Delivered.owner r, p.dataTx r, (s2.history ++ [Occurrence.segment (Delivered.owner r) ∅ ∅]).length, none⟩, ?_, rfl, rfl⟩
        rw [hpend8, hpend7, hpend6, hpend5, hpend4, hpend3]; simp [dataTx, Delivered.transfer]
      · intro o ho; rw [hpend8, hpend7, hpend6, hpend5, hpend4, hpend3, hpend2, hpend1]; simp [ho]
      · intro o ho; rw [hhist8, hhist7, hhist6, hhist5, hhist4, hhist3, hhist2, hhist1]; simp [ho]
      · intro b hb; rw [hpc8, Function.update_of_ne hb, hpc7, Function.update_of_ne hb,
          hpc6, Function.update_of_ne hb, hpc5, Function.update_of_ne hb,
          hpc4, Function.update_of_ne hb, hpc3, Function.update_of_ne hb,
          hpc2, Function.update_of_ne hb, hpc1, Function.update_of_ne hb]
      · rw [hmem8]; simp only [launch, bumpMem, SignalOp.apply]; exact w.read_same _ _ _
      · intro r' hne
        rw [hmem8]; simp only [launch, bumpMem, SignalOp.apply]
        rw [w.read_other _ _ _ _ (fun heq => hne (by
          have h := (GridSignals.word_eq (W := p.W)).mp heq
          exact Prod.ext h.2.1 h.2.2)),
          hmem7, hmem6, hmem5, hmem4, hmem3, hmem2, hmem1]
        simp [bumpMem, phaseOf]
    · -- Combine (`combine = true`, `withQuiet = false`, `ctaLen = 8`, `notify` at index 6)
      obtain ⟨s4, hr4, hpc4, hmem4, hpend4, hhist4⟩ := step_one 3 hrun3 (by rw [hpc3, Function.update_self]) (fence r)
        (by simp [ctaCode, hc, hnoQ]) (.fence _ _)
      have hrun4 := appendRun hrun3 hr4
      obtain ⟨s5, hr5, hpc5, hmem5, hpend5, hhist5⟩ := step_one 4 hrun4 (by rw [hpc4, Function.update_self]) (arrive r)
        (by simp [ctaCode, hc, hnoQ]) (.bump _ _ _ (fun _ => rfl))
      have hrun5 := appendRun hrun4 hr5
      have hph2 : 2 ≤ Counter.value (p.launch w).initialCount s5.trace (phaseOf r) := by
        rw [counter_value_phase hrun5 r]
        have hpos5 := runPosition hrun5 (Delivered.owner r)
        rw [plan_owner, hpc5, Function.update_self] at hpos5
        rw [hpos5.2]
        simp [ctaCode, hc, hnoQ, arrive, atPhase, issue, fence]
      obtain ⟨s6, hr6, hpc6, hmem6, hpend6, hhist6⟩ := step_one 5 hrun5 (by rw [hpc5, Function.update_self]) (atPhase r 2)
        (by simp [ctaCode, hc, hnoQ]) (.wait _ _ _ _ _ _ rfl (by change 2 ≤ Counter.value _ _ _; rw [hseg_trace]; exact hph2))
      have hrun6 := appendRun hrun5 hr6
      obtain ⟨s7, hr7, hpc7, hmem7, hpend7, hhist7⟩ := step_one 6 hrun6 (by rw [hpc6, Function.update_self]) (p.notify r)
        (by simp [ctaCode, hc, hnoQ]) (.bump _ _ 0 (fun h => by cases h))
      have htot := appendRun (appendRun (appendRun (appendRun (appendRun (appendRun hr1 hr2) hr3) hr4) hr5) hr6) hr7
      refine ⟨_, s7, htot, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
      · rw [hpc7, Function.update_self]; simp [ctaLen, hc, hnoQ]
      · rw [hhist7]; simp
      · refine ⟨⟨Delivered.owner r, p.dataTx r, (s2.history ++ [Occurrence.segment (Delivered.owner r) ∅ ∅]).length, none⟩, ?_, rfl, rfl⟩
        rw [hpend7, hpend6, hpend5, hpend4, hpend3]; simp [dataTx, Delivered.transfer]
      · intro o ho; rw [hpend7, hpend6, hpend5, hpend4, hpend3, hpend2, hpend1]; simp [ho]
      · intro o ho; rw [hhist7, hhist6, hhist5, hhist4, hhist3, hhist2, hhist1]; simp [ho]
      · intro b hb; rw [hpc7, Function.update_of_ne hb, hpc6, Function.update_of_ne hb,
          hpc5, Function.update_of_ne hb, hpc4, Function.update_of_ne hb,
          hpc3, Function.update_of_ne hb, hpc2, Function.update_of_ne hb,
          hpc1, Function.update_of_ne hb]
      · rw [hmem7]; simp only [launch, bumpMem, SignalOp.apply]; exact w.read_same _ _ _
      · intro r' hne
        rw [hmem7]; simp only [launch, bumpMem, SignalOp.apply]
        rw [w.read_other _ _ _ _ (fun heq => hne (by
          have h := (GridSignals.word_eq (W := p.W)).mp heq
          exact Prod.ext h.2.1 h.2.2)),
          hmem6, hmem5, hmem4, hmem3, hmem2, hmem1]
        simp [bumpMem, phaseOf]
  -- Helper: fire `waitFor r` from `pc = ready (ctaLen - 1)` when `word bank r.2 r.1 = roundCount`.
  have run_wait (r : Route p.W) {cs s} (hr : Run (p.launch w) ((p.launch w).initial init) cs s)
      (hpc : s.pc (Delivered.owner r) = some (.ready (p.ctaLen - 1)))
      (hflag : s.mem.cell (GridSignals.word p.bank r.2 r.1) = .of .nat p.roundCount) :
      ∃ s', Run (p.launch w) s [.agent (Delivered.owner r), .agent (Delivered.owner r)] s' ∧
        s'.pending = s.pending ∧
        s'.history = s.history ++ [.segment (Delivered.owner r) ∅ ∅, .issued (Delivered.owner r) (p.waitFor r)] := by
    have hget : (p.plan (Delivered.owner r))[p.ctaLen - 1]? = some (p.waitFor r) := by
      rw [plan_owner]; exact ctaCode_last p r
    let sMid : Config Nat :=
      { s with
        history := s.history ++ [.segment (Delivered.owner r) ∅ ∅]
        pc := Function.update s.pc (Delivered.owner r) (some (.waiting (p.waitFor r) [] (fun _ => p.ctaLen - 1 + 1))) }
    have hst1 : step (p.launch w) s (.agent (Delivered.owner r)) sMid := by
      have h := step.segment (l := p.launch w) hpc rfl rfl (fun _ hm => by simp [launch] at hm) rfl
      simpa [sMid, launch, hget, Next.cursor] using h
    have hrun1 := appendRun hr (.cons hst1 (.nil _))
    have hin : p.waitFor r ∈ p.plan (Delivered.owner r) := List.mem_of_getElem? hget
    have hacc := accessible_of_plan hin
    have hwithin := owner_within_of_plan hin
    have hnoInFlight : ∀ k' addr m', (k', addr, m') ∈ (p.waitFor r).event.accesses → ¬ InFlight sMid.trace addr := by
      intro k' addr m' hm
      simp [waitFor, GridSignals.waitFor, Event.accesses] at hm
      obtain ⟨_, rfl, _⟩ := hm
      exact flag_not_inFlight hrun1 rfl
    have hread : sMid.toMachine.count?
        (p.launch w).initialCount (.word (GridSignals.word p.bank r.2 r.1)) = some p.roundCount := by
      change (s.mem.cell (GridSignals.word p.bank r.2 r.1)).readAs .nat = some p.roundCount
      rw [hflag]; rfl
    have grp : FireGroup (p.launch w) (Delivered.owner r) sMid.toMachine
        [p.waitFor r]
        ⟨sMid.mem, sMid.history ++ [.issued (Delivered.owner r) (p.waitFor r)], sMid.pending⟩
        [some (.of .nat p.roundCount)] :=
      .cons hacc hnoInFlight (not_pendingFence hrun1 hin) (.wait _ _ _ _ _ p.roundCount hread rfl) (.nil _)
    have hst2 := step.fire (l := p.launch w) (s := sMid) (by change Function.update _ _ _ _ = _; exact Function.update_self _ _ _)
      (by simpa using hwithin) grp
    exact ⟨_, .cons hst1 (.cons hst2 (.nil _)), rfl, by simp [sMid, List.append_assoc]⟩
  -- Run CTA `q` through `notify q`; then either `q.1 = q.2` (run `waitFor q` directly) or
  -- run `(q.2, q.1)` through `notify (q.2, q.1)` and then `waitFor (q.2, q.1)`.
  have hpc0 (r : Route p.W) : ((p.launch w).initial init).pc (Delivered.owner r) = some (.ready 0) := by
    simp [Launch.initial, launch, agentRoute_owner]
  obtain ⟨cs1, s1, hr1, hpc1, hnot1, ⟨o, ho1, hown1, htr1⟩, _, _, hother1, hflag1, _⟩ :=
    run_cta_to_notify q (.nil _) (hpc0 q)
  by_cases hdiag : (q.2, q.1) = q
  · -- Diagonal self-route `(s, s)`: `waitFor (q.2, q.1) = waitFor q` is already enabled!
    have hflag1' : s1.mem.cell (GridSignals.word p.bank q.1 q.2) = .of .nat p.roundCount := hflag1
    have hpc1' : s1.pc (Delivered.owner (q.2, q.1)) = some (.ready (p.ctaLen - 1)) := by rw [hdiag]; exact hpc1
    obtain ⟨s2, hr2, hpend2, hhist2⟩ := run_wait (q.2, q.1) hr1 hpc1' hflag1'
    refine ⟨_, s2, appendRun hr1 hr2, ?_, ?_, o, hpend2.symm ▸ ho1, hown1, htr1⟩
    · rw [hhist2]; simp [hnot1]
    · rw [hhist2]; simp
  · -- Off-diagonal route `q ≠ (q.2, q.1)`: advance `(q.2, q.1)` to `waitFor`, preserving `q`'s flag & pending ticket!
    have hne_owner : Delivered.owner (q.2, q.1) ≠ Delivered.owner q := fun h => hdiag (owner_inj h)
    have hpc_rev : s1.pc (Delivered.owner (q.2, q.1)) = some (.ready 0) := by
      rw [hother1 _ hne_owner]; exact hpc0 (q.2, q.1)
    obtain ⟨cs2, s2, hr2, hpc2, _, _, hpend_sub, hhist_sub, _, _, hflag_keep⟩ :=
      run_cta_to_notify (q.2, q.1) hr1 hpc_rev
    have hrun2 := appendRun hr1 hr2
    have hflag2 : s2.mem.cell (GridSignals.word p.bank q.1 q.2) = .of .nat p.roundCount := by
      rw [hflag_keep q (Ne.symm hdiag)]; exact hflag1
    obtain ⟨s3, hr3, hpend3, hhist3⟩ := run_wait (q.2, q.1) hrun2 hpc2 hflag2
    refine ⟨_, s3, appendRun hrun2 hr3, ?_, ?_, o, hpend3.symm ▸ hpend_sub o ho1, hown1, htr1⟩
    · rw [hhist3]; simp [hhist_sub _ hnot1]
    · rw [hhist3]; simp

#axiomsClean dispatch_dataTx_from_source
#axiomsClean combine_dataTx_from_source
#axiomsClean headerTx_from_source
#axiomsClean signals_from_source
#axiomsClean completed_cells
#axiomsClean completed_dispatch_s7
#axiomsClean completed_combine_s7
#axiomsClean completed_roundTrip
#axiomsClean sound_launch
#axiomsClean drf
#axiomsClean no_fault
#axiomsClean safe
#axiomsClean implements_all_dispatch
#axiomsClean implements_all_combine
#axiomsClean quiet_blocks_while_pending
#axiomsClean quiet_drains_before_notify
#axiomsClean can_complete_from_every_prefix
#axiomsClean completes
#axiomsClean unquiet_signal_before_delivery
#print_trust_assumptions implements_all_dispatch
#print_trust_assumptions implements_all_combine
#print_trust_assumptions completed_roundTrip
#print_trust_assumptions can_complete_from_every_prefix
#print_trust_assumptions unquiet_signal_before_delivery

end Params
end
end VeriTile.Bench.T04.GridCompleted
