-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a tutorials/04-deepseek-infer-all2all.py:94-276
-- Licence: MIT
-- Changes: a lock-step simulation between the whole lowered K6 launch and its projection.
import bench.dist.tutorials.T04.Proofs.WholeInit
import bench.dist.tutorials.T04.Proofs.WholeStageCopy
import bench.dist.tutorials.T04.Proofs.WholeView

/-!
# T04 whole launch: lock-step simulation with the projection (#1373, step 4)

The whole lowered K6 launch (`WholeLaunch.launch`, from `σ`) and its projection
(`HostReturnGrid.launch`, from `stage σ`) run in lock step: every step of one is matched by
the step of the other under the same `Choice`.

* `Sim` relates the two configurations. Histories agree position by position (`OccMatch`):
  segments of the same agent with possibly different footprints, the same issued events (the
  b1 quiet's wait differs only in its actor), the same deliveries. Pending transfers are
  equal. Memory is equal outside the staged cells of CTAs that have not run their staging
  segment yet; the projection holds the staged values (`stageValue`) on all staged cells.
  `CtaRel` and `HostRel` give each agent's position in both programs.
* The staging segment of a CTA (whole position 0 → 1) reads only its inputs and writes only
  its own staged cells (`stage_run`); the projection's matching segment is a no-op. After it
  the two memories agree on that CTA's staged cells.
* Staged cells are not touched by anything else: `proj_stage_access` classifies every access
  in a projection run to a staged cell as a load by a delivery of that CTA's own transfer.
  It uses `stageCells_apart` (`WholeInit`, stated over the projection's access list) and
  discharges the assumption made there: no signal or join word, host read, transfer
  destination or other CTA's source is a staged cell.
* `step_fwd` and `step_bwd` match one step; `whole_matched` and `proj_matched` lift this to
  runs from the initial states, together with equal completion and, at completion, equal
  cells.

The simulation is stated for both values of the b1 quiet flag `wq`: the whole launch with
`withQuiet = wq` against the projection `projQ wq` with the same flag. `wq = true` is the
launch of the K6 row (`projQ Bool.true` is `WholeInit.proj`); `wq = false` is the drop-quiet
mutation used by `WholeDrop`.

`Admissible` collects the hypotheses: the tier-A geometry fits, the round count fits the
signal operand, two ranks, CTA entry views, and a cell writer that keeps the rank count
(`KeepsRanks`). `admissible_example` shows they hold together.
-/

namespace VeriTile.Bench.T04.WholeSim
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open Delivered (Route)
open WholePath WholeStage WholeInit WholeView
open private deliverMemory bumpMem from VeriTile.Dist.Exec
open private prepareIn enterDist from VeriTile.Staging.Dist.TritonDistProgram
open private walk_one prepare_enter from bench.dist.tutorials.T04.Proofs.WholeView
open private tailCut code first_cut from bench.dist.tutorials.T04.Proofs.WholePath
open private stageCode_eq from bench.dist.tutorials.T04.Proofs.WholeStage
open private mem_stageCells from bench.dist.tutorials.T04.Proofs.WholeInit
open private issued_mem_plan segment_classified runTicketsAndDelivered ctaEmit_cases hostEmit_cases
  from bench.dist.tutorials.T04.Proofs.HostReturnGrid
open private idle from bench.dist.tutorials.T04.Proofs.WholeLaunch
noncomputable section
/-! ### Histories that differ in segment footprints and wait actors -/

/-- Occurrences at the same position of the two runs: two segments of the same agent, the
same issued event of the same program (up to the actor of a wait), or the same delivery. -/
def OccMatch : Occurrence → Occurrence → Prop
  | .segment a _ _, .segment b _ _ => a = b
  | .issued a x, .issued b y =>
      a = b ∧ (x = y ∨ (x.event = y.event ∧ x.data = y.data ∧ ∃ cn cmp n m, x.event = .wait cn cmp n m))
  | .delivered a t s, .delivered b u r => a = b ∧ t = u ∧ s = r
  | _, _ => False

/-- The events of a history, without their actors. -/
def evs (h : List Occurrence) : List Event := h.filterMap fun o => o.event?.map Prod.snd

theorem trace_snd (s : Machine) : s.trace.map Prod.snd = evs s.history := by
  simp only [Machine.trace, evs, List.map_filterMap]

theorem occMatch_event {o₁ o₂ : Occurrence} (h : OccMatch o₁ o₂) :
    o₁.event?.map Prod.snd = o₂.event?.map Prod.snd := by
  cases o₁ <;> cases o₂ <;> simp only [OccMatch] at h <;> simp only [Occurrence.event?, Option.map_none, Option.map_some]
  · obtain ⟨-, rfl | ⟨e, -⟩⟩ := h
    · rfl
    · rw [e]
  · obtain ⟨-, rfl, -⟩ := h; rfl

theorem evs_match {h₁ h₂ : List Occurrence} (h : List.Forall₂ OccMatch h₁ h₂) : evs h₁ = evs h₂ := by
  induction h with
  | nil => rfl
  | cons hx _ ih => simp only [evs, List.filterMap_cons] at ih ⊢; rw [occMatch_event hx]; split <;> simp_all

theorem fence_at {h₁ h₂ : List Occurrence} (h : List.Forall₂ OccMatch h₁ h₂) (i : Nat) (a : Agent) (m : Mode) :
    (h₁[i]? >>= Occurrence.event?) = some (a, .fence m) ↔ (h₂[i]? >>= Occurrence.event?) = some (a, .fence m) := by
  induction h generalizing i with
  | nil => simp
  | @cons o₁ o₂ _ _ hx _ ih =>
    cases i with
    | succ i => simpa using ih i
    | zero =>
      simp only [List.getElem?_cons_zero]
      show o₁.event? = _ ↔ o₂.event? = _
      cases o₁ <;> cases o₂ <;> simp only [OccMatch] at hx <;> simp only [Occurrence.event?, reduceCtorEq]
      · obtain ⟨rfl, rfl | ⟨e, -, cn, cmp, n, m', w⟩⟩ := hx
        · rfl
        · simp only [Option.some.injEq, Prod.mk.injEq]
          constructor
          · rintro ⟨-, f⟩; rw [f] at w; cases w
          · rintro ⟨-, f⟩; rw [e, f] at w; cases w
      · obtain ⟨rfl, rfl, -⟩ := hx; rfl

theorem value_congr {tr₁ tr₂ : Trace} (h : tr₁.map Prod.snd = tr₂.map Prod.snd) (init : Counter → Nat) (c : Counter) :
    Counter.value init tr₁ c = Counter.value init tr₂ c := by
  have e (tr : Trace) : Counter.value init tr c = (tr.map Prod.snd).foldl (fun v x =>
      match x.bump? with
      | some b => if b.counter = c then b.op.apply v b.amount else v
      | none => v) (init c) := by
    rw [List.foldl_map]; rfl
  rw [e, e, h]

theorem inFlight_congr {tr₁ tr₂ : Trace} (h : tr₁.map Prod.snd = tr₂.map Prod.snd) (p : Addr) :
    InFlight tr₁ p ↔ InFlight tr₂ p := by
  have hc (f : Event → Bool) : tr₁.countP (f ∘ Prod.snd) = tr₂.countP (f ∘ Prod.snd) := by
    rw [← List.countP_map, ← List.countP_map, h]
  have hp (t : Transfer) : t.pending tr₁ = t.pending tr₂ := by
    unfold Transfer.pending
    have h1 := hc (fun e => decide (e = .initiate t))
    have h2 := hc (fun e => decide (e = .complete t))
    simp only [Function.comp_def] at h1 h2
    rw [h1, h2]
  simp only [InFlight, hp]

/-- Two machines at the same position of the two runs. -/
structure MachMatch (s₁ s₂ : Machine) : Prop where
  hist : List.Forall₂ OccMatch s₁.history s₂.history
  pend : s₁.pending = s₂.pending

theorem MachMatch.trace {s₁ s₂ : Machine} (h : MachMatch s₁ s₂) : s₁.trace.map Prod.snd = s₂.trace.map Prod.snd := by
  rw [trace_snd, trace_snd, evs_match h.hist]

theorem MachMatch.length {s₁ s₂ : Machine} (h : MachMatch s₁ s₂) : s₁.history.length = s₂.history.length :=
  h.hist.length_eq

theorem MachMatch.inFlight {s₁ s₂ : Machine} (h : MachMatch s₁ s₂) (p : Addr) :
    InFlight s₁.trace p ↔ InFlight s₂.trace p := inFlight_congr h.trace p

theorem MachMatch.pendingFence {s₁ s₂ : Machine} (h : MachMatch s₁ s₂) (x : Emission) :
    PendingFence s₁ x ↔ PendingFence s₂ x := by
  simp only [PendingFence, PendingArrival, h.pend, fence_at h.hist]

theorem MachMatch.fencedBefore {s₁ s₂ : Machine} (h : MachMatch s₁ s₂) (x y : Outstanding) :
    FencedBefore s₁ x y ↔ FencedBefore s₂ x y := by
  simp only [FencedBefore, fence_at h.hist]

theorem count_congr {s₁ s₂ : Machine} (htr : s₁.trace.map Prod.snd = s₂.trace.map Prod.snd)
    (init : Counter → Nat) {c : Counter} (hw : ∀ p, c = .word p → s₁.mem.cell p = s₂.mem.cell p) :
    s₁.count? init c = s₂.count? init c := by
  cases c with
  | word p => simp only [Machine.count?, hw p rfl]
  | _ => simp only [Machine.count?, value_congr htr]

/-! ### Memory updates at the same cells with the same values -/

/-- From `m₁` to `m₁'` and from `m₂` to `m₂'`, every cell is unchanged on both sides, or is
in `A` and equal after. -/
def Upd (A : Addr → Prop) (m₁ m₁' m₂ m₂' : DistState) : Prop :=
  ∀ y, (m₁'.cell y = m₁.cell y ∧ m₂'.cell y = m₂.cell y) ∨ (A y ∧ m₁'.cell y = m₂'.cell y)

theorem Upd.refl {A : Addr → Prop} {m₁ m₂ : DistState} : Upd A m₁ m₁ m₂ m₂ := fun _ => Or.inl ⟨rfl, rfl⟩

theorem Upd.put (w : CellWrites) (m₁ m₂ : DistState) (p : Addr) (v : MemCell) :
    Upd (· = p) m₁ (w.put m₁ p v) m₂ (w.put m₂ p v) := by
  intro y
  by_cases h : y = p
  · subst h; exact Or.inr ⟨rfl, by rw [w.read_same, w.read_same]⟩
  · exact Or.inl ⟨w.read_other _ _ _ _ h, w.read_other _ _ _ _ h⟩

theorem Upd.trans {A : Addr → Prop} {m₁ m₁' m₁'' m₂ m₂' m₂'' : DistState}
    (h₁ : Upd A m₁ m₁' m₂ m₂') (h₂ : Upd A m₁' m₁'' m₂' m₂'') : Upd A m₁ m₁'' m₂ m₂'' := by
  intro y
  rcases h₂ y with ⟨e₁, e₂⟩ | ⟨ha, e⟩
  · rcases h₁ y with ⟨f₁, f₂⟩ | ⟨ha, f⟩
    · exact Or.inl ⟨e₁.trans f₁, e₂.trans f₂⟩
    · exact Or.inr ⟨ha, by rw [e₁, e₂, f]⟩
  · exact Or.inr ⟨ha, e⟩

theorem Upd.mono {A B : Addr → Prop} {m₁ m₁' m₂ m₂' : DistState} (hab : ∀ y, A y → B y)
    (h : Upd A m₁ m₁' m₂ m₂') : Upd B m₁ m₁' m₂ m₂' := by
  intro y
  rcases h y with e | ⟨ha, e⟩
  · exact Or.inl e
  · exact Or.inr ⟨hab y ha, e⟩

/-- Rank count and every agent's local part are kept. -/
def Calm (m m' : DistState) : Prop := m'.numRanks = m.numRanks ∧ ∀ a, DistState.SameLocal a m m'

theorem sameLocal_trans {a : Agent} {m₁ m₂ m₃ : DistState} (h₁ : DistState.SameLocal a m₁ m₂)
    (h₂ : DistState.SameLocal a m₂ m₃) : DistState.SameLocal a m₁ m₃ := by
  unfold DistState.SameLocal at *
  calc { m₁.view a with mem := (m₃.view a).mem } = { m₂.view a with mem := (m₃.view a).mem } := by
        conv_rhs => rw [← h₁]
    _ = m₃.view a := h₂

theorem Calm.refl (m : DistState) : Calm m m := ⟨rfl, fun _ => rfl⟩

theorem Calm.trans {m₁ m₂ m₃ : DistState} (h₁ : Calm m₁ m₂) (h₂ : Calm m₂ m₃) : Calm m₁ m₃ :=
  ⟨h₂.1.trans h₁.1, fun a => sameLocal_trans (h₁.2 a) (h₂.2 a)⟩

/-- A writer that keeps the rank count. -/
def KeepsRanks (w : CellWrites) : Prop := ∀ s p v, (w.put s p v).numRanks = s.numRanks

theorem Calm.put {w : CellWrites} (hw : KeepsRanks w) (m : DistState) (p : Addr) (v : MemCell) :
    Calm m (w.put m p v) := ⟨hw m p v, fun a => w.local_frame m p v a⟩

/-! ### One fired event and one delivery on two machines -/

/-- The cells a fired event reads or writes in `Fire`. -/
def fireAddrs (x : Emission) : List Addr :=
  match x.event with
  | .access _ p _ => [p]
  | .wait (.word p) _ _ _ => [p]
  | .bump b => match b.counter with
    | .word p => [p]
    | _ => []
  | .initiate t => t.src
  | _ => []

/-- The cells a fired event may write. -/
def writeAddrs (x : Emission) : List Addr :=
  match x.event with
  | .initiate _ => []
  | _ => fireAddrs x

private theorem bump_upd (w : CellWrites) (m₁ m₂ : DistState) (b : Bump) (old : Nat) :
    Upd (fun y => b.counter = .word y) m₁ (bumpMem w m₁ b old) m₂ (bumpMem w m₂ b old) := by
  unfold bumpMem
  split
  · next p h => exact Upd.mono (fun y e => by rw [h, e]) (Upd.put w m₁ m₂ _ _)
  · exact Upd.refl

private theorem bump_calm {w : CellWrites} (hw : KeepsRanks w) (m : DistState) (b : Bump) (old : Nat) :
    Calm m (bumpMem w m b old) := by
  unfold bumpMem
  split
  · exact Calm.put hw _ _ _
  · exact Calm.refl _

/-- **Fire on two machines.** At matching machines that agree on the cells the event uses,
an emission fires on the second machine exactly as on the first, with the same new pending
list and result, and both memories change at the same written cells to the same values. -/
theorem fire_sim {P₁ P₂ : Type} {l₁ : Launch P₁} {l₂ : Launch P₂} (hc : l₁.cells = l₂.cells)
    (hi : l₁.initialCount = l₂.initialCount) {s₁ s₂ : Machine} (hm : MachMatch s₁ s₂) {x : Emission}
    (hag : ∀ y ∈ fireAddrs x, s₁.mem.cell y = s₂.mem.cell y) {m₁ : DistState} {ps : List Outstanding}
    {v : Option MemCell} (f : Fire l₁ s₁ x m₁ ps v) :
    ∃ m₂, Fire l₂ s₂ x m₂ ps v ∧ Upd (· ∈ writeAddrs x) s₁.mem m₁ s₂.mem m₂ := by
  have cnt {c : Counter} (hw : ∀ p, c = .word p → s₁.mem.cell p = s₂.mem.cell p) :
      s₁.count? l₁.initialCount c = s₂.count? l₂.initialCount c := by
    rw [← hi]; exact count_congr hm.trace _ hw
  cases f with
  | load a p m =>
    have := Fire.load (l := l₂) (s := s₂) a p m
    rw [← hag p (by simp [fireAddrs]), ← hm.pend] at this
    exact ⟨_, this, Upd.refl⟩
  | store a p m v =>
    have := Fire.store (l := l₂) (s := s₂) a p m v
    rw [← hm.pend, ← hc] at this
    exact ⟨_, this, Upd.mono (fun y e => by simp [writeAddrs, fireAddrs, e]) (Upd.put _ _ _ _ _)⟩
  | update a p m g =>
    have := Fire.update (l := l₂) (s := s₂) a p m g
    rw [← hm.pend, ← hc, ← hag p (by simp [fireAddrs])] at this
    exact ⟨_, this, Upd.mono (fun y e => by simp [writeAddrs, fireAddrs, e]) (Upd.put _ _ _ _ _)⟩
  | fence a m =>
    have := Fire.fence (l := l₂) (s := s₂) a m
    rw [← hm.pend] at this
    exact ⟨_, this, Upd.refl⟩
  | wait a c cmp n m old read enabled =>
    have read' : s₂.count? l₂.initialCount c = some old := by
      rw [← cnt (fun p e => hag p (by subst e; simp [fireAddrs]))]; exact read
    have := Fire.wait (l := l₂) (s := s₂) a c cmp n m old read' enabled
    rw [← hm.pend] at this
    exact ⟨_, this, Upd.refl⟩
  | bump a b old read =>
    have read' : b.op = .add → s₂.count? l₂.initialCount b.counter = some old := by
      intro op
      rw [← cnt (fun p e => hag p (by simp [fireAddrs, e]))]; exact read op
    have := Fire.bump (l := l₂) (s := s₂) a b old read'
    rw [← hm.pend, ← hc] at this
    exact ⟨_, this, Upd.mono (fun y e => by simp [writeAddrs, fireAddrs, e]) (bump_upd _ _ _ _ _)⟩
  | discardAdd a p n m old read =>
    have read' : s₂.count? l₂.initialCount (.word p) = some old := by
      rw [← cnt (fun p' e => hag p' (by cases e; simp [fireAddrs]))]; exact read
    have := Fire.discardAdd (l := l₂) (s := s₂) a p n m old read'
    rw [← hm.pend, ← hc] at this
    exact ⟨_, this, Upd.mono (fun y e => by simp [writeAddrs, fireAddrs, e]) (Upd.put _ _ _ _ _)⟩
  | initiate a t sizes =>
    have := Fire.initiate (l := l₂) (s := s₂) a t sizes
    have src : t.src.map s₂.mem.cell = t.src.map s₁.mem.cell :=
      List.map_congr_left (fun y hy => (hag y (by simpa [fireAddrs] using hy)).symm)
    rw [← hm.pend, ← hm.length, src] at this
    exact ⟨_, this, Upd.refl⟩

/-- A fired event keeps the rank count and every local part, for a writer that keeps the
rank count. -/
theorem fire_calm {P : Type} {l : Launch P} (hw : KeepsRanks l.cells) {s : Machine} {x : Emission}
    {m : DistState} {ps : List Outstanding} {v : Option MemCell} (f : Fire l s x m ps v) : Calm s.mem m := by
  cases f with
  | store | update | discardAdd => exact Calm.put hw _ _ _
  | bump => exact bump_calm hw _ _ _
  | _ => exact Calm.refl _

/-- The b1 quiet's actor does not matter for its firing. -/
theorem fire_wait_actor {P : Type} {l : Launch P} {s : Machine} {a a' : Agent} {e : Event} {d : AccessValue}
    (hw : ∃ cn cmp n m, e = .wait cn cmp n m) {mem : DistState} {ps : List Outstanding} {v : Option MemCell}
    (f : Fire l s ⟨a, e, d⟩ mem ps v) : Fire l s ⟨a', e, d⟩ mem ps v := by
  obtain ⟨cn, cmp, n, m, rfl⟩ := hw
  cases f with
  | wait _ _ _ _ _ old read enabled => exact .wait _ _ _ _ _ old read enabled

private theorem fold_upd (w : CellWrites) : ∀ (L : List (Addr × MemCell)) (m₁ m₂ : DistState),
    Upd (· ∈ L.map Prod.fst) m₁ (L.foldl (fun acc (p, v) => w.put acc p v) m₁)
      m₂ (L.foldl (fun acc (p, v) => w.put acc p v) m₂)
  | [], _, _ => Upd.refl
  | (p, v) :: L, m₁, m₂ => by
    simp only [List.foldl_cons]
    exact (Upd.mono (fun y e => by simp [e]) (Upd.put w m₁ m₂ p v)).trans
      (Upd.mono (fun y h => by simp only [List.map_cons, List.mem_cons]; exact Or.inr h) (fold_upd w L _ _))

private theorem fold_calm {w : CellWrites} (hw : KeepsRanks w) : ∀ (L : List (Addr × MemCell)) (m : DistState),
    Calm m (L.foldl (fun acc (p, v) => w.put acc p v) m)
  | [], m => Calm.refl m
  | (p, v) :: L, m => (Calm.put hw m p v).trans (fold_calm hw L _)

/-- **A delivery on two machines.** If the transfer's captured values exist, or both machines
agree on its sources, both deliveries change the same cells to the same values: the
destinations and the completion word. -/
theorem deliver_sim (w : CellWrites) {s₁ s₂ : Machine} (o : Outstanding) (b : Bump) (old : Nat)
    (hsrc : o.values = none → ∀ y ∈ o.transfer.src, s₁.mem.cell y = s₂.mem.cell y) :
    Upd (fun y => y ∈ o.transfer.dst ∨ b.counter = .word y) s₁.mem (deliverMemory w s₁ o b old)
      s₂.mem (deliverMemory w s₂ o b old) := by
  have data : o.values.getD (o.transfer.src.map s₁.mem.cell) = o.values.getD (o.transfer.src.map s₂.mem.cell) := by
    cases hv : o.values with
    | some _ => rfl
    | none => simp only [Option.getD_none]; exact List.map_congr_left (hsrc hv)
  unfold deliverMemory
  simp only [data]
  refine (Upd.mono (fun y h => Or.inl ?_) (fold_upd w _ s₁.mem s₂.mem)).trans
    (Upd.mono (fun y h => Or.inr h) (bump_upd w _ _ b old))
  simp only [List.mem_map] at h
  obtain ⟨⟨p, v⟩, hp, rfl⟩ := h
  exact (List.of_mem_zip hp).1

theorem deliver_calm {w : CellWrites} (hw : KeepsRanks w) (s : Machine) (o : Outstanding) (b : Bump) (old : Nat) :
    Calm s.mem (deliverMemory w s o b old) := by
  unfold deliverMemory
  exact (fold_calm hw _ _).trans (bump_calm hw _ _ _)


/-! ### What the projection's events touch -/

/-- A signal or join word: the only cells the launches' issued events write. -/
def Signal (y : Addr) : Prop := y.region = ⟨"flag"⟩ ∨ y.region = ⟨"t04_host_join"⟩

/-- The input cells of CTA `q`, which only its staging reads: its cumsum words, return offset
and `send` rows. -/
def Input (q : Route 2) (y : Addr) : Prop :=
  y.space = .global q.1.val ∧ (y.region = ⟨"sum"⟩ ∨ y.region = ⟨"recv"⟩ ∨ y.region = ⟨"send"⟩)

/-- The projection at the launch geometry, with the b1 quiet (`wq`) or without it (the
drop-quiet mutation). `projQ Bool.true` is `WholeInit.proj`. -/
abbrev projQ (wq c : Bool) (bank roundCount : Nat) (count : Nat → Nat → Nat) : GridCompleted.Params :=
  { geom c bank roundCount count with withQuiet := wq }

variable {wq c : Bool} {bank roundCount : Nat} {count : Nat → Nat → Nat}

theorem stage_region {q : Route 2} {y : Addr} (h : y ∈ stageCells c bank count q) :
    y.region = ⟨"splits_src"⟩ ∨ y.region = ⟨"src"⟩ := by
  rcases (mem_stageCells h).2 with ⟨_, r, _⟩ | ⟨r, _⟩ <;> simp [r]

theorem signal_not_stage {y : Addr} (hs : Signal y) (q : Route 2) : y ∉ stageCells c bank count q := by
  intro h; rcases stage_region h with r | r <;> rcases hs with s | s <;> rw [r] at s <;> simp at s

theorem signal_not_input {y : Addr} (hs : Signal y) (q : Route 2) : ¬ Input q y := by
  rintro ⟨-, r | r | r⟩ <;> rcases hs with s | s <;> rw [r] at s <;> simp at s

theorem stage_not_input {q q' : Route 2} {y : Addr} (h : y ∈ stageCells c bank count q') : ¬ Input q y := by
  rintro ⟨-, r | r | r⟩ <;> rcases stage_region h with s | s <;> rw [r] at s <;> simp at s

theorem dst_region {q : Route 2} {y : Addr} :
    (y ∈ ((projQ wq c bank roundCount count).dataTx q).dst → y.region = ⟨"dst"⟩) ∧
    (y ∈ ((projQ wq c bank roundCount count).headerTx q).dst → y.region = ⟨"splits_dst"⟩) := by
  constructor <;> intro h <;>
    simp only [GridCompleted.Params.dataTx, GridCompleted.Params.headerTx, Delivered.transfer,
      List.mem_map, List.mem_range] at h <;> obtain ⟨_, _, rfl⟩ := h <;> rfl

theorem dst_not_input {q q' : Route 2} {y : Addr}
    (h : y ∈ ((projQ wq c bank roundCount count).dataTx q').dst ∨ y ∈ ((projQ wq c bank roundCount count).headerTx q').dst) :
    ¬ Input q y := by
  rintro ⟨-, r | r | r⟩ <;> rcases h with h | h <;>
    (first | (have := (dst_region (wq := wq) (c := c) (bank := bank) (roundCount := roundCount) (count := count)).1 h)
           | (have := (dst_region (wq := wq) (c := c) (bank := bank) (roundCount := roundCount) (count := count)).2 h)) <;>
    rw [r] at this <;> simp at this

theorem src_stage {q : Route 2} {y : Addr}
    (h : y ∈ ((projQ wq c bank roundCount count).dataTx q).src ∨
      (c = Bool.false ∧ y ∈ ((projQ wq c bank roundCount count).headerTx q).src)) :
    y ∈ stageCells c bank count q := by
  rw [stageCells_source c bank roundCount count q]
  rcases h with h | ⟨rfl, h⟩
  · exact List.mem_append_right _ h
  · exact List.mem_append_left _ h

theorem owner_of_route {a : Agent} {q : Route 2} (h : GridCompleted.Params.agentRoute 2 a = some q) :
    a = Delivered.owner q := by
  unfold GridCompleted.Params.agentRoute at h
  split at h
  · split at h
    · cases h; rfl
    · cases h
  · cases h

theorem host_of_rank {a : Agent} {d : Fin 2} (h : HostReturnGrid.hostRank 2 a = some d) :
    a = HostReturnGrid.hostActor d := HostReturnGrid.hostActor_of_hostRank h

/-- Which emission of the projection's CTA plan, by its event. -/
private theorem plan_events {a : Agent} {x : Emission}
    (hx : x ∈ HostReturnGrid.plan (projQ wq c bank roundCount count) a) :
    (∃ q, a = Delivered.owner q ∧
      (x = GridCompleted.Params.arrive q ∨ x = GridCompleted.Params.atPhase q 1 ∨
       x = GridCompleted.Params.issue q ((projQ wq c bank roundCount count).dataTx q) ∨
       (c = Bool.false ∧ x = GridCompleted.Params.issue q ((projQ wq c bank roundCount count).headerTx q)) ∨
       x = GridCompleted.Params.fence q ∨ x = (projQ wq c bank roundCount count).quietWait q ∨
       x = GridCompleted.Params.atPhase q 2 ∨ x = (projQ wq c bank roundCount count).notify q ∨
       x = (projQ wq c bank roundCount count).waitFor q ∨ x = HostReturnGrid.ctaExit q)) ∨
    (∃ d : Fin 2, a = HostReturnGrid.hostActor d ∧ x = HostReturnGrid.hostJoin 2 d) := by
  unfold HostReturnGrid.plan at hx
  split at hx
  · next q hr =>
    refine Or.inl ⟨q, owner_of_route hr, ?_⟩
    rcases ctaEmit_cases hx with h | h | h | ⟨hc, h⟩ | h | ⟨-, h⟩ | h | h | h | h <;>
      first | exact Or.inr (Or.inr (Or.inr (Or.inl ⟨hc, h⟩))) | simp only [h, true_or, or_true]
  · split at hx
    · next d hd => exact Or.inr ⟨d, host_of_rank hd, hostEmit_cases hx⟩
    · cases hx

/-- **Cells of the projection's plan.** Every event of the projection's plan writes only
signal and join words. It reads only those, and, for an initiation by CTA `q`, the CTA's own
staged cells. -/
theorem plan_cells {a : Agent} {x : Emission} (hx : x ∈ HostReturnGrid.plan (projQ wq c bank roundCount count) a) :
    (∀ y ∈ writeAddrs x, Signal y) ∧
    (∀ y ∈ fireAddrs x, Signal y ∨
      ∃ q t, a = Delivered.owner q ∧ x.event = .initiate t ∧ y ∈ stageCells c bank count q) := by
  rcases plan_events hx with ⟨q, ha, h⟩ | ⟨d, ha, rfl⟩
  · rcases h with rfl | rfl | rfl | ⟨hc, rfl⟩ | rfl | rfl | rfl | rfl | rfl | rfl <;>
      refine ⟨fun y hy => ?_, fun y hy => ?_⟩ <;>
      simp [writeAddrs, fireAddrs, GridCompleted.Params.arrive, GridCompleted.Params.atPhase,
        GridCompleted.Params.issue, GridCompleted.Params.fence, GridCompleted.Params.quietWait,
        GridCompleted.Params.notify, GridCompleted.Params.waitFor, GridSignals.notify, GridSignals.waitFor,
        HostReturnGrid.ctaExit, HostReturnGrid.joinBookkeeping, CurrentStreamOrder.Bookkeeping.release,
        GridCompleted.Params.phaseOf] at hy <;>
      first
        | (subst hy; first | (left; rfl) | (right; rfl) | (left; left; rfl) | (left; right; rfl))
        | (right; exact ⟨q, _, ha, rfl, src_stage (Or.inl hy)⟩)
        | (right; exact ⟨q, _, ha, rfl, src_stage (Or.inr ⟨hc, hy⟩)⟩)
  · refine ⟨fun y hy => ?_, fun y hy => ?_⟩ <;>
      simp [writeAddrs, fireAddrs, HostReturnGrid.hostJoin, HostReturnGrid.joinBookkeeping,
        CurrentStreamOrder.Bookkeeping.acquire] at hy <;> subst hy
    · right; rfl
    · left; right; rfl

/-- The projection's only initiations are its CTAs' own transfers. -/
theorem plan_initiate {a : Agent} {x : Emission} {t : Transfer}
    (hx : x ∈ HostReturnGrid.plan (projQ wq c bank roundCount count) a) (ht : x.event = .initiate t) :
    ∃ q, a = Delivered.owner q ∧ x.actor = Delivered.owner q ∧
      (t = (projQ wq c bank roundCount count).dataTx q ∨ (c = Bool.false ∧ t = (projQ wq c bank roundCount count).headerTx q)) := by
  rcases plan_events hx with ⟨q, ha, h⟩ | ⟨d, ha, rfl⟩
  · rcases h with rfl | rfl | rfl | ⟨hc, rfl⟩ | rfl | rfl | rfl | rfl | rfl | rfl <;>
      simp [GridCompleted.Params.arrive, GridCompleted.Params.atPhase,
        GridCompleted.Params.issue, GridCompleted.Params.fence, GridCompleted.Params.quietWait,
        GridCompleted.Params.notify, GridCompleted.Params.waitFor, GridSignals.notify, GridSignals.waitFor,
        HostReturnGrid.ctaExit, HostReturnGrid.joinBookkeeping, CurrentStreamOrder.Bookkeeping.release] at ht
    · exact ⟨q, ha, rfl, Or.inl ht.symm⟩
    · exact ⟨q, ha, rfl, Or.inr ⟨hc, ht.symm⟩⟩
  · simp [HostReturnGrid.hostJoin, HostReturnGrid.joinBookkeeping, CurrentStreamOrder.Bookkeeping.acquire] at ht

private theorem tx_facts {q : Route 2} {t : Transfer}
    (ht : t = (projQ wq c bank roundCount count).dataTx q ∨ (c = Bool.false ∧ t = (projQ wq c bank roundCount count).headerTx q)) :
    t.nbi = Bool.true ∧ t.completion = some ⟨.delivered (Delivered.owner q), .add, 1, .shmem .release⟩ := by
  rcases ht with rfl | ⟨-, rfl⟩ <;> exact ⟨rfl, rfl⟩

/-- A memory access of an event other than a completion is one of `fireAddrs`. -/
theorem access_fire {e : Emission} {k : AccessKind} {x : Addr} {m : Mode}
    (h : (k, x, m) ∈ e.event.accesses) (hc : ∀ t, e.event ≠ .complete t) : x ∈ fireAddrs e := by
  unfold fireAddrs
  rcases he : e.event with ⟨kk, p, mm⟩ | mm | b | ⟨cn, cmp, n, mm⟩ | t | t <;> rw [he] at h
  · simp [Event.accesses] at h; simp [h.2.1]
  · simp [Event.accesses] at h
  · simp only [Event.accesses, Bump.accesses] at h; split at h <;> simp_all
  · cases cn <;> simp [Event.accesses] at h ⊢; exact h.2.1
  · simp only [Event.accesses] at h; split at h <;> simp_all
  · exact absurd he (hc t)

/-- The projection's accesses of one occurrence, read off its plan, its host read segments and
its transfers. -/
theorem occ_access {reach : ShmemReach} {w : CellWrites} {init : DistState} {cs : Schedule} {f : Config Nat}
    (run : Run (HostReturnGrid.launch (projQ wq c bank roundCount count) reach w)
      ((HostReturnGrid.launch (projQ wq c bank roundCount count) reach w).initial init) cs f)
    {u : Occurrence} (hu : u ∈ f.history) {x : Addr} {k : AccessKind} {m : Mode} (hacc : u.access x k m) :
    Signal x ∨ (∃ d : Fin 2, x ∈ HostReturnGrid.hostReadSet (projQ wq c bank roundCount count) d) ∨
    (∃ q, x ∈ ((projQ wq c bank roundCount count).dataTx q).dst ∨ x ∈ ((projQ wq c bank roundCount count).headerTx q).dst) ∨
    (k = .load ∧ ∃ q t st, u = .delivered (Delivered.owner q) t st ∧
      (t = (projQ wq c bank roundCount count).dataTx q ∨ (c = Bool.false ∧ t = (projQ wq c bank roundCount count).headerTx q)) ∧
      x ∈ t.src) := by
  cases u with
  | segment a rs ws =>
    rcases (segment_classified run).1 a rs ws hu with ⟨rfl, rfl⟩ | ⟨d, rfl, rfl, rfl⟩
    · cases k <;> cases m <;> simp [Occurrence.access] at hacc
    · cases k <;> cases m <;> simp [Occurrence.access] at hacc
      all_goals exact Or.inr (Or.inl ⟨d, hacc⟩)
  | issued a e =>
    have hin := issued_mem_plan run hu
    simp only [Occurrence.access] at hacc
    left
    by_cases hi : ∃ t, e.event = .initiate t
    · obtain ⟨t, ht⟩ := hi
      obtain ⟨q, -, -, htx⟩ := plan_initiate hin ht
      rw [ht] at hacc
      simp [Event.accesses, (tx_facts htx).1] at hacc
    · have hc : ∀ t, e.event ≠ .complete t := by
        rcases plan_events hin with ⟨q, -, h⟩ | ⟨d, -, rfl⟩
        · intro t
          rcases h with rfl | rfl | rfl | ⟨-, rfl⟩ | rfl | rfl | rfl | rfl | rfl | rfl <;>
            simp [GridCompleted.Params.arrive, GridCompleted.Params.atPhase,
              GridCompleted.Params.issue, GridCompleted.Params.fence, GridCompleted.Params.quietWait,
              GridCompleted.Params.notify, GridCompleted.Params.waitFor, GridSignals.notify, GridSignals.waitFor,
              HostReturnGrid.ctaExit, HostReturnGrid.joinBookkeeping, CurrentStreamOrder.Bookkeeping.release]
        · intro t; simp [HostReturnGrid.hostJoin, HostReturnGrid.joinBookkeeping, CurrentStreamOrder.Bookkeeping.acquire]
      rcases (plan_cells hin).2 x (access_fire hacc hc) with h | ⟨q, t, -, ht, -⟩
      · exact h
      · exact absurd ⟨t, ht⟩ hi
  | delivered a t st =>
    obtain ⟨q, rfl, ht⟩ := (runTicketsAndDelivered run).2 a t st hu
    obtain ⟨hnbi, hcomp⟩ := tx_facts ht
    simp only [Occurrence.access, Event.accesses, hnbi, ite_true, hcomp, Option.map_some, Option.getD_some,
      Bump.accesses, List.append_nil, List.mem_append, List.mem_map, Prod.mk.injEq] at hacc
    rcases hacc with ⟨y, hy, rfl, rfl, rfl⟩ | ⟨y, hy, rfl, rfl, rfl⟩
    · right; right; left
      exact ⟨q, by rcases ht with rfl | ⟨-, rfl⟩; exacts [Or.inl hy, Or.inr hy]⟩
    · right; right; right; exact ⟨rfl, q, t, st, rfl, ht, hy⟩

/-- **The staged cells in the projection's runs (formal classification).** In every run of
the projection, the only accesses to a cell CTA `q` stages are loads by the deliveries of
`q`'s own transfers. Together with `stageCells_apart`, this discharges the access list the
staged state was built against: no signal or join word, host read, transfer destination or
other CTA's source is a staged cell. -/
theorem proj_stage_access (fits : (geom c bank roundCount count).FitsCapacity)
    {reach : ShmemReach} {w : CellWrites} {init : DistState} {cs : Schedule} {f : Config Nat}
    (run : Run (HostReturnGrid.launch (projQ wq c bank roundCount count) reach w)
      ((HostReturnGrid.launch (projQ wq c bank roundCount count) reach w).initial init) cs f)
    {u : Occurrence} (hu : u ∈ f.history) {x : Addr} {k : AccessKind} {m : Mode} (hacc : u.access x k m)
    {q : Route 2} (hx : x ∈ stageCells c bank count q) :
    k = .load ∧ ∃ t st, u = .delivered (Delivered.owner q) t st ∧
      (t = (projQ wq c bank roundCount count).dataTx q ∨ (c = Bool.false ∧ t = (projQ wq c bank roundCount count).headerTx q)) := by
  have apart := stageCells_apart c bank roundCount count fits hx
  rcases occ_access run hu hacc with hs | ⟨d, hd⟩ | ⟨q', hd | hd⟩ | ⟨hk, q', t, st, rfl, ht, hsrc⟩
  · exact absurd hx (signal_not_stage hs q)
  · exact absurd hd ((apart q).2.2.2.2.1 d)
  · exact absurd hd ((apart q').1)
  · exact absurd hd ((apart q').2.1)
  · by_cases e : q' = q
    · subst e; exact ⟨hk, t, st, rfl, ht⟩
    · rcases ht with rfl | ⟨-, rfl⟩
      · exact absurd hsrc ((apart q').2.2.2.2.2 e).1
      · exact absurd hsrc ((apart q').2.2.2.2.2 e).2


/-! ### The whole launch's CTA program on the distributed state -/

theorem cta_of (q : Route 2) : (agentOf q).cta? = some ⟨q.1.val, [q.2.val]⟩ := rfl

/-- The view memory of CTA `q` is the distributed state's cells. -/
theorem view_mem (τ : DistState) (q : Route 2) (r : RegionName) (o : Nat) :
    (τ.view (agentOf q)).mem r o = τ.cell (ViewName.address (agentOf q) r o) := by
  have h := DistState.subView_mem_visible τ (cta_of q) (ViewName.address (agentOf q) r o)
    (ViewName.visible_address _ r o)
  simpa only [DistState.view_eq_subView, ViewName.name_address] using h

/-- CTA `q` addresses its untagged regions on its own rank. -/
theorem address_plain (q : Route 2) (o : Nat) {r : RegionName}
    (h : r = ⟨"src"⟩ ∨ r = ⟨"splits_src"⟩ ∨ r = ⟨"sum"⟩ ∨ r = ⟨"recv"⟩ ∨ r = ⟨"send"⟩) :
    ViewName.address (agentOf q) r o = ⟨.global q.1.val, r, o⟩ := by
  rcases h with rfl | rfl | rfl | rfl | rfl <;> rfl

private theorem rowCells_fst {r : String} {b n : Nat} {z : BlockCell} (h : z ∈ rowCells r b n) :
    z.1 = ⟨r⟩ := by
  simp only [rowCells, List.mem_map] at h
  obtain ⟨_, _, rfl⟩ := h; rfl

private theorem mem_stageWrites {q : Route 2} {mst rows : Nat} {z : BlockCell}
    (h : z ∈ stageWrites c q bank mst rows) : z.1 = ⟨"src"⟩ ∨ z.1 = ⟨"splits_src"⟩ := by
  unfold stageWrites at h
  rcases List.mem_append.mp h with h | h
  · split at h
    · simp at h
    · simp only [List.mem_cons, List.mem_nil_iff, or_false] at h
      rcases h with rfl | rfl <;> simp
  · exact Or.inl (rowCells_fst h)

private theorem mem_stageReads {q : Route 2} {mst rows : Nat} {z : BlockCell}
    (h : z ∈ stageReads c q mst rows) : z.1 = ⟨"sum"⟩ ∨ z.1 = ⟨"recv"⟩ ∨ z.1 = ⟨"send"⟩ := by
  unfold stageReads at h
  rcases List.mem_append.mp h with h | h
  · rcases List.mem_append.mp h with h | h
    · simp only [List.mem_cons, List.mem_nil_iff, or_false] at h
      rcases h with rfl | rfl <;> simp
    · split at h <;> simp only [List.mem_cons, List.mem_nil_iff, or_false] at h <;>
        rcases h with rfl | rfl <;> simp
  · exact Or.inr (Or.inr (rowCells_fst h))

private theorem tailCut_eval (c : Bool) (q : Route 2) (s : BlockState) :
    (tailCut c q s).map (fun r => r.evaluated) = some ⟨s, code c⟩ := by
  obtain ⟨⟨a, ha⟩, ⟨b, hb⟩⟩ := q
  cases c <;> interval_cases a <;> interval_cases b <;> kernel_rfl

/-- **A register-only cut on the distributed state, with its write-back.** As `free_step`;
in addition the new view of the CTA is the cut's block state, no cell changes, and every
other agent's local part is kept. -/
theorem free_run {q : Route 2} {m : Nat} {k k'' : Cursor} {s s'' : BlockState} {e : SiteEvent}
    {es : List SiteEvent} {τ : DistState} (ret : k.returned = none) (ranks : τ.numRanks = 2)
    (walk : walkTo (WholeLaunch.args q) Bool.true (m + 1) k s = some (e :: es, k'', s''))
    (agree : BlockAgree ∅ s (τ.view (agentOf q))) :
    ∃ k' τ' s', ((agentProgram (WholeLaunch.args q)).segment k).run τ = some τ' ∧
      ((agentProgram (WholeLaunch.args q)).segment k).reads τ = ∅ ∧
      ((agentProgram (WholeLaunch.args q)).segment k).writes τ = ∅ ∧
      (agentProgram (WholeLaunch.args q)).next k τ = .emitGroup (e.emission (agentOf q)) [] (fun _ => k') ∧
      k'.returned = none ∧ walkTo (WholeLaunch.args q) Bool.true m k' s' = some (es, k'', s'') ∧
      BlockAgree ∅ s' (τ'.view (agentOf q)) ∧ τ'.cell = τ.cell ∧ τ'.numRanks = τ.numRanks ∧
      ∀ b, b ≠ agentOf q → DistState.SameLocal b τ τ' := by
  rw [Nat.add_comm, walkTo_add] at walk
  obtain ⟨⟨es1, k1, s1⟩, first, rest⟩ := Option.bind_eq_some_iff.mp walk
  obtain ⟨⟨es2, k2, s2⟩, more, out⟩ := Option.map_eq_some_iff.mp rest
  obtain ⟨-, g, -, -, -, -, -, -, single, -, -⟩ := walk_one first
  subst single
  simp only [Prod.mk.injEq] at out
  obtain ⟨hes, rfl, rfl⟩ := out
  simp only [List.singleton_append, List.cons.injEq] at hes
  obtain ⟨rfl, rfl⟩ := hes
  obtain ⟨t', moved, agree'⟩ := free_frame q 1 ret first agree
  obtain ⟨run, next, ret'⟩ := cut_lift ranks ret moved
  obtain ⟨reads, writes⟩ := cut_foot ranks ret moved
  obtain ⟨cut, -, -, hp, -, -, -, free, -, -, hs⟩ := walk_one moved
  have hrun := Cursor.prepare_code_runs hp (prepare_enter ret hp)
  rw [← hs] at hrun
  have view := DistState.view_setView_after_stepStmts (cta_of q) τ _ hrun
  have frame : (τ.setView (agentOf q) t').cell = τ.cell := by
    funext y
    have fs := Segment.ofStmts_footprintSound_of_cta (cta_of q) cut.evaluated.code
    refine fs.frame τ _ (by show (stepStmts _ _).map _ = _; rw [hrun]; rfl) y ?_
    simp only [Segment.ofStmts, register_foot _ (free rfl)]
    rintro ⟨_, h, _⟩; exact h
  exact ⟨k1, _, s1, run, reads, writes, next, ret', more, by rw [view]; exact agree', frame, rfl,
    fun b hb => DistState.sameLocal_setView_ne τ hb t'⟩

/-- **The staging segment on the distributed state.** From a two-rank state whose view of
CTA `q` is an entry state with the tier-A inputs, the staging segment runs, reads only the
CTA's input cells, writes only its staged cells, and leaves every other cell; each staged
cell then holds `stageValue` of that state. The first event issues, and a register-only walk
from the new view emits the rest of the projection's CTA plan (without the quiet). -/
theorem stage_run (fits : (geom c bank roundCount count).FitsCapacity) (bound : roundCount < 2^64)
    {q : Route 2} {τ : DistState} (ranks : τ.numRanks = 2) {b : BlockState}
    (view : τ.view (agentOf q) =
      entry c q bank roundCount (mstOf c count q) (rowsOf c count q) (recvOf count q) b) :
    ∃ e k1 evs S τ',
      ((agentProgram (WholeLaunch.args q)).segment (WholeLaunch.body c 2).start).run τ = some τ' ∧
      (agentProgram (WholeLaunch.args q)).next (WholeLaunch.body c 2).start τ =
        .emitGroup (e.emission (agentOf q)) [] (fun _ => k1) ∧
      k1.returned = none ∧
      walkTo (WholeLaunch.args q) Bool.true ((if c then 5 else 6) + 2) k1 (τ'.view (agentOf q)) =
        some (evs, finished c, S) ∧
      (e :: evs).map (·.emission (Delivered.owner q)) = (geom c bank roundCount count).ctaCode q ∧
      (∀ y ∈ ((agentProgram (WholeLaunch.args q)).segment (WholeLaunch.body c 2).start).reads τ, Input q y) ∧
      (∀ y ∈ ((agentProgram (WholeLaunch.args q)).segment (WholeLaunch.body c 2).start).writes τ,
        y ∈ stageCells c bank count q) ∧
      (∀ y, y ∉ stageCells c bank count q → τ'.cell y = τ.cell y) ∧
      (∀ y ∈ stageCells c bank count q, τ'.cell y = stageValue c bank count τ q y) ∧
      τ'.numRanks = τ.numRanks ∧ (∀ a, a ≠ agentOf q → DistState.SameLocal a τ τ') := by
  obtain ⟨hm, hr⟩ := inputs_fit c bank roundCount count fits q
  obtain ⟨evs, S, run, plan, -⟩ := source_plan c q bank roundCount count fits bound b
  rw [← view] at run
  unfold walkSrc at run
  obtain ⟨⟨es1, k1, S1⟩, first, rest⟩ := Option.bind_eq_some_iff.mp run
  obtain ⟨⟨es2, k2, s2⟩, more, out⟩ := Option.map_eq_some_iff.mp rest
  obtain ⟨cut, g, -, hp, -, -, -, -, single, -, hs⟩ := walk_one first
  subst single
  simp only [Prod.mk.injEq] at out
  obtain ⟨hes, rfl, rfl⟩ := out
  obtain ⟨runs, next, ret⟩ := cut_lift ranks rfl first
  -- the first cut evaluates exactly the staging code
  have ok := stage_exists c q bank roundCount (mstOf c count q) (rowsOf c count q) (recvOf count q) b hm hr
  obtain ⟨s0, hs0⟩ := Option.isSome_iff_exists.mp ok
  have hprep := first_cut c q _ _ hs0
  rw [← view, hp] at hprep
  have hev : cut.evaluated = ⟨s0, code c⟩ := by
    have := tailCut_eval c q s0
    rw [← hprep] at this
    simpa using this
  have hrun := Cursor.prepare_code_runs hp (prepare_enter rfl hp)
  rw [← hs, hev] at hrun
  rw [hev] at hs
  change stepStmts (stageCode c) _ = some S1 at hrun
  have ok' := hrun
  rw [view] at ok'
  have view' := DistState.view_setView_after_stepStmts (cta_of q) τ _ hrun
  -- footprints
  have pin : prepareIn (WholeLaunch.args q) (WholeLaunch.body c 2).start τ = some cut := by
    simp [prepareIn, cta_of, ranks, hp, guard]; rfl
  have hret : (WholeLaunch.body c 2).start.returned = none := by cases c <;> kernel_rfl
  have ent : enterDist (WholeLaunch.args q) (WholeLaunch.body c 2).start τ = some τ := by
    simp [enterDist, hret]
  have code_eq : cut.evaluated.code = stageCode c := by rw [hev]; rfl
  have foot := stage_foot c q bank roundCount (mstOf c count q) (rowsOf c count q) (recvOf count q) b hm hr
  rw [← view] at foot
  have hwrites : ((agentProgram (WholeLaunch.args q)).segment (WholeLaunch.body c 2).start).writes τ =
      (Segment.ofStmts (agentOf q) (stageCode c)).writes τ := by
    simp only [agentProgram, pin, ent, code_eq]
  have hreads : ((agentProgram (WholeLaunch.args q)).segment (WholeLaunch.body c 2).start).reads τ =
      (Segment.ofStmts (agentOf q) (stageCode c)).reads τ := by
    simp only [agentProgram, pin, ent, code_eq]
  have wr : ∀ y ∈ (Segment.ofStmts (agentOf q) (stageCode c)).writes τ, y ∈ stageCells c bank count q := by
    rintro y ⟨z, hz, rfl⟩
    have hz' := foot.2 hz
    rw [address_plain q z.2 (by rcases mem_stageWrites hz' with h | h <;> simp [h])]
    exact List.mem_map.mpr ⟨z, hz', rfl⟩
  have frame : ∀ y, y ∉ stageCells c bank count q → (τ.setView (agentOf q) S1).cell y = τ.cell y := by
    intro y hy
    exact (Segment.ofStmts_footprintSound_of_cta (cta_of q) (stageCode c)).frame τ _
      (by show (stepStmts _ _).map _ = _; rw [hrun]; rfl) y (fun h => hy (wr y h))
  have values : ∀ y ∈ stageCells c bank count q, (τ.setView (agentOf q) S1).cell y = stageValue c bank count τ q y := by
    intro y hy
    obtain ⟨z, hz, rfl⟩ := List.mem_map.mp hy
    have addr := address_plain q z.2 (r := z.1) (by rcases mem_stageWrites hz with h | h <;> simp [h])
    have view₀ : τ.view (Delivered.owner q) =
        entry c q bank roundCount (mstOf c count q) (rowsOf c count q) (recvOf count q) b := view
    conv_lhs => rw [← addr, ← view_mem, view']
    unfold stageValue
    cases c
    · simp only [stageWrites, rowCells, Bool.false_eq_true, ite_false, List.cons_append, List.nil_append,
        List.mem_cons, List.mem_map, List.mem_range] at hz
      have hh := stage_header hm hr ok'
      rcases hz with rfl | rfl | ⟨k, hk, rfl⟩
      · simp [hh.1]
      · simp [hh.2]
      · have hrow := stage_rows hm hr ok' k hk
        simp only [srcBase, Bool.false_eq_true, ite_false] at hrow ⊢
        simp [hrow, view₀]
    · simp only [stageWrites, rowCells, ite_true, List.nil_append, List.mem_map, List.mem_range] at hz
      obtain ⟨k, hk, rfl⟩ := hz
      have hrow := stage_rows_combine hm hr ok' k hk
      simp [hrow, view₀]
  refine ⟨g.head, k1, es2, s2, _, runs, next, ret, by rw [view']; exact more, by rw [← plan, ← hes]; rfl,
    ?_, ?_, frame, values, rfl, fun a ha => DistState.sameLocal_setView_ne τ ha S1⟩
  · rw [hreads]
    rintro y ⟨z, hz, rfl⟩
    have hz' := foot.1 hz
    have hreg := mem_stageReads hz'
    rw [address_plain q z.2 (by rcases hreg with h | h | h <;> simp [h])]
    exact ⟨rfl, hreg⟩
  · rw [hwrites]; exact wr


/-! ### The simulation relation -/

variable (wq c bank roundCount count) in
/-- The projection's CTA plan of `q`, with the quiet. -/
abbrev projCode (q : Route 2) : List Emission := HostReturnGrid.ctaCode (projQ wq c bank roundCount count) q

variable (wq c bank roundCount count) in
/-- The whole launch's event against the projection's at the same position: the same, or the
two b1 quiets. -/
def EmMatch (q : Route 2) (x y : Emission) : Prop :=
  x = y ∨ (x = WholeLaunch.quietWait c q ∧ y = (projQ wq c bank roundCount count).quietWait q)

theorem quiet_event (q : Route 2) :
    (WholeLaunch.quietWait c q).event = ((projQ wq c bank roundCount count).quietWait q).event := by
  simp [WholeLaunch.quietWait, GridCompleted.Params.quietWait, WholeLaunch.quietTarget_eq,
    GridCompleted.Params.putsThreshold, geom]

theorem EmMatch.events {q : Route 2} {x y : Emission} (h : EmMatch wq c bank roundCount count q x y) :
    x = y ∨ (x.event = y.event ∧ x.data = y.data ∧ x.event.accesses = [] ∧
      ∃ cn cmp n m, x.event = .wait cn cmp n m) := by
  rcases h with h | ⟨rfl, rfl⟩
  · exact Or.inl h
  · exact Or.inr ⟨quiet_event q, rfl, rfl, _, _, _, _, rfl⟩

theorem EmMatch.strong {q : Route 2} {x y : Emission} (h : EmMatch wq c bank roundCount count q x y) :
    x = y ∨ (x.actor.rankOf = y.actor.rankOf ∧ ∃ d cmp n o, x.event = .wait (.delivered d) cmp n (.shmem o)) := by
  rcases h with h | ⟨rfl, rfl⟩
  · exact Or.inl h
  · exact Or.inr ⟨by simp [WholeLaunch.quietWait, GridCompleted.Params.quietWait, GridSignals.elected,
      Delivered.owner, Agent.rankOf], _, _, _, _, rfl⟩

theorem issue_match (q : Route 2) :
    List.Forall₂ (EmMatch wq c bank roundCount count q)
      (wholeIssue wq c q ((geom c bank roundCount count).ctaCode q)) (projCode wq c bank roundCount count q) := by
  obtain ⟨h1, h2, -⟩ := whole_issue wq c q bank roundCount count
  rw [h1]
  show List.Forall₂ (EmMatch wq c bank roundCount count q) _ (HostReturnGrid.ctaCode (projQ wq c bank roundCount count) q)
  erw [h2]
  cases c <;> cases wq <;> simp only [Bool.false_eq_true, ite_true, ite_false, List.cons_append, List.nil_append,
    List.append_nil] <;>
    repeat' (first
      | exact List.Forall₂.nil
      | refine List.Forall₂.cons (Or.inr ⟨rfl, rfl⟩) ?_
      | refine List.Forall₂.cons (Or.inl rfl) ?_)

theorem wholeIssue_cons (q : Route 2) (x : Emission) (R : List Emission) :
    wholeIssue wq c q (x :: R) =
      x :: ((if wq && fenceRelease x then [WholeLaunch.quietWait c q] else []) ++ wholeIssue wq c q R) := by
  unfold wholeIssue
  cases wq <;> by_cases h : fenceRelease x <;> simp [h, List.flatMap_cons]

theorem wholeIssue_nil (q : Route 2) : wholeIssue wq c q [] = [HostReturnGrid.ctaExit q] := by
  simp [wholeIssue]

theorem head_match {q : Route 2} {x : Emission} {R L : List Emission}
    (h : List.Forall₂ (EmMatch wq c bank roundCount count q) (x :: R) L) :
    ∃ y tl, L = y :: tl ∧ EmMatch wq c bank roundCount count q x y ∧
      List.Forall₂ (EmMatch wq c bank roundCount count q) R tl := by
  obtain ⟨y, tl, hm, ht, rfl⟩ := List.forall₂_cons_left_iff.mp h
  exact ⟨y, tl, rfl, hm, ht⟩

theorem forall₂_snoc {α β : Type} {R : α → β → Prop} {l₁ : List α} {l₂ : List β} {a : α} {b : β}
    (h : List.Forall₂ R l₁ l₂) (r : R a b) : List.Forall₂ R (l₁ ++ [a]) (l₂ ++ [b]) := by
  induction h with
  | nil => exact List.Forall₂.cons r List.Forall₂.nil
  | cons h _ ih => exact List.Forall₂.cons h ih

theorem drop_head {L : List Emission} {i : Nat} {y : Emission} {tl : List Emission} (h : L.drop i = y :: tl) :
    L[i]? = some y ∧ L.drop (i + 1) = tl := by
  constructor
  · rw [← List.head?_drop, h]; rfl
  · have := congrArg (List.drop 1) h
    simpa [List.drop_drop, Nat.add_comm] using this

/-- The rest of CTA `q`'s source path from cursor `k`: a register-only walk, from a block
state that agrees with the CTA's current view outside memory, emits `R` and finishes. -/
def Rest (q : Route 2) (τ : DistState) (k : Cursor) (R : List Emission) : Prop :=
  k.returned = none ∧ ∃ c' n S Rs S', walkTo (WholeLaunch.args q) Bool.true n k S = some (Rs, finished c', S') ∧
    Rs.map (·.emission (Delivered.owner q)) = R ∧ BlockAgree ∅ S (τ.view (agentOf q))

theorem Rest.move {q : Route 2} {τ τ' : DistState} {k : Cursor} {R : List Emission}
    (h : Rest q τ k R) (hl : DistState.SameLocal (agentOf q) τ τ') : Rest q τ' k R := by
  obtain ⟨ret, c', n, S, Rs, S', walk, hR, ag⟩ := h
  refine ⟨ret, c', n, S, Rs, S', walk, hR, ?_⟩
  rw [← hl]
  exact ⟨fun _ _ h => absurd h (Set.notMem_empty _), ag.regs, ag.pids, ag.undef, ag.numPids⟩

/-- CTA `q` has not staged yet: its local part and input cells are those of `σ`. -/
def Fresh (σ : DistState) (q : Route 2) (τ : DistState) : Prop :=
  DistState.SameLocal (agentOf q) σ τ ∧ ∀ y, Input q y → τ.cell y = σ.cell y

variable (wq c bank roundCount count) in
/-- The two programs of CTA `q`, position by position. -/
inductive CtaRel (σ : DistState) (q : Route 2) (τ : DistState) :
    Option (Cursor WholeLaunch.PC) → Option (Cursor Nat) → Prop
  | pre (fresh : Fresh σ q τ) :
      CtaRel σ q τ (some (.ready (.src (WholeLaunch.body c 2).start))) (some (.ready 0))
  | src {i : Nat} {k : Cursor} {R : List Emission} (pos : 0 < i) (rest : Rest q τ k R)
      (plan : List.Forall₂ (EmMatch wq c bank roundCount count q) (wholeIssue wq c q R)
        ((projCode wq c bank roundCount count q).drop i)) :
      CtaRel σ q τ (some (.ready (.src k))) (some (.ready i))
  | fire {i : Nat} {k : Cursor} {x y : Emission} {R : List Emission} (rest : Rest q τ k R)
      (plan : List.Forall₂ (EmMatch wq c bank roundCount count q) (wholeIssue wq c q (x :: R))
        ((projCode wq c bank roundCount count q).drop i))
      (hy : (projCode wq c bank roundCount count q)[i]? = some y) (hm : EmMatch wq c bank roundCount count q x y) :
      CtaRel σ q τ (some (.waiting x [] (if wq && fenceRelease x then fun _ => .quiet k else fun _ => .src k)))
        (some (.waiting y [] (fun _ => i + 1)))
  | quiet {i : Nat} {k : Cursor} {R : List Emission} (pos : 0 < i) (rest : Rest q τ k R)
      (plan : List.Forall₂ (EmMatch wq c bank roundCount count q) (WholeLaunch.quietWait c q :: wholeIssue wq c q R)
        ((projCode wq c bank roundCount count q).drop i)) :
      CtaRel σ q τ (some (.ready (.quiet k))) (some (.ready i))
  | quietFire {i : Nat} {k : Cursor} {y : Emission} {R : List Emission} (rest : Rest q τ k R)
      (plan : List.Forall₂ (EmMatch wq c bank roundCount count q) (WholeLaunch.quietWait c q :: wholeIssue wq c q R)
        ((projCode wq c bank roundCount count q).drop i))
      (hy : (projCode wq c bank roundCount count q)[i]? = some y)
      (hm : EmMatch wq c bank roundCount count q (WholeLaunch.quietWait c q) y) :
      CtaRel σ q τ (some (.waiting (WholeLaunch.quietWait c q) [] (fun _ => .src k)))
        (some (.waiting y [] (fun _ => i + 1)))
  | exitFire {i : Nat} (plan : (projCode wq c bank roundCount count q).drop i = [HostReturnGrid.ctaExit q]) :
      CtaRel σ q τ (some (.waiting (HostReturnGrid.ctaExit q) [] (fun _ => .done)))
        (some (.waiting (HostReturnGrid.ctaExit q) [] (fun _ => i + 1)))
  | done {i : Nat} (pos : 0 < i) (plan : (projCode wq c bank roundCount count q).drop i = []) :
      CtaRel σ q τ (some (.ready .done)) (some (.ready i))
  | fin : CtaRel σ q τ none none

theorem CtaRel.move {σ : DistState} {q : Route 2} {τ τ' : DistState} {cw : Option (Cursor WholeLaunch.PC)}
    {cp : Option (Cursor Nat)} (h : CtaRel wq c bank roundCount count σ q τ cw cp)
    (hl : DistState.SameLocal (agentOf q) τ τ') (hi : ∀ y, Input q y → τ'.cell y = τ.cell y) :
    CtaRel wq c bank roundCount count σ q τ' cw cp := by
  cases h with
  | pre fresh => exact .pre ⟨sameLocal_trans fresh.1 hl, fun y hy => (hi y hy).trans (fresh.2 y hy)⟩
  | src pos rest plan => exact .src pos (rest.move hl) plan
  | fire rest plan hy hm => exact .fire (rest.move hl) plan hy hm
  | quiet pos rest plan => exact .quiet pos (rest.move hl) plan
  | quietFire rest plan hy hm => exact .quietFire (rest.move hl) plan hy hm
  | exitFire plan => exact .exitFire plan
  | done pos plan => exact .done pos plan
  | fin => exact .fin

/-- The two programs of the host-return actor on rank `d`, position by position. -/
inductive HostRel (d : Fin 2) : Option (Cursor WholeLaunch.PC) → Option (Cursor Nat) → Prop
  | ready (n : Nat) : HostRel d (some (.ready (.host n))) (some (.ready n))
  | waiting (n : Nat) (e : Emission) (he : (HostReturnGrid.hostCode 2 d)[n]? = some e) :
      HostRel d (some (.waiting e [] (fun _ => .host (n + 1)))) (some (.waiting e [] (fun _ => n + 1)))
  | fin : HostRel d none none

variable (c bank count) in
/-- Occurrences at the same position of a whole and a projection history: `OccMatch` with the
segment footprints and the quiet's actor made precise. A whole segment has the projection's
footprint, or it is a CTA's staging: it reads the CTA's inputs and writes its staged cells,
against the projection's empty segment. The b1 quiet differs from the projection's quiet only
in its actor, on the same rank; it waits on a delivered count in shmem mode. -/
def HistMatch : Occurrence → Occurrence → Prop
  | .segment a r w, .segment b r' w' => a = b ∧ ((r = r' ∧ w = w') ∨
      ∃ q, a = Delivered.owner q ∧ r' = ∅ ∧ w' = ∅ ∧ (∀ y ∈ r, Input q y) ∧ ∀ y ∈ w, y ∈ stageCells c bank count q)
  | .issued a x, .issued b y => a = b ∧ (x = y ∨ (x.event = y.event ∧ x.data = y.data ∧
      x.actor.rankOf = y.actor.rankOf ∧ ∃ d cmp n o, x.event = .wait (.delivered d) cmp n (.shmem o)))
  | .delivered a t s, .delivered b u r => a = b ∧ t = u ∧ s = r
  | _, _ => False

/-- A CTA segment with a footprint comes before every other occurrence of its program. -/
def StagedFirst (h : List Occurrence) : Prop :=
  ∀ (q : Route 2) (i : Nat) (r w : Set Addr), h[i]? = some (Occurrence.segment (Delivered.owner q) r w) →
    (r.Nonempty ∨ w.Nonempty) → ∀ k < i, ∀ o : Occurrence, h[k]? = some o → o.program? ≠ some (Delivered.owner q)

/-- `o`, if it is a CTA segment with a footprint, is the first occurrence of its program after `h`. -/
def FirstOf (h : List Occurrence) (o : Occurrence) : Prop :=
  ∀ (q : Route 2) (r w : Set Addr), o = .segment (Delivered.owner q) r w → (r.Nonempty ∨ w.Nonempty) →
    ∀ o' ∈ h, o'.program? ≠ some (Delivered.owner q)

theorem stagedFirst_snoc {h : List Occurrence} {o : Occurrence} (hh : StagedFirst h) (ho : FirstOf h o) :
    StagedFirst (h ++ [o]) := by
  intro q i r w hi hne k hk o' hk'
  rcases Nat.lt_or_ge i h.length with hi' | hi'
  · rw [List.getElem?_append_left hi'] at hi
    rw [List.getElem?_append_left (by omega)] at hk'
    exact hh q i r w hi hne k hk o' hk'
  · have hlen : i < h.length + 1 := by
      have := (List.getElem?_eq_some_iff.mp hi).1; simpa using this
    obtain rfl : i = h.length := by omega
    rw [List.getElem?_concat_length] at hi
    rw [List.getElem?_append_left hk] at hk'
    exact ho q r w (Option.some.inj hi) hne o' (List.mem_of_getElem? hk')

theorem firstOf_empty {h : List Occurrence} {a : Agent} {r w : Set Addr} (hr : r = ∅) (hw : w = ∅) :
    FirstOf h (.segment a r w) := by
  intro q r' w' e hne
  simp only [Occurrence.segment.injEq] at e
  obtain ⟨-, rfl, rfl⟩ := e
  simp [hr, hw] at hne

variable (wq c bank roundCount count) in
/-- **The simulation relation** between a configuration of the whole launch from `σ` and one
of the projection from `stage σ`. The histories agree position by position up to segment
footprints and the quiet's actor, and the pending transfers are the same. Memory is equal
outside the cells of CTAs that have not staged yet (projection position 0); the projection
holds the staged values on all staged cells. Each CTA and host actor is at the same position
of its two programs. Every pending transfer's CTA has staged. For step 5, the histories also
agree under `HistMatch` (footprints made precise), a CTA's staging comes first in its program
(`StagedFirst`), and a CTA that has not staged has no occurrence yet. -/
structure Sim (σ : DistState) (sw : Config WholeLaunch.PC) (sp : Config Nat) : Prop where
  mach : MachMatch sw.toMachine sp.toMachine
  ranks : sw.mem.numRanks = 2
  same : ∀ y, (∀ q, sp.pc (Delivered.owner q) = some (.ready 0) → y ∉ stageCells c bank count q) →
    sw.mem.cell y = sp.mem.cell y
  staged : ∀ q, ∀ y ∈ stageCells c bank count q, sp.mem.cell y = stageValue c bank count σ q y
  cta : ∀ q : Route 2, CtaRel wq c bank roundCount count σ q sw.mem (sw.pc (Delivered.owner q)) (sp.pc (Delivered.owner q))
  host : ∀ d : Fin 2, HostRel d (sw.pc (HostReturnGrid.hostActor d)) (sp.pc (HostReturnGrid.hostActor d))
  other : ∀ a, GridCompleted.Params.agentRoute 2 a = none → HostReturnGrid.hostRank 2 a = none →
    sw.pc a = none ∧ sp.pc a = none
  started : ∀ o ∈ sp.pending, ∀ q : Route 2, o.owner = Delivered.owner q →
    sp.pc (Delivered.owner q) ≠ some (.ready 0)
  hist : List.Forall₂ (HistMatch c bank count) sw.history sp.history
  order : StagedFirst sw.history
  pre0 : ∀ q : Route 2, sp.pc (Delivered.owner q) = some (.ready 0) →
    ∀ o ∈ sw.history, o.program? ≠ some (Delivered.owner q)

variable (c bank roundCount count) in
/-- **Admissible inputs.** The tier-A inputs fit the capacity, the round count fits the
signal operand, the state has two ranks, every CTA's view is an entry state with its
inputs, and the writer keeps the rank count. -/
structure Admissible (σ : DistState) (w : CellWrites) : Prop where
  fits : (geom c bank roundCount count).FitsCapacity
  bound : roundCount < 2^64
  ranks : σ.numRanks = 2
  entry : ∀ q : Route 2, ∃ b, σ.view (agentOf q) =
    entry c q bank roundCount (mstOf c count q) (rowsOf c count q) (recvOf count q) b
  keeps : KeepsRanks w

variable (wq c bank roundCount count) in
/-- The whole launch. -/
abbrev wholeL (reach : ShmemReach) (w : CellWrites) : Launch WholeLaunch.PC :=
  WholeLaunch.launch (projQ wq c bank roundCount count) reach w

variable (wq c bank roundCount count) in
/-- The projection. -/
abbrev projL (reach : ShmemReach) (w : CellWrites) : Launch Nat :=
  HostReturnGrid.launch (projQ wq c bank roundCount count) reach w


/-! ### The two programs, agent by agent -/

section programs
variable {reach : ShmemReach} {w : CellWrites}

theorem owner_inj {q q' : Route 2} (h : Delivered.owner q = Delivered.owner q') : q = q' := by
  have := GridCompleted.Params.agentRoute_owner q
  rw [h, GridCompleted.Params.agentRoute_owner] at this
  exact (Option.some.inj this).symm

theorem w_owner (q : Route 2) :
    (wholeL wq c bank roundCount count reach w).program (Delivered.owner q) = WholeLaunch.ctaProgram c q wq :=
  WholeLaunch.program_owner (projQ wq c bank roundCount count) reach w q

theorem w_host (d : Fin 2) :
    (wholeL wq c bank roundCount count reach w).program (HostReturnGrid.hostActor d) =
      WholeLaunch.hostProgram (projQ wq c bank roundCount count) d :=
  WholeLaunch.program_host (projQ wq c bank roundCount count) reach w d

theorem p_seg_owner (q : Route 2) (n : Nat) :
    ((projL wq c bank roundCount count reach w).program (Delivered.owner q)).segment n =
      ⟨Delivered.owner q, some, fun _ => ∅, fun _ => ∅⟩ := rfl

private theorem p_next_owner' (p : GridCompleted.Params) (q : Route p.W) (n : Nat) (τ : DistState) :
    ((HostReturnGrid.launch p reach w).program (Delivered.owner q)).next n τ =
      match (HostReturnGrid.ctaCode p q)[n]? with
      | some e => .emitGroup e [] (fun _ => n + 1)
      | none => .finish := by
  simp only [HostReturnGrid.launch]
  rw [HostReturnGrid.plan_owner]
  split <;> (rename_i heq; rw [heq])

theorem p_next_owner (q : Route 2) (n : Nat) (τ : DistState) :
    ((projL wq c bank roundCount count reach w).program (Delivered.owner q)).next n τ =
      match (projCode wq c bank roundCount count q)[n]? with
      | some e => .emitGroup e [] (fun _ => n + 1)
      | none => .finish :=
  p_next_owner' (projQ wq c bank roundCount count) q n τ

private theorem host_seg' (p : GridCompleted.Params) (d : Fin p.W) (n : Nat) :
    ((WholeLaunch.launch p reach w).program (HostReturnGrid.hostActor d)).segment (.host n) =
      ((HostReturnGrid.launch p reach w).program (HostReturnGrid.hostActor d)).segment n := by
  rw [WholeLaunch.program_host]
  simp only [HostReturnGrid.launch, WholeLaunch.hostProgram, HostReturnGrid.hostRank_hostActor]
  split <;> rfl

theorem host_seg (d : Fin 2) (n : Nat) :
    ((wholeL wq c bank roundCount count reach w).program (HostReturnGrid.hostActor d)).segment (.host n) =
      ((projL wq c bank roundCount count reach w).program (HostReturnGrid.hostActor d)).segment n :=
  host_seg' (projQ wq c bank roundCount count) d n

private theorem p_next_host' (p : GridCompleted.Params) (d : Fin p.W) (n : Nat) (τ : DistState) :
    ((HostReturnGrid.launch p reach w).program (HostReturnGrid.hostActor d)).next n τ =
      match (HostReturnGrid.hostCode p.W d)[n]? with
      | some e => .emitGroup e [] (fun _ => n + 1)
      | none => .finish := by
  simp only [HostReturnGrid.launch]
  rw [HostReturnGrid.plan_host]
  split <;> (rename_i heq; rw [heq])

theorem host_next (d : Fin 2) (n : Nat) (τ τ' : DistState) :
    (((wholeL wq c bank roundCount count reach w).program (HostReturnGrid.hostActor d)).next (.host n) τ =
      match (HostReturnGrid.hostCode 2 d)[n]? with
      | some e => .emitGroup e [] (fun _ => .host (n + 1))
      | none => .finish) ∧
    (((projL wq c bank roundCount count reach w).program (HostReturnGrid.hostActor d)).next n τ' =
      match (HostReturnGrid.hostCode 2 d)[n]? with
      | some e => .emitGroup e [] (fun _ => n + 1)
      | none => .finish) := by
  constructor
  · rw [w_host]; rfl
  · exact p_next_host' (projQ wq c bank roundCount count) d n τ'

private theorem w_start_owner' (p : GridCompleted.Params) (q : Route p.W) :
    (WholeLaunch.launch p reach w).start (Delivered.owner q) = some (.src (WholeLaunch.body p.combine p.W).start) := by
  simp [WholeLaunch.launch, GridCompleted.Params.agentRoute_owner]

theorem w_start_owner (q : Route 2) :
    (wholeL wq c bank roundCount count reach w).start (Delivered.owner q) = some (.src (WholeLaunch.body c 2).start) :=
  w_start_owner' (projQ wq c bank roundCount count) q

private theorem w_start_host' (p : GridCompleted.Params) (d : Fin p.W) :
    (WholeLaunch.launch p reach w).start (HostReturnGrid.hostActor d) = some (.host 0) := by
  simp [WholeLaunch.launch, HostReturnGrid.agentRoute_hostActor, HostReturnGrid.hostRank_hostActor]

theorem w_start_host (d : Fin 2) : (wholeL wq c bank roundCount count reach w).start (HostReturnGrid.hostActor d) = some (.host 0) :=
  w_start_host' (projQ wq c bank roundCount count) d

private theorem p_start_owner' (p : GridCompleted.Params) (q : Route p.W) :
    (HostReturnGrid.launch p reach w).start (Delivered.owner q) = some 0 := by
  simp [HostReturnGrid.launch, GridCompleted.Params.agentRoute_owner]

theorem p_start_owner (q : Route 2) : (projL wq c bank roundCount count reach w).start (Delivered.owner q) = some 0 :=
  p_start_owner' (projQ wq c bank roundCount count) q

private theorem p_start_host' (p : GridCompleted.Params) (d : Fin p.W) :
    (HostReturnGrid.launch p reach w).start (HostReturnGrid.hostActor d) = some 0 := by
  simp [HostReturnGrid.launch, HostReturnGrid.agentRoute_hostActor, HostReturnGrid.hostRank_hostActor]

theorem p_start_host (d : Fin 2) : (projL wq c bank roundCount count reach w).start (HostReturnGrid.hostActor d) = some 0 :=
  p_start_host' (projQ wq c bank roundCount count) d

private theorem start_other' (p : GridCompleted.Params) {a : Agent} (h₁ : GridCompleted.Params.agentRoute p.W a = none)
    (h₂ : HostReturnGrid.hostRank p.W a = none) :
    (WholeLaunch.launch p reach w).start a = none ∧ (HostReturnGrid.launch p reach w).start a = none := by
  simp [WholeLaunch.launch, HostReturnGrid.launch, h₁, h₂]

theorem start_other {a : Agent} (h₁ : GridCompleted.Params.agentRoute 2 a = none)
    (h₂ : HostReturnGrid.hostRank 2 a = none) :
    (wholeL wq c bank roundCount count reach w).start a = none ∧ (projL wq c bank roundCount count reach w).start a = none :=
  start_other' (projQ wq c bank roundCount count) h₁ h₂

end programs

/-! ### Inputs of a CTA that has not staged -/

theorem entry_withMem {q : Route 2} {count' mst rows recv : Nat} (b : BlockState) (m : RegionName → Nat → MemCell)
    (h₀ : m ⟨"sum"⟩ q.2.val = .of .int mst) (h₁ : m ⟨"sum"⟩ (q.2.val + 1) = .of .int (mst + rows))
    (h₂ : c = Bool.true → m ⟨"recv"⟩ q.2.val = .of .int recv) :
    { entry c q bank count' mst rows recv b with mem := m } = entry c q bank count' mst rows recv { b with mem := m } := by
  apply BlockState.ext <;> intros
  · rename_i r i
    simp only [entry, BlockState.setReg]
    obtain ⟨r⟩ := r
    split_ifs with e₀ e₁ e₂
    · obtain ⟨e, rfl⟩ := e₀; subst e; exact h₀
    · obtain ⟨e, rfl⟩ := e₁; subst e; exact h₁
    · obtain ⟨hc, e, rfl⟩ := e₂; subst e; exact h₂ hc
    · rfl
  all_goals rfl

theorem entry_fresh {σ τ : DistState} {q : Route 2} {b : BlockState}
    (hb : σ.view (agentOf q) = entry c q bank roundCount (mstOf c count q) (rowsOf c count q) (recvOf count q) b)
    (h : Fresh σ q τ) :
    τ.view (agentOf q) =
      entry c q bank roundCount (mstOf c count q) (rowsOf c count q) (recvOf count q) { b with mem := (τ.view (agentOf q)).mem } := by
  have cell (r : RegionName) (o : Nat) (hr : r = ⟨"sum"⟩ ∨ r = ⟨"recv"⟩) :
      (τ.view (agentOf q)).mem r o = (σ.view (agentOf q)).mem r o := by
    rw [view_mem, view_mem, address_plain q o (by rcases hr with rfl | rfl <;> simp)]
    exact h.2 _ ⟨rfl, by rcases hr with rfl | rfl <;> simp⟩
  conv_lhs => rw [← h.1, hb]
  apply entry_withMem
  · rw [cell _ _ (Or.inl rfl), hb]; simp [entry, BlockState.setReg]
  · rw [cell _ _ (Or.inl rfl), hb]; simp [entry, BlockState.setReg]
  · intro hc; rw [cell _ _ (Or.inr rfl), hb]; simp [entry, BlockState.setReg, hc]

theorem stageValue_fresh {σ τ : DistState} {q : Route 2} (h : Fresh σ q τ) (y : Addr) :
    stageValue c bank count τ q y = stageValue c bank count σ q y := by
  have hm : ∀ o, (τ.view (Delivered.owner q)).mem ⟨"send"⟩ o = (σ.view (Delivered.owner q)).mem ⟨"send"⟩ o := by
    intro o
    have e := view_mem τ q ⟨"send"⟩ o
    have e' := view_mem σ q ⟨"send"⟩ o
    rw [address_plain q o (by simp)] at e e'
    exact e.trans ((h.2 _ ⟨rfl, by simp⟩).trans e'.symm)
  unfold stageValue
  split
  · rfl
  · simp only [BlockState.readMemValue, BlockState.readMemAs, hm]

/-! ### Facts of reachable projection states -/

section reach
variable {reach : ShmemReach} {w : CellWrites} {init : DistState} {cs : Schedule} {f : Config Nat}

/-- Every pending transfer of the projection is a CTA's own NBI transfer. -/
theorem proj_pending
    (run : Run (projL wq c bank roundCount count reach w) ((projL wq c bank roundCount count reach w).initial init) cs f)
    {o : Outstanding} (ho : o ∈ f.pending) :
    ∃ q, o.owner = Delivered.owner q ∧
      (o.transfer = (projQ wq c bank roundCount count).dataTx q ∨
        (c = Bool.false ∧ o.transfer = (projQ wq c bank roundCount count).headerTx q)) ∧ o.values = none := by
  rcases (runTicketsAndDelivered run).1 o ho with ⟨q, h₁, h₂, h₃⟩ | ⟨hc, q, h₁, h₂, h₃⟩
  · exact ⟨q, h₁, Or.inl h₂, h₃⟩
  · exact ⟨q, h₁, Or.inr ⟨hc, h₂⟩, h₃⟩

/-- A cell in flight in the projection is a transfer destination. -/
theorem proj_inflight
    (run : Run (projL wq c bank roundCount count reach w) ((projL wq c bank roundCount count reach w).initial init) cs f)
    {y : Addr} (h : InFlight f.trace y) :
    ∃ q, y ∈ ((projQ wq c bank roundCount count).dataTx q).dst ∨ y ∈ ((projQ wq c bank roundCount count).headerTx q).dst := by
  obtain ⟨t, hpos, hy⟩ := h
  have hi : 0 < f.trace.countP (fun x => decide (x.2 = .initiate t)) := by
    unfold Transfer.pending at hpos; omega
  obtain ⟨x, hx, hxe⟩ := List.countP_pos_iff.mp hi
  simp only [decide_eq_true_eq] at hxe
  obtain ⟨u, hu, hue⟩ := List.mem_filterMap.mp hx
  cases u with
  | segment => simp [Occurrence.event?] at hue
  | delivered a t' st => simp only [Occurrence.event?, Option.some.injEq] at hue; subst hue; simp at hxe
  | issued a e =>
    simp only [Occurrence.event?, Option.some.injEq] at hue
    subst hue
    obtain ⟨q, -, -, ht⟩ := plan_initiate (issued_mem_plan run hu) hxe
    exact ⟨q, by rcases ht with rfl | ⟨-, rfl⟩; exacts [Or.inl hy, Or.inr hy]⟩

end reach

theorem walk_nil {cfg : LaunchArgs} {free : Bool} {n : Nat} {k k' : Cursor} {s s' : BlockState}
    (h : walkTo cfg free n k s = some ([], k', s')) : n = 0 ∧ k' = k ∧ s' = s := by
  cases n with
  | zero => simp only [walkTo, Option.some.injEq, Prod.mk.injEq] at h; exact ⟨rfl, h.2.1.symm, h.2.2.symm⟩
  | succ n =>
    simp only [walkTo, bind, Option.bind_eq_some_iff] at h
    obtain ⟨_, -, ⟨g, r⟩, -, _, -, ⟨es, k2, s2⟩, -, hw⟩ := h
    simp [pure] at hw

/-! ### The relation at the start, and after one step of one agent -/

theorem sim_init {σ : DistState} {w : CellWrites} (adm : Admissible c bank roundCount count σ w) (reach : ShmemReach) :
    Sim wq c bank roundCount count σ ((wholeL wq c bank roundCount count reach w).initial σ)
      ((projL wq c bank roundCount count reach w).initial (stage c bank count σ)) where
  mach := ⟨List.Forall₂.nil, rfl⟩
  ranks := adm.ranks
  same y hy := by
    have pc0 (q : Route 2) : ((projL wq c bank roundCount count reach w).initial (stage c bank count σ)).pc
        (Delivered.owner q) = some (.ready 0) := by
      simp only [Launch.initial, p_start_owner, Option.map_some]
    exact (stage_frame c bank count σ (fun q => hy q (pc0 q))).symm
  staged q y hy := stage_cell c bank roundCount count adm.fits σ hy
  cta q := by
    simp only [Launch.initial, w_start_owner, p_start_owner, Option.map_some]
    exact .pre ⟨rfl, fun _ _ => rfl⟩
  host d := by
    simp only [Launch.initial, w_start_host, p_start_host, Option.map_some]
    exact .ready 0
  other a h₁ h₂ := by
    simp only [Launch.initial, (start_other h₁ h₂).1, (start_other h₁ h₂).2, Option.map_none, and_self]
  started o ho := by cases ho
  hist := .nil
  order := by intro q i r w hi; simp [Launch.initial] at hi
  pre0 _ _ _ ho := by cases ho

/-- The memory parts of the relation after a step that stages no CTA, from memories updated
at the same cells with the same values outside staged and input cells. -/
theorem upd_parts {σ : DistState} {sw : Config WholeLaunch.PC} {sp : Config Nat} {mw mp : DistState}
    {pp : Agent → Option (Cursor Nat)} {A : Addr → Prop} (hsim : Sim wq c bank roundCount count σ sw sp)
    (hupd : Upd A sw.mem mw sp.mem mp) (hA : ∀ y, A y → ∀ q, y ∉ stageCells c bank count q ∧ ¬ Input q y)
    (hU : ∀ q : Route 2, sp.pc (Delivered.owner q) = some (.ready 0) → pp (Delivered.owner q) = some (.ready 0)) :
    (∀ y, (∀ q : Route 2, pp (Delivered.owner q) = some (.ready 0) → y ∉ stageCells c bank count q) →
      mw.cell y = mp.cell y) ∧
    (∀ q, ∀ y ∈ stageCells c bank count q, mp.cell y = stageValue c bank count σ q y) ∧
    (∀ q y, Input q y → mw.cell y = sw.mem.cell y) := by
  refine ⟨fun y hy => ?_, fun q y hy => ?_, fun q y hy => ?_⟩
  · rcases hupd y with ⟨e₁, e₂⟩ | ⟨-, e⟩
    · rw [e₁, e₂]; exact hsim.same y (fun q h => hy q (hU q h))
    · exact e
  · rcases hupd y with ⟨-, e₂⟩ | ⟨ha, -⟩
    · rw [e₂]; exact hsim.staged q y hy
    · exact absurd hy (hA y ha q).1
  · rcases hupd y with ⟨e₁, -⟩ | ⟨ha, -⟩
    · exact e₁
    · exact absurd hy (hA y ha q).2

/-- **One agent's step.** The relation holds after a step of agent `a` that keeps every
other agent's position and local part. -/
theorem sim_agent {σ : DistState} {sw sw' : Config WholeLaunch.PC} {sp sp' : Config Nat} {a : Agent}
    (hsim : Sim wq c bank roundCount count σ sw sp)
    (hmach : MachMatch sw'.toMachine sp'.toMachine) (hranks : sw'.mem.numRanks = 2)
    (hsame : ∀ y, (∀ q : Route 2, sp'.pc (Delivered.owner q) = some (.ready 0) → y ∉ stageCells c bank count q) →
      sw'.mem.cell y = sp'.mem.cell y)
    (hstaged : ∀ q, ∀ y ∈ stageCells c bank count q, sp'.mem.cell y = stageValue c bank count σ q y)
    (hinput : ∀ q : Route 2, Delivered.owner q ≠ a → ∀ y, Input q y → sw'.mem.cell y = sw.mem.cell y)
    (hloc : ∀ q : Route 2, Delivered.owner q ≠ a → DistState.SameLocal (agentOf q) sw.mem sw'.mem)
    (hpc : ∀ b, b ≠ a → sw'.pc b = sw.pc b ∧ sp'.pc b = sp.pc b)
    (hstarted : ∀ o ∈ sp'.pending, ∀ q : Route 2, o.owner = Delivered.owner q →
      sp'.pc (Delivered.owner q) ≠ some (.ready 0))
    (hcta : ∀ q : Route 2, Delivered.owner q = a →
      CtaRel wq c bank roundCount count σ q sw'.mem (sw'.pc (Delivered.owner q)) (sp'.pc (Delivered.owner q)))
    (hhost : ∀ d : Fin 2, HostReturnGrid.hostActor d = a →
      HostRel d (sw'.pc (HostReturnGrid.hostActor d)) (sp'.pc (HostReturnGrid.hostActor d)))
    (hoth : GridCompleted.Params.agentRoute 2 a = none → HostReturnGrid.hostRank 2 a = none →
      sw'.pc a = none ∧ sp'.pc a = none)
    {o op : Occurrence} (hhw : sw'.history = sw.history ++ [o]) (hhp : sp'.history = sp.history ++ [op])
    (hm : HistMatch c bank count o op) (hprog : o.program? = some a) (hfirst : FirstOf sw.history o)
    (hself : ∀ q : Route 2, Delivered.owner q = a → sp'.pc (Delivered.owner q) ≠ some (.ready 0)) :
    Sim wq c bank roundCount count σ sw' sp' where
  hist := by rw [hhw, hhp]; exact forall₂_snoc hsim.hist hm
  order := by rw [hhw]; exact stagedFirst_snoc hsim.order hfirst
  pre0 q h o' ho' := by
    by_cases e : Delivered.owner q = a
    · exact absurd h (hself q e)
    · rw [(hpc _ e).2] at h
      rw [hhw] at ho'
      rcases List.mem_append.mp ho' with ho' | ho'
      · exact hsim.pre0 q h o' ho'
      · rw [List.mem_singleton] at ho'; subst ho'; rw [hprog]; exact fun h' => e (Option.some.inj h').symm
  mach := hmach
  ranks := hranks
  same := hsame
  staged := hstaged
  cta q := by
    by_cases e : Delivered.owner q = a
    · exact hcta q e
    · rw [(hpc _ e).1, (hpc _ e).2]
      exact (hsim.cta q).move (hloc q e) (hinput q e)
  host d := by
    by_cases e : HostReturnGrid.hostActor d = a
    · exact hhost d e
    · rw [(hpc _ e).1, (hpc _ e).2]; exact hsim.host d
  other b h₁ h₂ := by
    by_cases e : b = a
    · subst e; exact hoth h₁ h₂
    · rw [(hpc _ e).1, (hpc _ e).2]; exact hsim.other b h₁ h₂
  started := hstarted

/-- **A step of no agent.** The relation holds after a step that keeps every position and
every local part. -/
theorem sim_still {σ : DistState} {sw sw' : Config WholeLaunch.PC} {sp sp' : Config Nat}
    (hsim : Sim wq c bank roundCount count σ sw sp)
    (hmach : MachMatch sw'.toMachine sp'.toMachine) (hranks : sw'.mem.numRanks = 2)
    (hsame : ∀ y, (∀ q : Route 2, sp'.pc (Delivered.owner q) = some (.ready 0) → y ∉ stageCells c bank count q) →
      sw'.mem.cell y = sp'.mem.cell y)
    (hstaged : ∀ q, ∀ y ∈ stageCells c bank count q, sp'.mem.cell y = stageValue c bank count σ q y)
    (hinput : ∀ q y, Input q y → sw'.mem.cell y = sw.mem.cell y)
    (hloc : ∀ q : Route 2, DistState.SameLocal (agentOf q) sw.mem sw'.mem)
    (hpw : sw'.pc = sw.pc) (hpp : sp'.pc = sp.pc)
    (hstarted : ∀ o ∈ sp'.pending, o ∈ sp.pending)
    {o : Occurrence} (hdel : ∃ a t s, o = .delivered a t s) (hhw : sw'.history = sw.history ++ [o])
    (hhp : sp'.history = sp.history ++ [o]) :
    Sim wq c bank roundCount count σ sw' sp' where
  hist := by rw [hhw, hhp]; obtain ⟨a, t, s, rfl⟩ := hdel; exact forall₂_snoc hsim.hist ⟨rfl, rfl, rfl⟩
  order := by
    rw [hhw]; refine stagedFirst_snoc hsim.order ?_
    obtain ⟨a, t, s, rfl⟩ := hdel; intro q r w h; cases h
  pre0 q h o' ho' := by
    rw [hpp] at h; rw [hhw] at ho'
    rcases List.mem_append.mp ho' with ho' | ho'
    · exact hsim.pre0 q h o' ho'
    · rw [List.mem_singleton] at ho'; subst ho'; obtain ⟨a, t, s, rfl⟩ := hdel; simp [Occurrence.program?]
  mach := hmach
  ranks := hranks
  same := hsame
  staged := hstaged
  cta q := by rw [hpw, hpp]; exact (hsim.cta q).move (hloc q) (hinput q)
  host d := by rw [hpw, hpp]; exact hsim.host d
  other b h₁ h₂ := by rw [hpw, hpp]; exact hsim.other b h₁ h₂
  started o ho q e := by rw [hpp]; exact hsim.started o (hstarted o ho) q e

/-! ### Fired groups on two machines -/

theorem group_sim {P₁ P₂ : Type} {l₁ : Launch P₁} {l₂ : Launch P₂} (hc : l₁.cells = l₂.cells)
    (hi : l₁.initialCount = l₂.initialCount) (hs : l₁.symm = l₂.symm) {a : Agent} {s₁ s₂ : Machine}
    (hm : MachMatch s₁ s₂) {x y : Emission}
    (hxy : x = y ∨ (x.event = y.event ∧ x.data = y.data ∧ x.event.accesses = [] ∧
      ∃ cn cmp n m, x.event = .wait cn cmp n m))
    (hag : ∀ z ∈ fireAddrs x, s₁.mem.cell z = s₂.mem.cell z) {f₁ : Machine} {vs : List (Option MemCell)}
    (g : FireGroup l₁ a s₁ [x] f₁ vs) :
    ∃ f₂, FireGroup l₂ a s₂ [y] f₂ vs ∧ MachMatch f₁ f₂ ∧ Upd (· ∈ writeAddrs x) s₁.mem f₁.mem s₂.mem f₂.mem := by
  cases g with
  | @cons _ _ mem ps v _ _ _ access available ordered fire rest =>
    cases rest with
    | nil =>
      obtain ⟨m₂, fire₂, upd⟩ := fire_sim hc hi hm hag fire
      have occ : OccMatch (.issued a x) (.issued a y) := by
        rcases hxy with rfl | ⟨e, d, -, w⟩
        · exact ⟨rfl, Or.inl rfl⟩
        · exact ⟨rfl, Or.inr ⟨e, d, w⟩⟩
      have hm' : MachMatch ⟨mem, s₁.history ++ [.issued a x], ps⟩ ⟨m₂, s₂.history ++ [.issued a y], ps⟩ :=
        ⟨forall₂_snoc hm.hist occ, rfl⟩
      refine ⟨_, .cons ?_ ?_ ?_ ?_ (.nil _), hm', upd⟩
      · rcases hxy with rfl | ⟨e, -, hacc, -⟩
        · rw [← hs]; exact access
        · intro k p m h; rw [← e, hacc] at h; cases h
      · rcases hxy with rfl | ⟨e, -, hacc, -⟩
        · intro k p m h; rw [← hm.inFlight]; exact available k p m h
        · intro k p m h; rw [← e, hacc] at h; cases h
      · rcases hxy with rfl | ⟨e, -, -, cn, cmp, n, m, w⟩
        · rw [← hm.pendingFence]; exact ordered
        · intro hpf
          rcases hpf with ⟨_, _, _, _, _, _, _, _, _, _, _, hb, _⟩ | ⟨⟨_, _, hb⟩, _⟩
          · rw [← e, w] at hb; cases hb
          · rw [← e, w] at hb; cases hb
      · rcases hxy with rfl | ⟨e, d, -, w⟩
        · exact fire₂
        · obtain ⟨ya, ye, yd⟩ := y
          simp only at e d
          subst e d
          exact fire_wait_actor w fire₂

theorem group_calm {P : Type} {l : Launch P} (hw : KeepsRanks l.cells) {a : Agent} {s f : Machine} {x : Emission}
    {vs : List (Option MemCell)} (g : FireGroup l a s [x] f vs) : Calm s.mem f.mem := by
  cases g with
  | cons _ _ _ fire rest => cases rest with
    | nil => exact fire_calm hw fire

theorem fire_pending {P : Type} {l : Launch P} {s : Machine} {x : Emission} {m : DistState}
    {ps : List Outstanding} {v : Option MemCell} (f : Fire l s x m ps v) :
    ps = s.pending ∨ ∃ t o, x.event = .initiate t ∧ o.owner = x.actor ∧ ps = o :: s.pending := by
  cases f with
  | initiate a t _ => exact Or.inr ⟨t, _, rfl, rfl, rfl⟩
  | _ => exact Or.inl rfl

theorem group_pending {P : Type} {l : Launch P} {a : Agent} {s f : Machine} {x : Emission}
    {vs : List (Option MemCell)} (g : FireGroup l a s [x] f vs) :
    f.pending = s.pending ∨ ∃ t o, x.event = .initiate t ∧ o.owner = x.actor ∧ f.pending = o :: s.pending := by
  cases g with
  | cons _ _ _ fire rest => cases rest with
    | nil => exact fire_pending fire

theorem group_hist {P : Type} {l : Launch P} {a : Agent} {s f : Machine} {x : Emission}
    {vs : List (Option MemCell)} (g : FireGroup l a s [x] f vs) : f.history = s.history ++ [.issued a x] := by
  cases g with
  | cons _ _ _ _ rest => cases rest with
    | nil => rfl

theorem MachMatch.symm {s₁ s₂ : Machine} (h : MachMatch s₁ s₂) : MachMatch s₂ s₁ := by
  refine ⟨?_, h.pend.symm⟩
  have hs : ∀ {o₁ o₂ : Occurrence}, OccMatch o₁ o₂ → OccMatch o₂ o₁ := by
    intro o₁ o₂ ho
    cases o₁ <;> cases o₂ <;> simp only [OccMatch] at ho ⊢
    · exact ho.symm
    · obtain ⟨rfl, rfl | ⟨e, d, w⟩⟩ := ho
      · exact ⟨rfl, Or.inl rfl⟩
      · exact ⟨rfl, Or.inr ⟨e.symm, d.symm, by rw [← e]; exact w⟩⟩
    · obtain ⟨rfl, rfl, rfl⟩ := ho; exact ⟨rfl, rfl, rfl⟩
  exact List.Forall₂.flip (h.hist.imp (fun _ _ => hs))

theorem Upd.symm {A : Addr → Prop} {m₁ m₁' m₂ m₂' : DistState} (h : Upd A m₁ m₁' m₂ m₂') : Upd A m₂ m₂' m₁ m₁' := by
  intro y
  rcases h y with ⟨e₁, e₂⟩ | ⟨ha, e⟩
  · exact Or.inl ⟨e₂, e₁⟩
  · exact Or.inr ⟨ha, e.symm⟩


/-! ### Inverting one step -/

/-- The configuration after a segment of `a` at `pc` that left memory `mem`. -/
abbrev segNext {P : Type} (l : Launch P) (s : Config P) (a : Agent) (pc : P) (mem : DistState) : Config P :=
  { s with
    mem := mem
    history := s.history ++ [.segment a (((l.program a).segment pc).reads s.mem) (((l.program a).segment pc).writes s.mem)]
    pc := Function.update s.pc a (((l.program a).next pc s.mem).cursor) }

theorem ready_inv {P : Type} {l : Launch P} {s s' : Config P} {a : Agent} {pc : P}
    (h : s.pc a = some (.ready pc)) (st : step l s (.agent a) s') :
    ∃ mem, ((l.program a).segment pc).run s.mem = some mem ∧
      (∀ p, p ∈ ((l.program a).segment pc).reads s.mem ∪ ((l.program a).segment pc).writes s.mem →
        AccessibleAt l.symm a p ∧ ¬ InFlight s.trace p) ∧ s' = segNext l s a pc mem := by
  cases st with
  | segment atPC code owner access success =>
    rw [h] at atPC
    cases atPC
    subst code
    exact ⟨_, success, access, rfl⟩
  | fire atPC => rw [h] at atPC; cases atPC

theorem seg_step {P : Type} {l : Launch P} {s : Config P} {a : Agent} {pc : P} {mem : DistState}
    (h : s.pc a = some (.ready pc)) (owner : ((l.program a).segment pc).agent = a)
    (access : ∀ p, p ∈ ((l.program a).segment pc).reads s.mem ∪ ((l.program a).segment pc).writes s.mem →
        AccessibleAt l.symm a p ∧ ¬ InFlight s.trace p)
    (success : ((l.program a).segment pc).run s.mem = some mem) :
    step l s (.agent a) (segNext l s a pc mem) :=
  step.segment h rfl owner access success

theorem run_snoc {P : Type} {l : Launch P} {s t u : Config P} {cs : Schedule} {ch : Choice}
    (r : Run l s cs t) (st : step l t ch u) : Run l s (cs ++ [ch]) u := by
  induction r with
  | nil => exact .cons st (.nil _)
  | cons h _ ih => exact .cons h (ih st)

/-! ### The position relations, inverted -/

theorem CtaRel.ready_p {σ τ : DistState} {q : Route 2} {cw : Option (Cursor WholeLaunch.PC)} {cp : Option (Cursor Nat)}
    (h : CtaRel wq c bank roundCount count σ q τ cw cp) {pc : WholeLaunch.PC} (hw : cw = some (.ready pc)) :
    ∃ i, cp = some (.ready i) := by
  subst hw; cases h <;> exact ⟨_, rfl⟩

theorem CtaRel.ready_w {σ τ : DistState} {q : Route 2} {cw : Option (Cursor WholeLaunch.PC)} {cp : Option (Cursor Nat)}
    (h : CtaRel wq c bank roundCount count σ q τ cw cp) {i : Nat} (hp : cp = some (.ready i)) :
    ∃ pc, cw = some (.ready pc) := by
  subst hp; cases h <;> exact ⟨_, rfl⟩

theorem CtaRel.waiting_p {σ τ : DistState} {q : Route 2} {cw : Option (Cursor WholeLaunch.PC)} {cp : Option (Cursor Nat)}
    (h : CtaRel wq c bank roundCount count σ q τ cw cp) {x : Emission} {t : List Emission}
    {k : List (Option MemCell) → WholeLaunch.PC} (hw : cw = some (.waiting x t k)) :
    t = [] ∧ ∃ y kp, cp = some (.waiting y [] kp) := by
  subst hw; cases h <;> exact ⟨rfl, _, _, rfl⟩

theorem CtaRel.waiting_w {σ τ : DistState} {q : Route 2} {cw : Option (Cursor WholeLaunch.PC)} {cp : Option (Cursor Nat)}
    (h : CtaRel wq c bank roundCount count σ q τ cw cp) {y : Emission} {t : List Emission}
    {k : List (Option MemCell) → Nat} (hp : cp = some (.waiting y t k)) :
    t = [] ∧ ∃ x kw, cw = some (.waiting x [] kw) := by
  subst hp; cases h <;> exact ⟨rfl, _, _, rfl⟩

theorem CtaRel.none_iff {σ τ : DistState} {q : Route 2} {cw : Option (Cursor WholeLaunch.PC)} {cp : Option (Cursor Nat)}
    (h : CtaRel wq c bank roundCount count σ q τ cw cp) : cw = none ↔ cp = none := by
  cases h <;> simp

theorem HostRel.ready_p {d : Fin 2} {cw : Option (Cursor WholeLaunch.PC)} {cp : Option (Cursor Nat)}
    (h : HostRel d cw cp) {pc : WholeLaunch.PC} (hw : cw = some (.ready pc)) :
    ∃ n, pc = .host n ∧ cp = some (.ready n) := by
  subst hw; cases h; exact ⟨_, rfl, rfl⟩

theorem HostRel.ready_w {d : Fin 2} {cw : Option (Cursor WholeLaunch.PC)} {cp : Option (Cursor Nat)}
    (h : HostRel d cw cp) {n : Nat} (hp : cp = some (.ready n)) : cw = some (.ready (.host n)) := by
  subst hp; cases h; rfl

theorem HostRel.waiting_p {d : Fin 2} {cw : Option (Cursor WholeLaunch.PC)} {cp : Option (Cursor Nat)}
    (h : HostRel d cw cp) {x : Emission} {t : List Emission}
    {k : List (Option MemCell) → WholeLaunch.PC} (hw : cw = some (.waiting x t k)) :
    ∃ n, t = [] ∧ (HostReturnGrid.hostCode 2 d)[n]? = some x ∧ k = (fun _ => .host (n + 1)) ∧
      cp = some (.waiting x [] (fun _ => n + 1)) := by
  subst hw; cases h with
  | waiting n e he => exact ⟨n, rfl, he, rfl, rfl⟩

theorem HostRel.waiting_w {d : Fin 2} {cw : Option (Cursor WholeLaunch.PC)} {cp : Option (Cursor Nat)}
    (h : HostRel d cw cp) {y : Emission} {t : List Emission}
    {k : List (Option MemCell) → Nat} (hp : cp = some (.waiting y t k)) :
    ∃ n, t = [] ∧ (HostReturnGrid.hostCode 2 d)[n]? = some y ∧ k = (fun _ => n + 1) ∧
      cw = some (.waiting y [] (fun _ => .host (n + 1))) := by
  subst hp; cases h with
  | waiting n e he => exact ⟨n, rfl, he, rfl, rfl⟩

theorem HostRel.none_iff {d : Fin 2} {cw : Option (Cursor WholeLaunch.PC)} {cp : Option (Cursor Nat)}
    (h : HostRel d cw cp) : cw = none ↔ cp = none := by
  cases h <;> simp

/-! ### Agents -/

theorem agent_cases (a : Agent) : (∃ q : Route 2, a = Delivered.owner q) ∨ (∃ d : Fin 2, a = HostReturnGrid.hostActor d) ∨
    (GridCompleted.Params.agentRoute 2 a = none ∧ HostReturnGrid.hostRank 2 a = none) := by
  cases hr : GridCompleted.Params.agentRoute 2 a with
  | some q => exact Or.inl ⟨q, owner_of_route hr⟩
  | none =>
    cases hd : HostReturnGrid.hostRank 2 a with
    | some d => exact Or.inr (Or.inl ⟨d, host_of_rank hd⟩)
    | none => exact Or.inr (Or.inr ⟨rfl, rfl⟩)

theorem route_owner_ne (q : Route 2) : GridCompleted.Params.agentRoute 2 (Delivered.owner q) ≠ none := by
  rw [GridCompleted.Params.agentRoute_owner]; simp

theorem rank_host_ne (d : Fin 2) : HostReturnGrid.hostRank 2 (HostReturnGrid.hostActor d) ≠ none := by
  rw [HostReturnGrid.hostRank_hostActor]; simp

theorem hostActor_inj {d d' : Fin 2} (h : HostReturnGrid.hostActor d = HostReturnGrid.hostActor d') : d = d' := by
  have := congrArg (HostReturnGrid.hostRank 2) h
  rw [HostReturnGrid.hostRank_hostActor, HostReturnGrid.hostRank_hostActor] at this
  exact Option.some.inj this

theorem quiet_within (q : Route 2) :
    (WholeLaunch.quietWait c q).actor.within (Delivered.owner q) ∧
      ((projQ wq c bank roundCount count).quietWait q).actor.within (Delivered.owner q) := by
  constructor <;> simp [WholeLaunch.quietWait, GridCompleted.Params.quietWait, GridSignals.elected, Delivered.owner,
    Agent.within, Agent.cta?]

theorem exit_match {q : Route 2} {y : Emission}
    (h : EmMatch wq c bank roundCount count q (HostReturnGrid.ctaExit q) y) : y = HostReturnGrid.ctaExit q := by
  rcases h with h | ⟨h, -⟩
  · exact h.symm
  · have := congrArg Emission.event h
    simp [HostReturnGrid.ctaExit, WholeLaunch.quietWait, HostReturnGrid.joinBookkeeping,
      CurrentStreamOrder.Bookkeeping.release] at this

section steps
variable {σ : DistState} {reach : ShmemReach} {w : CellWrites}

theorem init_eq : (wholeL wq c bank roundCount count reach w).initialCount = (projL wq c bank roundCount count reach w).initialCount := by
  funext x; cases x <;> rfl

theorem plan_owner_eq (q : Route 2) :
    HostReturnGrid.plan (projQ wq c bank roundCount count) (Delivered.owner q) = projCode wq c bank roundCount count q :=
  HostReturnGrid.plan_owner (projQ wq c bank roundCount count) q

theorem plan_host_eq (d : Fin 2) :
    HostReturnGrid.plan (projQ wq c bank roundCount count) (HostReturnGrid.hostActor d) = HostReturnGrid.hostCode 2 d :=
  HostReturnGrid.plan_host (projQ wq c bank roundCount count) d

/-- **After a step that changes no cell.** -/
theorem sim_calm {sw sw' : Config WholeLaunch.PC} {sp sp' : Config Nat} {a : Agent}
    (hsim : Sim wq c bank roundCount count σ sw sp) (hmach : MachMatch sw'.toMachine sp'.toMachine)
    (hranks : sw'.mem.numRanks = sw.mem.numRanks) (hcw : sw'.mem.cell = sw.mem.cell) (hcp : sp'.mem.cell = sp.mem.cell)
    (hloc : ∀ q : Route 2, Delivered.owner q ≠ a → DistState.SameLocal (agentOf q) sw.mem sw'.mem)
    (hpc : ∀ b, b ≠ a → sw'.pc b = sw.pc b ∧ sp'.pc b = sp.pc b) (hpend : sp'.pending = sp.pending)
    (hnot0 : ∀ q : Route 2, Delivered.owner q = a →
      sp'.pc (Delivered.owner q) ≠ some (.ready 0) ∧ sp.pc (Delivered.owner q) ≠ some (.ready 0))
    (hcta : ∀ q : Route 2, Delivered.owner q = a →
      CtaRel wq c bank roundCount count σ q sw'.mem (sw'.pc (Delivered.owner q)) (sp'.pc (Delivered.owner q)))
    (hhost : ∀ d : Fin 2, HostReturnGrid.hostActor d = a →
      HostRel d (sw'.pc (HostReturnGrid.hostActor d)) (sp'.pc (HostReturnGrid.hostActor d)))
    (hoth : GridCompleted.Params.agentRoute 2 a = none → HostReturnGrid.hostRank 2 a = none →
      sw'.pc a = none ∧ sp'.pc a = none)
    {o op : Occurrence} (hhw : sw'.history = sw.history ++ [o]) (hhp : sp'.history = sp.history ++ [op])
    (hm : HistMatch c bank count o op) (hprog : o.program? = some a) (hfirst : FirstOf sw.history o) :
    Sim wq c bank roundCount count σ sw' sp' := by
  have back : ∀ q : Route 2, sp.pc (Delivered.owner q) = some (.ready 0) → sp'.pc (Delivered.owner q) = some (.ready 0) := by
    intro q h
    by_cases e : Delivered.owner q = a
    · exact absurd h (hnot0 q e).2
    · rw [(hpc _ e).2]; exact h
  refine sim_agent (a := a) hsim hmach (hranks.trans hsim.ranks) ?_ ?_ ?_ hloc hpc ?_ hcta hhost hoth
    hhw hhp hm hprog hfirst (fun q e => (hnot0 q e).1)
  · intro y hy
    rw [congrFun hcw y, congrFun hcp y]
    exact hsim.same y (fun q h => hy q (back q h))
  · intro q y hy; rw [congrFun hcp y]; exact hsim.staged q y hy
  · intro q _ y _; exact congrFun hcw y
  · intro o ho q e
    by_cases ea : Delivered.owner q = a
    · exact (hnot0 q ea).1
    · rw [(hpc _ ea).2]; rw [hpend] at ho; exact hsim.started o ho q e

/-- **A CTA segment on both launches.** At a ready CTA, the whole launch's segment runs
and may access its cells, and the two launches' segments keep the relation. -/
theorem cta_seg (adm : Admissible c bank roundCount count σ w)
    {sw : Config WholeLaunch.PC} {sp : Config Nat} (hsim : Sim wq c bank roundCount count σ sw sp)
    {init : DistState} {cs : Schedule}
    (reachP : Run (projL wq c bank roundCount count reach w) ((projL wq c bank roundCount count reach w).initial init) cs sp)
    {q : Route 2} {pc : WholeLaunch.PC} {i : Nat}
    (hw : sw.pc (Delivered.owner q) = some (.ready pc)) (hp : sp.pc (Delivered.owner q) = some (.ready i)) :
    ∃ mem, (((wholeL wq c bank roundCount count reach w).program (Delivered.owner q)).segment pc).run sw.mem = some mem ∧
      (((wholeL wq c bank roundCount count reach w).program (Delivered.owner q)).segment pc).agent = Delivered.owner q ∧
      (∀ p, p ∈ (((wholeL wq c bank roundCount count reach w).program (Delivered.owner q)).segment pc).reads sw.mem ∪
          (((wholeL wq c bank roundCount count reach w).program (Delivered.owner q)).segment pc).writes sw.mem →
        AccessibleAt (wholeL wq c bank roundCount count reach w).symm (Delivered.owner q) p ∧ ¬ InFlight sw.trace p) ∧
      Sim wq c bank roundCount count σ (segNext (wholeL wq c bank roundCount count reach w) sw (Delivered.owner q) pc mem)
        (segNext (projL wq c bank roundCount count reach w) sp (Delivered.owner q) i sp.mem) := by
  have hag : (((wholeL wq c bank roundCount count reach w).program (Delivered.owner q)).segment pc).agent =
      Delivered.owner q := by
    rw [w_owner]; cases pc <;> rfl
  have hc := hsim.cta q
  rw [hw, hp] at hc
  have hpc : ∀ b, b ≠ Delivered.owner q →
      (segNext (wholeL wq c bank roundCount count reach w) sw (Delivered.owner q) pc sw.mem).pc b = sw.pc b ∧
      (segNext (projL wq c bank roundCount count reach w) sp (Delivered.owner q) i sp.mem).pc b = sp.pc b :=
    fun b ne => ⟨Function.update_of_ne ne _ _, Function.update_of_ne ne _ _⟩
  cases hc with
  | pre fresh =>
    obtain ⟨b, hb⟩ := adm.entry q
    obtain ⟨e, k1, evs, S, τ', run, next, ret, walk, plan, reads, writes, frame, values, ranks', loc⟩ :=
      stage_run adm.fits adm.bound hsim.ranks (entry_fresh hb fresh)
    have im0 := issue_match (wq := wq) (c := c) (bank := bank) (roundCount := roundCount) (count := count) q
    rw [← plan] at im0
    have im := im0
    rw [List.map_cons, wholeIssue_cons] at im
    obtain ⟨y, tl, hL, hm, -⟩ := head_match im
    have hy : (projCode wq c bank roundCount count q)[0]? = some y := by rw [hL]; rfl
    have wnext : ((wholeL wq c bank roundCount count reach w).program (Delivered.owner q)).next
        (.src (WholeLaunch.body c 2).start) sw.mem =
        .emitGroup (e.emission (agentOf q)) []
          (if wq && fenceRelease (e.emission (agentOf q)) then fun _ => .quiet k1 else fun _ => .src k1) := by
      rw [w_owner]; exact cta_emit next
    have pnext : ((projL wq c bank roundCount count reach w).program (Delivered.owner q)).next 0 sp.mem =
        .emitGroup y [] (fun _ => 0 + 1) := by rw [p_next_owner, hy]
    have hseg : ((wholeL wq c bank roundCount count reach w).program (Delivered.owner q)).segment
        (.src (WholeLaunch.body c 2).start) = (agentProgram (WholeLaunch.args q)).segment (WholeLaunch.body c 2).start := by
      rw [w_owner]; rfl
    refine ⟨τ', by rw [hseg]; exact run, hag, ?_, ?_⟩
    · intro p hp'
      rw [hseg] at hp'
      have hcls : Input q p ∨ p ∈ stageCells c bank count q := by
        rcases hp' with h | h
        · exact Or.inl (reads p h)
        · exact Or.inr (writes p h)
      have hsp : p.space = .global q.1.val := by
        rcases hcls with h | h
        · exact h.1
        · exact (mem_stageCells h).1
      refine ⟨⟨by rw [hsp]; exact accessible_global _ _, by rw [hsp]; exact Or.inl rfl⟩, ?_⟩
      rw [hsim.mach.inFlight]
      intro hf
      obtain ⟨q', hd⟩ := proj_inflight reachP hf
      rcases hcls with h | h
      · exact dst_not_input hd h
      · have apart := stageCells_apart c bank roundCount count adm.fits h q'
        rcases hd with hd | hd
        · exact apart.1 hd
        · exact apart.2.1 hd
    · refine sim_agent (a := Delivered.owner q) hsim ⟨forall₂_snoc hsim.mach.hist (by exact rfl), hsim.mach.pend⟩
        (ranks'.trans hsim.ranks) ?_ (fun q' y hy => hsim.staged q' y hy) ?_ (fun q' ne => loc _ ne) hpc ?_ ?_ ?_ ?_
        rfl rfl ?_ rfl ?_ ?_
      · intro y hy
        show τ'.cell y = sp.mem.cell y
        by_cases hyq : y ∈ stageCells c bank count q
        · rw [values y hyq, stageValue_fresh fresh y, hsim.staged q y hyq]
        · rw [frame y hyq]
          refine hsim.same y (fun q' h' => ?_)
          by_cases e' : q' = q
          · subst e'; exact hyq
          · refine hy q' ?_
            show Function.update sp.pc (Delivered.owner q) _ (Delivered.owner q') = _
            rw [Function.update_of_ne (fun h => e' (owner_inj h))]; exact h'
      · intro q' _ y hy
        exact frame y (fun h => stage_not_input h hy)
      · intro o ho q' e'
        by_cases eq : q' = q
        · subst eq
          simp [Function.update_self, pnext, Next.cursor]
        · show Function.update sp.pc (Delivered.owner q) _ (Delivered.owner q') ≠ _
          rw [Function.update_of_ne (fun h => eq (owner_inj h))]
          exact hsim.started o ho q' e'
      · intro q' e'
        obtain rfl := owner_inj e'
        simp only [Function.update_self, wnext, pnext, Next.cursor]
        exact .fire ⟨ret, _, _, _, _, _, walk, rfl, BlockState.AgreeOn.refl _ _⟩ im0 hy hm
      · intro d e'; exact absurd e' (HostReturnGrid.hostActor_ne_owner d q)
      · intro h _; exact absurd h (route_owner_ne q)
      · refine ⟨rfl, Or.inr ⟨q, rfl, rfl, rfl, fun y hy => ?_, fun y hy => ?_⟩⟩
        · rw [hseg] at hy; exact reads y hy
        · rw [hseg] at hy; exact writes y hy
      · intro q' r w' e _ o' ho'
        simp only [Occurrence.segment.injEq] at e
        obtain rfl := owner_inj e.1
        exact hsim.pre0 q hp o' ho'
      · intro q' e'
        obtain rfl := owner_inj e'
        simp [Function.update_self, pnext, Next.cursor]
  | @src i k R pos rest plan =>
    obtain ⟨ret, c', n, S, Rs, S', walk, hR, ag⟩ := rest
    cases Rs with
    | nil =>
      obtain ⟨rfl, rfl, rfl⟩ := walk_nil walk
      have hR0 : R = [] := by rw [← hR]; rfl
      subst hR0
      obtain ⟨frun, freads, fwrites, fnext⟩ := finished_step c' q sw.mem hsim.ranks
      rw [wholeIssue_nil] at plan
      obtain ⟨y, tl, hL, hm, htl⟩ := head_match plan
      cases htl
      have hy := exit_match hm
      subst hy
      obtain ⟨hget, -⟩ := drop_head hL
      have wnext : ((wholeL wq c bank roundCount count reach w).program (Delivered.owner q)).next (.src (finished c')) sw.mem =
          .emitGroup (HostReturnGrid.ctaExit q) [] (fun _ => .done) := by
        rw [w_owner]; exact cta_finish fnext
      have pnext : ((projL wq c bank roundCount count reach w).program (Delivered.owner q)).next i sp.mem =
          .emitGroup (HostReturnGrid.ctaExit q) [] (fun _ => i + 1) := by rw [p_next_owner, hget]
      have hseg : ((wholeL wq c bank roundCount count reach w).program (Delivered.owner q)).segment (.src (finished c')) =
          (agentProgram (WholeLaunch.args q)).segment (finished c') := by rw [w_owner]; rfl
      refine ⟨sw.mem, by rw [hseg]; exact frun, hag, ?_, ?_⟩
      · intro p hp'; rw [hseg, freads, fwrites] at hp'; simp at hp'
      · refine sim_calm hsim ⟨forall₂_snoc hsim.mach.hist (by exact rfl), hsim.mach.pend⟩ rfl rfl rfl
          (fun _ _ => rfl) hpc rfl ?_ ?_ ?_ ?_ rfl rfl
          ⟨rfl, Or.inl ⟨by rw [hseg, freads] <;> rfl, by rw [hseg, fwrites] <;> rfl⟩⟩ rfl
          (firstOf_empty (by rw [hseg, freads]) (by rw [hseg, fwrites]))
        · intro q' e'
          obtain rfl := owner_inj e'
          refine ⟨by simp [Function.update_self, pnext, Next.cursor], ?_⟩
          rw [hp]; intro h; injection h with h; injection h with h; omega
        · intro q' e'
          obtain rfl := owner_inj e'
          simp only [Function.update_self, wnext, pnext, Next.cursor]
          exact .exitFire hL
        · intro d e'; exact absurd e' (HostReturnGrid.hostActor_ne_owner d q)
        · intro h _; exact absurd h (route_owner_ne q)
    | cons e es =>
      cases n with
      | zero => simp [walkTo] at walk
      | succ m =>
        obtain ⟨k', τ', s', run, reads, writes, next, ret', walk', ag', cell, ranks', loc⟩ :=
          free_run ret hsim.ranks walk ag
        have hR0 : R = e.emission (Delivered.owner q) :: es.map (·.emission (Delivered.owner q)) := hR.symm
        subst hR0
        have plan0 := plan
        rw [wholeIssue_cons] at plan
        obtain ⟨y, tl, hL, hm, -⟩ := head_match plan
        obtain ⟨hget, -⟩ := drop_head hL
        have wnext : ((wholeL wq c bank roundCount count reach w).program (Delivered.owner q)).next (.src k) sw.mem =
            .emitGroup (e.emission (agentOf q)) []
              (if wq && fenceRelease (e.emission (agentOf q)) then fun _ => .quiet k' else fun _ => .src k') := by
          rw [w_owner]; exact cta_emit next
        have pnext : ((projL wq c bank roundCount count reach w).program (Delivered.owner q)).next i sp.mem =
            .emitGroup y [] (fun _ => i + 1) := by rw [p_next_owner, hget]
        have hseg : ((wholeL wq c bank roundCount count reach w).program (Delivered.owner q)).segment (.src k) =
            (agentProgram (WholeLaunch.args q)).segment k := by rw [w_owner]; rfl
        refine ⟨τ', by rw [hseg]; exact run, hag, ?_, ?_⟩
        · intro p hp'; rw [hseg, reads, writes] at hp'; simp at hp'
        · refine sim_calm hsim ⟨forall₂_snoc hsim.mach.hist (by exact rfl), hsim.mach.pend⟩ ranks' cell rfl
            (fun q' ne => loc _ ne) hpc rfl ?_ ?_ ?_ ?_ rfl rfl
            ⟨rfl, Or.inl ⟨by rw [hseg, reads] <;> rfl, by rw [hseg, writes] <;> rfl⟩⟩ rfl
            (firstOf_empty (by rw [hseg, reads]) (by rw [hseg, writes]))
          · intro q' e'
            obtain rfl := owner_inj e'
            refine ⟨by simp [Function.update_self, pnext, Next.cursor], ?_⟩
            rw [hp]; intro h; injection h with h; injection h with h; omega
          · intro q' e'
            obtain rfl := owner_inj e'
            simp only [Function.update_self, wnext, pnext, Next.cursor]
            exact .fire ⟨ret', c', m, s', es, S', walk', rfl, ag'⟩ plan0 hget hm
          · intro d e'; exact absurd e' (HostReturnGrid.hostActor_ne_owner d q)
          · intro h _; exact absurd h (route_owner_ne q)
  | @quiet i k R pos rest plan =>
    obtain ⟨y, tl, hL, hm, -⟩ := head_match plan
    obtain ⟨hget, -⟩ := drop_head hL
    have hidle := cta_idle c q sw.mem k (wq := wq)
    have wnext : ((wholeL wq c bank roundCount count reach w).program (Delivered.owner q)).next (.quiet k) sw.mem =
        .emitGroup (WholeLaunch.quietWait c q) [] (fun _ => .src k) := by
      rw [w_owner]; exact cta_quiet c q k sw.mem
    have pnext : ((projL wq c bank roundCount count reach w).program (Delivered.owner q)).next i sp.mem =
        .emitGroup y [] (fun _ => i + 1) := by rw [p_next_owner, hget]
    have hseg : ((wholeL wq c bank roundCount count reach w).program (Delivered.owner q)).segment (.quiet k) =
        (WholeLaunch.ctaProgram c q wq).segment (.quiet k) := by rw [w_owner]
    refine ⟨sw.mem, by rw [hseg]; exact hidle.1, hag, ?_, ?_⟩
    · intro p hp'; rw [hseg, hidle.2.1, hidle.2.2.1] at hp'; simp at hp'
    · refine sim_calm hsim ⟨forall₂_snoc hsim.mach.hist (by exact rfl), hsim.mach.pend⟩ rfl rfl rfl
        (fun _ _ => rfl) hpc rfl ?_ ?_ ?_ ?_ rfl rfl
        ⟨rfl, Or.inl ⟨by rw [hseg, hidle.2.1] <;> rfl, by rw [hseg, hidle.2.2.1] <;> rfl⟩⟩ rfl
        (firstOf_empty (by rw [hseg, hidle.2.1]) (by rw [hseg, hidle.2.2.1]))
      · intro q' e'
        obtain rfl := owner_inj e'
        refine ⟨by simp [Function.update_self, pnext, Next.cursor], ?_⟩
        rw [hp]; intro h; injection h with h; injection h with h; omega
      · intro q' e'
        obtain rfl := owner_inj e'
        simp only [Function.update_self, wnext, pnext, Next.cursor]
        exact .quietFire rest plan hget hm
      · intro d e'; exact absurd e' (HostReturnGrid.hostActor_ne_owner d q)
      · intro h _; exact absurd h (route_owner_ne q)
  | @done i pos plan =>
    have hget : (projCode wq c bank roundCount count q)[i]? = none := by
      have h := congrArg List.head? plan
      rw [List.head?_drop] at h; exact h
    have hidle := cta_idle c q sw.mem (finished c) (wq := wq)
    have wnext : ((wholeL wq c bank roundCount count reach w).program (Delivered.owner q)).next .done sw.mem = .finish := by
      rw [w_owner]; exact cta_done c q sw.mem
    have pnext : ((projL wq c bank roundCount count reach w).program (Delivered.owner q)).next i sp.mem = .finish := by
      rw [p_next_owner, hget]
    have hseg : ((wholeL wq c bank roundCount count reach w).program (Delivered.owner q)).segment .done =
        (WholeLaunch.ctaProgram c q wq).segment .done := by rw [w_owner]
    refine ⟨sw.mem, by rw [hseg]; exact hidle.2.2.2.1, hag, ?_, ?_⟩
    · intro p hp'; rw [hseg, hidle.2.2.2.2.1, hidle.2.2.2.2.2] at hp'; simp at hp'
    · refine sim_calm hsim ⟨forall₂_snoc hsim.mach.hist (by exact rfl), hsim.mach.pend⟩ rfl rfl rfl
        (fun _ _ => rfl) hpc rfl ?_ ?_ ?_ ?_ rfl rfl
        ⟨rfl, Or.inl ⟨by rw [hseg, hidle.2.2.2.2.1] <;> rfl, by rw [hseg, hidle.2.2.2.2.2] <;> rfl⟩⟩ rfl
        (firstOf_empty (by rw [hseg, hidle.2.2.2.2.1]) (by rw [hseg, hidle.2.2.2.2.2]))
      · intro q' e'
        obtain rfl := owner_inj e'
        refine ⟨by simp [Function.update_self, pnext, Next.cursor], ?_⟩
        rw [hp]; intro h; injection h with h; injection h with h; omega
      · intro q' e'
        obtain rfl := owner_inj e'
        simp only [Function.update_self, wnext, pnext, Next.cursor]
        exact .fin
      · intro d e'; exact absurd e' (HostReturnGrid.hostActor_ne_owner d q)
      · intro h _; exact absurd h (route_owner_ne q)


private theorem host_seg_facts' (p : GridCompleted.Params) (d : Fin p.W) (n : Nat) :
    (∀ τ, (((HostReturnGrid.launch p reach w).program (HostReturnGrid.hostActor d)).segment n).run τ = some τ) ∧
    (((HostReturnGrid.launch p reach w).program (HostReturnGrid.hostActor d)).segment n).agent =
      HostReturnGrid.hostActor d ∧
    (∀ τ τ', (((HostReturnGrid.launch p reach w).program (HostReturnGrid.hostActor d)).segment n).reads τ =
      (((HostReturnGrid.launch p reach w).program (HostReturnGrid.hostActor d)).segment n).reads τ') ∧
    (∀ τ, (((HostReturnGrid.launch p reach w).program (HostReturnGrid.hostActor d)).segment n).writes τ = ∅) := by
  simp only [HostReturnGrid.launch, HostReturnGrid.hostRank_hostActor]
  by_cases h : n = 1 <;> simp [h, HostReturnGrid.hostReadSegment]

theorem host_seg_facts (d : Fin 2) (n : Nat) :
    (∀ τ, (((projL wq c bank roundCount count reach w).program (HostReturnGrid.hostActor d)).segment n).run τ = some τ) ∧
    (((projL wq c bank roundCount count reach w).program (HostReturnGrid.hostActor d)).segment n).agent =
      HostReturnGrid.hostActor d ∧
    (∀ τ τ', (((projL wq c bank roundCount count reach w).program (HostReturnGrid.hostActor d)).segment n).reads τ =
      (((projL wq c bank roundCount count reach w).program (HostReturnGrid.hostActor d)).segment n).reads τ') ∧
    (∀ τ, (((projL wq c bank roundCount count reach w).program (HostReturnGrid.hostActor d)).segment n).writes τ = ∅) :=
  host_seg_facts' (projQ wq c bank roundCount count) d n

theorem symm_eq : (wholeL wq c bank roundCount count reach w).symm = (projL wq c bank roundCount count reach w).symm := rfl

/-- **A host segment on both launches.** Both run the same read-only segment. -/
theorem host_seg_case {sw : Config WholeLaunch.PC} {sp : Config Nat} (hsim : Sim wq c bank roundCount count σ sw sp)
    {d : Fin 2} {n : Nat} (hp : sp.pc (HostReturnGrid.hostActor d) = some (.ready n)) :
    (((wholeL wq c bank roundCount count reach w).program (HostReturnGrid.hostActor d)).segment (.host n)).run sw.mem =
      some sw.mem ∧
    (((projL wq c bank roundCount count reach w).program (HostReturnGrid.hostActor d)).segment n).run sp.mem =
      some sp.mem ∧
    (((wholeL wq c bank roundCount count reach w).program (HostReturnGrid.hostActor d)).segment (.host n)).agent =
      HostReturnGrid.hostActor d ∧
    (((projL wq c bank roundCount count reach w).program (HostReturnGrid.hostActor d)).segment n).agent =
      HostReturnGrid.hostActor d ∧
    ((∀ p, p ∈ (((wholeL wq c bank roundCount count reach w).program (HostReturnGrid.hostActor d)).segment (.host n)).reads sw.mem ∪
          (((wholeL wq c bank roundCount count reach w).program (HostReturnGrid.hostActor d)).segment (.host n)).writes sw.mem →
        AccessibleAt (wholeL wq c bank roundCount count reach w).symm (HostReturnGrid.hostActor d) p ∧ ¬ InFlight sw.trace p) ↔
      (∀ p, p ∈ (((projL wq c bank roundCount count reach w).program (HostReturnGrid.hostActor d)).segment n).reads sp.mem ∪
          (((projL wq c bank roundCount count reach w).program (HostReturnGrid.hostActor d)).segment n).writes sp.mem →
        AccessibleAt (projL wq c bank roundCount count reach w).symm (HostReturnGrid.hostActor d) p ∧ ¬ InFlight sp.trace p)) ∧
    Sim wq c bank roundCount count σ (segNext (wholeL wq c bank roundCount count reach w) sw (HostReturnGrid.hostActor d) (.host n) sw.mem)
      (segNext (projL wq c bank roundCount count reach w) sp (HostReturnGrid.hostActor d) n sp.mem) := by
  obtain ⟨hrun, hag, hreads, hwrites⟩ := host_seg_facts (wq := wq) (c := c) (bank := bank) (roundCount := roundCount)
    (count := count) (reach := reach) (w := w) d n
  have hseg := host_seg (wq := wq) (c := c) (bank := bank) (roundCount := roundCount) (count := count) (reach := reach) (w := w) d n
  refine ⟨by rw [hseg]; exact hrun _, hrun _, by rw [hseg]; exact hag, hag, ?_, ?_⟩
  · rw [hseg, hreads sw.mem sp.mem, hwrites, hwrites, symm_eq]
    simp only [hsim.mach.inFlight]
  · have hnext := host_next (wq := wq) (c := c) (bank := bank) (roundCount := roundCount) (count := count) (reach := reach)
      (w := w) d n sw.mem sp.mem
    refine sim_calm (a := HostReturnGrid.hostActor d) hsim ⟨forall₂_snoc hsim.mach.hist (by exact rfl), hsim.mach.pend⟩
      rfl rfl rfl (fun _ _ => rfl) (fun b ne => ⟨Function.update_of_ne ne _ _, Function.update_of_ne ne _ _⟩) rfl
      ?_ ?_ ?_ ?_ rfl rfl ⟨rfl, Or.inl ⟨by rw [hseg, hreads sw.mem sp.mem], by rw [hseg, hwrites, hwrites]⟩⟩ rfl
      (fun q _ _ e => absurd (Occurrence.segment.inj e).1 (HostReturnGrid.hostActor_ne_owner d q))
    · intro q e; exact absurd e.symm (HostReturnGrid.hostActor_ne_owner d q)
    · intro q e; exact absurd e.symm (HostReturnGrid.hostActor_ne_owner d q)
    · intro d' e
      obtain rfl := hostActor_inj e
      simp only [Function.update_self, hnext.1, hnext.2]
      cases he : (HostReturnGrid.hostCode 2 d')[n]? with
      | none => exact .fin
      | some x => exact .waiting n x he
    · intro _ h; exact absurd h (rank_host_ne d)

variable (wq c bank roundCount count) in
/-- Both directions of a fired group of one at matching waiting positions of agent `a`. -/
def FireBoth (σ : DistState) (reach : ShmemReach) (w : CellWrites) (sw : Config WholeLaunch.PC) (sp : Config Nat)
    (a : Agent) (x y : Emission) (kw : List (Option MemCell) → WholeLaunch.PC) (kp : List (Option MemCell) → Nat) : Prop :=
  (∀ fw vs, (∀ z ∈ [x], z.actor.within a) → FireGroup (wholeL wq c bank roundCount count reach w) a sw.toMachine [x] fw vs →
    ∃ fp, (∀ z ∈ [y], z.actor.within a) ∧ FireGroup (projL wq c bank roundCount count reach w) a sp.toMachine [y] fp vs ∧
      Sim wq c bank roundCount count σ { fw with pc := Function.update sw.pc a (some (.ready (kw vs))) }
        { fp with pc := Function.update sp.pc a (some (.ready (kp vs))) }) ∧
  (∀ fp vs, (∀ z ∈ [y], z.actor.within a) → FireGroup (projL wq c bank roundCount count reach w) a sp.toMachine [y] fp vs →
    ∃ fw, (∀ z ∈ [x], z.actor.within a) ∧ FireGroup (wholeL wq c bank roundCount count reach w) a sw.toMachine [x] fw vs ∧
      Sim wq c bank roundCount count σ { fw with pc := Function.update sw.pc a (some (.ready (kw vs))) }
        { fp with pc := Function.update sp.pc a (some (.ready (kp vs))) })

/-- **A fired group of one on both launches**, from the facts about the agent's event. -/
theorem fire_generic (adm : Admissible c bank roundCount count σ w) {sw : Config WholeLaunch.PC} {sp : Config Nat}
    (hsim : Sim wq c bank roundCount count σ sw sp) {a : Agent} {x y : Emission}
    {kw : List (Option MemCell) → WholeLaunch.PC} {kp : List (Option MemCell) → Nat}
    (hp : sp.pc a = some (.waiting y [] kp))
    (hxy : x = y ∨ (x.event = y.event ∧ x.data = y.data ∧ x.event.accesses = [] ∧
      ∃ cn cmp n m, x.event = .wait cn cmp n m))
    (hq : x = y ∨ (x.actor.rankOf = y.actor.rankOf ∧ ∃ d cmp n o, x.event = .wait (.delivered d) cmp n (.shmem o)))
    (hown : x.actor.within a ↔ y.actor.within a)
    (hag : ∀ z ∈ fireAddrs y, sw.mem.cell z = sp.mem.cell z)
    (hwr : ∀ z ∈ writeAddrs y, Signal z)
    (hini : ∀ t, y.event = .initiate t → y.actor = a)
    (hnot0 : ∀ vs, kp vs ≠ 0)
    (hcta : ∀ q : Route 2, Delivered.owner q = a → ∀ vs τ', DistState.SameLocal (agentOf q) sw.mem τ' →
      CtaRel wq c bank roundCount count σ q τ' (some (.ready (kw vs))) (some (.ready (kp vs))))
    (hhost : ∀ d : Fin 2, HostReturnGrid.hostActor d = a → ∀ vs, HostRel d (some (.ready (kw vs))) (some (.ready (kp vs))))
    (hcls : GridCompleted.Params.agentRoute 2 a = none → HostReturnGrid.hostRank 2 a = none → False) :
    FireBoth wq c bank roundCount count σ reach w sw sp a x y kw kp := by
  have hev : x.event = y.event := by
    rcases hxy with rfl | ⟨e, -⟩
    · rfl
    · exact e
  have h1 : fireAddrs x = fireAddrs y := by unfold fireAddrs; rw [hev]
  have haddr : fireAddrs x = fireAddrs y ∧ writeAddrs x = writeAddrs y := by
    refine ⟨h1, ?_⟩
    unfold writeAddrs; rw [hev, h1]
  have hmatch : HistMatch c bank count (.issued a x) (.issued a y) := by
    refine ⟨rfl, ?_⟩
    rcases hq with rfl | ⟨rk, d, cmp, n, o, wt⟩
    · exact Or.inl rfl
    · rcases hxy with rfl | ⟨e, dd, -, -⟩
      · exact Or.inl rfl
      · exact Or.inr ⟨e, dd, rk, d, cmp, n, o, wt⟩
  have build : ∀ (fw fp : Machine) vs, MachMatch fw fp → Upd (· ∈ writeAddrs y) sw.mem fw.mem sp.mem fp.mem →
      Calm sw.mem fw.mem →
      (fp.pending = sp.pending ∨ ∃ t o, y.event = .initiate t ∧ o.owner = y.actor ∧ fp.pending = o :: sp.pending) →
      fw.history = sw.history ++ [.issued a x] → fp.history = sp.history ++ [.issued a y] →
      Sim wq c bank roundCount count σ { fw with pc := Function.update sw.pc a (some (.ready (kw vs))) }
          { fp with pc := Function.update sp.pc a (some (.ready (kp vs))) } := by
    intro fw fp vs mm upd calm pend hhw hhp
    have hA : ∀ z, z ∈ writeAddrs y → ∀ q, z ∉ stageCells c bank count q ∧ ¬ Input q z :=
      fun z hz q => ⟨signal_not_stage (hwr z hz) q, signal_not_input (hwr z hz) q⟩
    have hU : ∀ q : Route 2, sp.pc (Delivered.owner q) = some (.ready 0) →
        Function.update sp.pc a (some (.ready (kp vs))) (Delivered.owner q) = some (.ready 0) := by
      intro q h
      by_cases e : Delivered.owner q = a
      · rw [e, hp] at h; cases h
      · rw [Function.update_of_ne e]; exact h
    obtain ⟨hsame, hstaged, hinput⟩ := upd_parts hsim upd hA hU
    have pc_a : ∀ q : Route 2, Delivered.owner q = a →
        Function.update sp.pc a (some (.ready (kp vs))) (Delivered.owner q) ≠ some (.ready 0) := by
      intro q e
      rw [e, Function.update_self]
      simp only [ne_eq, Option.some.injEq, Cursor.ready.injEq]
      exact hnot0 vs
    refine sim_agent (a := a) hsim mm (calm.1.trans hsim.ranks) hsame hstaged
      (fun q _ y hy => hinput q y hy) (fun q _ => calm.2 _) ?_ ?_ ?_ ?_ ?_ hhw hhp hmatch rfl
      (by intro _ _ _ e; cases e) (fun q e => pc_a q e)
    · intro b hb; exact ⟨Function.update_of_ne hb _ _, Function.update_of_ne hb _ _⟩
    · intro o ho q e
      change o ∈ fp.pending at ho
      change Function.update sp.pc a (some (.ready (kp vs))) (Delivered.owner q) ≠ _
      by_cases ea : Delivered.owner q = a
      · exact pc_a q ea
      · rw [Function.update_of_ne ea]
        rcases pend with pend | ⟨t, o', ht, ho', pend⟩
        · rw [pend] at ho; exact hsim.started o ho q e
        · rw [pend] at ho
          rcases List.mem_cons.mp ho with rfl | ho
          · exact absurd (e.symm.trans (ho'.trans (hini t ht))) ea
          · exact hsim.started o ho q e
    · intro q e
      subst e
      simp only [Function.update_self]
      exact hcta q rfl vs fw.mem (calm.2 _)
    · intro d e
      subst e
      simp only [Function.update_self]
      exact hhost d rfl vs
    · intro h₁ h₂; exact absurd (hcls h₁ h₂) id
  constructor
  · intro fw vs own g
    obtain ⟨fp, g', mm, upd⟩ := group_sim (l₁ := wholeL wq c bank roundCount count reach w)
      (l₂ := projL wq c bank roundCount count reach w) rfl init_eq rfl hsim.mach hxy
      (fun z hz => hag z (by rw [← haddr.1]; exact hz)) g
    refine ⟨fp, fun z hz => ?_, g', build fw fp vs mm (by rw [← haddr.2]; exact upd) (group_calm adm.keeps g)
      (group_pending g') (group_hist g) (group_hist g')⟩
    simp only [List.mem_singleton] at hz
    subst hz
    exact hown.mp (own x (List.mem_singleton_self x))
  · intro fp vs own g
    have hyx : y = x ∨ (y.event = x.event ∧ y.data = x.data ∧ y.event.accesses = [] ∧
        ∃ cn cmp n m, y.event = .wait cn cmp n m) := by
      rcases hxy with rfl | ⟨e, d, acc, cn, cmp, n, m, wt⟩
      · exact Or.inl rfl
      · exact Or.inr ⟨e.symm, d.symm, e ▸ acc, cn, cmp, n, m, e ▸ wt⟩
    obtain ⟨fw, g', mm, upd⟩ := group_sim (l₁ := projL wq c bank roundCount count reach w)
      (l₂ := wholeL wq c bank roundCount count reach w) rfl init_eq.symm rfl hsim.mach.symm hyx
      (fun z hz => (hag z hz).symm) g
    refine ⟨fw, fun z hz => ?_, g', build fw fp vs mm.symm upd.symm (group_calm adm.keeps g') (group_pending g)
      (group_hist g') (group_hist g)⟩
    simp only [List.mem_singleton] at hz
    subst hz
    exact hown.mpr (own y (List.mem_singleton_self y))

theorem cta_fire_facts (adm : Admissible c bank roundCount count σ w) {sw : Config WholeLaunch.PC} {sp : Config Nat}
    (hsim : Sim wq c bank roundCount count σ sw sp) {q : Route 2} {i : Nat} {x y : Emission}
    {kp : List (Option MemCell) → Nat}
    (hp : sp.pc (Delivered.owner q) = some (.waiting y [] kp))
    (hy : (projCode wq c bank roundCount count q)[i]? = some y) (hm : EmMatch wq c bank roundCount count q x y) :
    (x.actor.within (Delivered.owner q) ↔ y.actor.within (Delivered.owner q)) ∧
    (∀ z ∈ fireAddrs y, sw.mem.cell z = sp.mem.cell z) ∧ (∀ z ∈ writeAddrs y, Signal z) ∧
    (∀ t, y.event = .initiate t → y.actor = Delivered.owner q) := by
  have hyp : y ∈ HostReturnGrid.plan (projQ wq c bank roundCount count) (Delivered.owner q) := by
    rw [plan_owner_eq]; exact List.mem_of_getElem? hy
  refine ⟨?_, ?_, (plan_cells hyp).1, ?_⟩
  · rcases hm with rfl | ⟨rfl, rfl⟩
    · exact Iff.rfl
    · exact iff_of_true (quiet_within (wq := wq) (bank := bank) (roundCount := roundCount) (count := count) q).1
        (quiet_within (wq := wq) (bank := bank) (roundCount := roundCount) (count := count) q).2
  · intro z hz
    rcases (plan_cells hyp).2 z hz with hs | ⟨q', t, e, -, hz'⟩
    · exact hsim.same z (fun q'' _ => signal_not_stage hs q'')
    · obtain rfl := owner_inj e
      refine hsim.same z (fun q'' h'' => ?_)
      by_cases e'' : q'' = q
      · subst e''; rw [hp] at h''; cases h''
      · exact stageCells_disjoint c bank roundCount count adm.fits (Ne.symm e'') hz'
  · intro t ht
    obtain ⟨q', e, ha, -⟩ := plan_initiate hyp ht
    rw [ha, ← e]

theorem host_fire_facts {sw : Config WholeLaunch.PC} {sp : Config Nat}
    (hsim : Sim wq c bank roundCount count σ sw sp) {d : Fin 2} {n : Nat} {y : Emission}
    (he : (HostReturnGrid.hostCode 2 d)[n]? = some y) :
    (∀ z ∈ fireAddrs y, sw.mem.cell z = sp.mem.cell z) ∧ (∀ z ∈ writeAddrs y, Signal z) ∧
    (∀ t, y.event = .initiate t → False) := by
  have hyp : y ∈ HostReturnGrid.plan (projQ wq c bank roundCount count) (HostReturnGrid.hostActor d) := by
    rw [plan_host_eq]; exact List.mem_of_getElem? he
  refine ⟨fun z hz => ?_, (plan_cells hyp).1, fun t ht => ?_⟩
  · rcases (plan_cells hyp).2 z hz with hs | ⟨q', t, e, -, -⟩
    · exact hsim.same z (fun q'' _ => signal_not_stage hs q'')
    · exact absurd e (HostReturnGrid.hostActor_ne_owner d q')
  · obtain ⟨q', e, -, -⟩ := plan_initiate hyp ht
    exact HostReturnGrid.hostActor_ne_owner d q' e

/-- **A CTA's fired group on both launches.** -/
theorem cta_fire (adm : Admissible c bank roundCount count σ w) {sw : Config WholeLaunch.PC} {sp : Config Nat}
    (hsim : Sim wq c bank roundCount count σ sw sp) {q : Route 2} {x y : Emission}
    {kw : List (Option MemCell) → WholeLaunch.PC} {kp : List (Option MemCell) → Nat}
    (hw : sw.pc (Delivered.owner q) = some (.waiting x [] kw)) (hp : sp.pc (Delivered.owner q) = some (.waiting y [] kp)) :
    FireBoth wq c bank roundCount count σ reach w sw sp (Delivered.owner q) x y kw kp := by
  have hc := hsim.cta q
  rw [hw, hp] at hc
  cases hc with
  | fire rest plan hy hm =>
    obtain ⟨hown, hag, hwr, hini⟩ := cta_fire_facts adm hsim hp hy hm
    refine fire_generic adm hsim hp hm.events hm.strong hown hag hwr hini (fun _ => Nat.succ_ne_zero _) ?_ ?_
      (fun h _ => route_owner_ne q h)
    · intro q' e vs τ' hl
      obtain rfl := owner_inj e
      rw [wholeIssue_cons] at plan
      obtain ⟨y', tl, hL, -, htl⟩ := head_match plan
      obtain ⟨-, hdrop⟩ := drop_head hL
      rw [← hdrop] at htl
      split
      · next hf =>
        rw [if_pos hf, List.singleton_append] at htl
        exact .quiet (Nat.succ_pos _) (rest.move hl) htl
      · next hf =>
        rw [if_neg hf, List.nil_append] at htl
        exact .src (Nat.succ_pos _) (rest.move hl) htl
    · intro d e; exact absurd e (HostReturnGrid.hostActor_ne_owner d q)
  | quietFire rest plan hy hm =>
    obtain ⟨hown, hag, hwr, hini⟩ := cta_fire_facts adm hsim hp hy hm
    refine fire_generic adm hsim hp hm.events hm.strong hown hag hwr hini (fun _ => Nat.succ_ne_zero _) ?_ ?_
      (fun h _ => route_owner_ne q h)
    · intro q' e vs τ' hl
      obtain rfl := owner_inj e
      obtain ⟨y', tl, hL, -, htl⟩ := head_match plan
      obtain ⟨-, hdrop⟩ := drop_head hL
      rw [← hdrop] at htl
      exact .src (Nat.succ_pos _) (rest.move hl) htl
    · intro d e; exact absurd e (HostReturnGrid.hostActor_ne_owner d q)
  | exitFire plan =>
    obtain ⟨hy, hdrop⟩ := drop_head plan
    obtain ⟨hown, hag, hwr, hini⟩ := cta_fire_facts adm hsim hp hy (Or.inl rfl)
    refine fire_generic adm hsim hp (Or.inl rfl) (Or.inl rfl) hown hag hwr hini (fun _ => Nat.succ_ne_zero _) ?_ ?_
      (fun h _ => route_owner_ne q h)
    · intro q' e vs τ' hl
      obtain rfl := owner_inj e
      exact .done (Nat.succ_pos _) hdrop
    · intro d e; exact absurd e (HostReturnGrid.hostActor_ne_owner d q)

/-- **A host actor's fired group on both launches.** -/
theorem host_fire (adm : Admissible c bank roundCount count σ w) {sw : Config WholeLaunch.PC} {sp : Config Nat}
    (hsim : Sim wq c bank roundCount count σ sw sp) {d : Fin 2} {x y : Emission}
    {kw : List (Option MemCell) → WholeLaunch.PC} {kp : List (Option MemCell) → Nat}
    (hw : sw.pc (HostReturnGrid.hostActor d) = some (.waiting x [] kw))
    (hp : sp.pc (HostReturnGrid.hostActor d) = some (.waiting y [] kp)) :
    FireBoth wq c bank roundCount count σ reach w sw sp (HostReturnGrid.hostActor d) x y kw kp := by
  obtain ⟨n, -, he, rfl, hp'⟩ := (hsim.host d).waiting_p hw
  rw [hp'] at hp
  cases hp
  obtain ⟨hag, hwr, hini⟩ := host_fire_facts hsim he
  refine fire_generic adm hsim hp' (Or.inl rfl) (Or.inl rfl) Iff.rfl hag hwr (fun t ht => (hini t ht).elim)
    (fun _ => Nat.succ_ne_zero _) ?_ ?_ ?_
  · intro q e; exact absurd e.symm (HostReturnGrid.hostActor_ne_owner d q)
  · intro d' e vs; obtain rfl := hostActor_inj e; exact .ready (n + 1)
  · intro _ h; exact rank_host_ne d h

/-- **A delivery on both launches.** The same pending transfer is deliverable on both, and
the deliveries keep the relation. -/
theorem deliver_case (adm : Admissible c bank roundCount count σ w) {sw : Config WholeLaunch.PC} {sp : Config Nat}
    (hsim : Sim wq c bank roundCount count σ sw sp) {init : DistState} {cs : Schedule}
    (reachP : Run (projL wq c bank roundCount count reach w) ((projL wq c bank roundCount count reach w).initial init) cs sp)
    {pre post : List Outstanding} {o : Outstanding} {b : Bump} {old : Nat}
    (hpend : sp.pending = pre ++ o :: post) (bound : o.transfer.completion = some b) :
    ((b.op = .add → sw.count? (wholeL wq c bank roundCount count reach w).initialCount b.counter = some old) ↔
      (b.op = .add → sp.count? (projL wq c bank roundCount count reach w).initialCount b.counter = some old)) ∧
    ((∀ prior ∈ pre ++ post, ¬ FencedBefore sw.toMachine prior o) ↔
      (∀ prior ∈ pre ++ post, ¬ FencedBefore sp.toMachine prior o)) ∧
    Sim wq c bank roundCount count σ
      { sw with
        mem := deliverMemory (wholeL wq c bank roundCount count reach w).cells sw.toMachine o b old
        pending := pre ++ post
        history := sw.history ++ [.delivered o.owner o.transfer o.start] }
      { sp with
        mem := deliverMemory (projL wq c bank roundCount count reach w).cells sp.toMachine o b old
        pending := pre ++ post
        history := sp.history ++ [.delivered o.owner o.transfer o.start] } := by
  have ho : o ∈ sp.pending := by rw [hpend]; simp
  obtain ⟨q, hown, htx, -⟩ := proj_pending reachP ho
  obtain ⟨-, hcomp⟩ := tx_facts htx
  rw [hcomp] at bound
  have hb : b = ⟨.delivered (Delivered.owner q), .add, 1, .shmem .release⟩ := (Option.some.inj bound).symm
  have hcnt : sw.count? (wholeL wq c bank roundCount count reach w).initialCount b.counter =
      sp.count? (projL wq c bank roundCount count reach w).initialCount b.counter := by
    rw [init_eq]; exact count_congr hsim.mach.trace _ (fun p h => by rw [hb] at h; cases h)
  refine ⟨by rw [hcnt], by simp only [hsim.mach.fencedBefore], ?_⟩
  have hsrc : o.values = none → ∀ y ∈ o.transfer.src, sw.mem.cell y = sp.mem.cell y := by
    intro _ y hy
    have hst : y ∈ stageCells c bank count q := by
      apply src_stage
      rcases htx with h | ⟨hc, h⟩
      · rw [h] at hy; exact Or.inl hy
      · rw [h] at hy; exact Or.inr ⟨hc, hy⟩
    refine hsim.same y (fun q' h' => ?_)
    by_cases e : q' = q
    · subst e; exact absurd h' (hsim.started o ho q' hown)
    · exact stageCells_disjoint c bank roundCount count adm.fits (Ne.symm e) hst
  have upd := deliver_sim w o b old hsrc
  have hA : ∀ y, (y ∈ o.transfer.dst ∨ b.counter = .word y) →
      ∀ q', y ∉ stageCells c bank count q' ∧ ¬ Input q' y := by
    intro y hy q'
    rcases hy with hy | hy
    · have hd : y ∈ ((projQ wq c bank roundCount count).dataTx q).dst ∨
          y ∈ ((projQ wq c bank roundCount count).headerTx q).dst := by
        rcases htx with h | ⟨-, h⟩ <;> rw [h] at hy
        · exact Or.inl hy
        · exact Or.inr hy
      refine ⟨fun hs => ?_, dst_not_input hd⟩
      have apart := stageCells_apart c bank roundCount count adm.fits hs q
      rcases hd with hd | hd
      · exact apart.1 hd
      · exact apart.2.1 hd
    · rw [hb] at hy; cases hy
  have calmw := deliver_calm adm.keeps sw.toMachine o b old
  obtain ⟨hsame, hstaged, hinput⟩ := upd_parts (pp := sp.pc) hsim upd hA (fun _ h => h)
  refine sim_still hsim ⟨forall₂_snoc hsim.mach.hist (by exact ⟨rfl, rfl, rfl⟩), rfl⟩ (calmw.1.trans hsim.ranks)
    hsame hstaged hinput (fun q => calmw.2 _) rfl rfl ?_ ⟨_, _, _, rfl⟩ rfl rfl
  intro o' ho'
  rw [hpend]
  rcases List.mem_append.mp ho' with h | h
  · exact List.mem_append_left _ h
  · exact List.mem_append_right _ (List.mem_cons_of_mem _ h)

/-- **Forward step.** A step of the whole launch is matched by the same step of the
projection. -/
theorem step_fwd (adm : Admissible c bank roundCount count σ w) {sw sw' : Config WholeLaunch.PC} {sp : Config Nat}
    (hsim : Sim wq c bank roundCount count σ sw sp) {init : DistState} {cs : Schedule}
    (reachP : Run (projL wq c bank roundCount count reach w) ((projL wq c bank roundCount count reach w).initial init) cs sp)
    {ch : Choice} (st : step (wholeL wq c bank roundCount count reach w) sw ch sw') :
    ∃ sp', step (projL wq c bank roundCount count reach w) sp ch sp' ∧ Sim wq c bank roundCount count σ sw' sp' := by
  cases st with
  | @segment a pc seg mem atPC code owner access success =>
    subst code
    rcases agent_cases a with ⟨q, rfl⟩ | ⟨d, rfl⟩ | ⟨h₁, h₂⟩
    · obtain ⟨i, hp⟩ := (hsim.cta q).ready_p atPC
      obtain ⟨mem', run', -, -, sim⟩ := cta_seg adm hsim reachP atPC hp
      rw [success] at run'
      cases run'
      exact ⟨_, seg_step hp rfl (fun p hp' => by rw [p_seg_owner] at hp'; simp at hp') rfl, sim⟩
    · obtain ⟨n, rfl, hp⟩ := (hsim.host d).ready_p atPC
      obtain ⟨wrun, prun, -, pag, acc, sim⟩ := host_seg_case (reach := reach) (w := w) hsim hp
      rw [success] at wrun
      cases wrun
      exact ⟨_, seg_step hp pag (acc.mp access) prun, sim⟩
    · exact absurd atPC (by rw [(hsim.other _ h₁ h₂).1]; simp)
  | @fire a h t k final values atPC owned events =>
    rcases agent_cases a with ⟨q, rfl⟩ | ⟨d, rfl⟩ | ⟨h₁, h₂⟩
    · obtain ⟨rfl, y, kp, hp⟩ := (hsim.cta q).waiting_p atPC
      obtain ⟨fp, owned', g', sim⟩ := (cta_fire adm hsim atPC hp).1 final values owned events
      exact ⟨_, step.fire hp owned' g', sim⟩
    · obtain ⟨n, rfl, -, -, hp⟩ := (hsim.host d).waiting_p atPC
      obtain ⟨fp, owned', g', sim⟩ := (host_fire adm hsim atPC hp).1 final values owned events
      exact ⟨_, step.fire hp owned' g', sim⟩
    · exact absurd atPC (by rw [(hsim.other _ h₁ h₂).1]; simp)
  | @deliver pre post o b old outstanding bound counter ordered disjointSignal access free =>
    have hpend : sp.pending = pre ++ o :: post := hsim.mach.pend.symm.trans outstanding
    obtain ⟨hcnt, hord, sim⟩ := deliver_case adm hsim reachP hpend bound
    exact ⟨_, step.deliver hpend bound (hcnt.mp counter) (hord.mp ordered) disjointSignal access free, sim⟩

/-- **Backward step.** A step of the projection is matched by the same step of the whole
launch. -/
theorem step_bwd (adm : Admissible c bank roundCount count σ w) {sw : Config WholeLaunch.PC} {sp sp' : Config Nat}
    (hsim : Sim wq c bank roundCount count σ sw sp) {init : DistState} {cs : Schedule}
    (reachP : Run (projL wq c bank roundCount count reach w) ((projL wq c bank roundCount count reach w).initial init) cs sp)
    {ch : Choice} (st : step (projL wq c bank roundCount count reach w) sp ch sp') :
    ∃ sw', step (wholeL wq c bank roundCount count reach w) sw ch sw' ∧ Sim wq c bank roundCount count σ sw' sp' := by
  cases st with
  | @segment a pc seg mem atPC code owner access success =>
    subst code
    rcases agent_cases a with ⟨q, rfl⟩ | ⟨d, rfl⟩ | ⟨h₁, h₂⟩
    · obtain ⟨pcw, hw⟩ := (hsim.cta q).ready_w atPC
      obtain ⟨mem', run', ag', acc', sim⟩ := cta_seg adm hsim reachP hw atPC
      have : mem = sp.mem := by rw [p_seg_owner] at success; exact (Option.some.inj success).symm
      subst this
      exact ⟨_, seg_step hw ag' acc' run', sim⟩
    · have hw := (hsim.host d).ready_w atPC
      obtain ⟨wrun, prun, wag, -, acc, sim⟩ := host_seg_case (reach := reach) (w := w) hsim atPC
      rw [prun] at success
      cases success
      exact ⟨_, seg_step hw wag (acc.mpr access) wrun, sim⟩
    · exact absurd atPC (by rw [(hsim.other _ h₁ h₂).2]; simp)
  | @fire a h t k final values atPC owned events =>
    rcases agent_cases a with ⟨q, rfl⟩ | ⟨d, rfl⟩ | ⟨h₁, h₂⟩
    · obtain ⟨rfl, x, kw, hw⟩ := (hsim.cta q).waiting_w atPC
      obtain ⟨fw, owned', g', sim⟩ := (cta_fire adm hsim hw atPC).2 final values owned events
      exact ⟨_, step.fire hw owned' g', sim⟩
    · obtain ⟨n, rfl, -, -, hw⟩ := (hsim.host d).waiting_w atPC
      obtain ⟨fw, owned', g', sim⟩ := (host_fire adm hsim hw atPC).2 final values owned events
      exact ⟨_, step.fire hw owned' g', sim⟩
    · exact absurd atPC (by rw [(hsim.other _ h₁ h₂).2]; simp)
  | @deliver pre post o b old outstanding bound counter ordered disjointSignal access free =>
    obtain ⟨hcnt, hord, sim⟩ := deliver_case adm hsim reachP outstanding bound
    exact ⟨_, step.deliver (hsim.mach.pend.trans outstanding) bound (hcnt.mpr counter) (hord.mpr ordered)
      disjointSignal access free, sim⟩

end steps


/-! ### Runs -/

section runs
variable {σ : DistState} {reach : ShmemReach} {w : CellWrites}

theorem run_fwd (adm : Admissible c bank roundCount count σ w) {sw sw' : Config WholeLaunch.PC} {cs : Schedule}
    (run : Run (wholeL wq c bank roundCount count reach w) sw cs sw') :
    ∀ {sp : Config Nat} {cs₀ : Schedule}, Sim wq c bank roundCount count σ sw sp →
      Run (projL wq c bank roundCount count reach w)
        ((projL wq c bank roundCount count reach w).initial (stage c bank count σ)) cs₀ sp →
      ∃ sp', Run (projL wq c bank roundCount count reach w) sp cs sp' ∧ Sim wq c bank roundCount count σ sw' sp' := by
  induction run with
  | nil s => intro sp _ hsim _; exact ⟨sp, .nil sp, hsim⟩
  | cons st _ ih =>
    intro sp _ hsim reachP
    obtain ⟨sp₁, st', hsim₁⟩ := step_fwd adm hsim reachP st
    obtain ⟨sp', r, hsim'⟩ := ih hsim₁ (run_snoc reachP st')
    exact ⟨sp', .cons st' r, hsim'⟩

theorem run_bwd (adm : Admissible c bank roundCount count σ w) {sp sp' : Config Nat} {cs : Schedule}
    (run : Run (projL wq c bank roundCount count reach w) sp cs sp') :
    ∀ {sw : Config WholeLaunch.PC} {cs₀ : Schedule}, Sim wq c bank roundCount count σ sw sp →
      Run (projL wq c bank roundCount count reach w)
        ((projL wq c bank roundCount count reach w).initial (stage c bank count σ)) cs₀ sp →
      ∃ sw', Run (wholeL wq c bank roundCount count reach w) sw cs sw' ∧ Sim wq c bank roundCount count σ sw' sp' := by
  induction run with
  | nil s => intro sw _ hsim _; exact ⟨sw, .nil sw, hsim⟩
  | cons st _ ih =>
    intro sw _ hsim reachP
    obtain ⟨sw₁, st', hsim₁⟩ := step_bwd adm hsim reachP st
    obtain ⟨sw', r, hsim'⟩ := ih hsim₁ (run_snoc reachP st)
    exact ⟨sw', .cons st' r, hsim'⟩

theorem Sim.pc_none {sw : Config WholeLaunch.PC} {sp : Config Nat} (hsim : Sim wq c bank roundCount count σ sw sp)
    (a : Agent) : sw.pc a = none ↔ sp.pc a = none := by
  rcases agent_cases a with ⟨q, rfl⟩ | ⟨d, rfl⟩ | ⟨h₁, h₂⟩
  · exact (hsim.cta q).none_iff
  · exact (hsim.host d).none_iff
  · exact iff_of_true (hsim.other a h₁ h₂).1 (hsim.other a h₁ h₂).2

/-- Related configurations complete together. -/
theorem Sim.complete_iff {sw : Config WholeLaunch.PC} {sp : Config Nat} (hsim : Sim wq c bank roundCount count σ sw sp) :
    Complete sw ↔ Complete sp := by
  unfold Complete
  rw [hsim.mach.pend]
  simp only [hsim.pc_none]

/-- Once every CTA has staged, related configurations hold the same cells. -/
theorem Sim.cells_eq {sw : Config WholeLaunch.PC} {sp : Config Nat} (hsim : Sim wq c bank roundCount count σ sw sp)
    (h : ∀ q : Route 2, sp.pc (Delivered.owner q) ≠ some (.ready 0)) : sw.mem.cell = sp.mem.cell :=
  funext fun y => hsim.same y (fun q hq => absurd hq (h q))

/-- **The whole launch, matched by the projection.** For admissible inputs, every run of the
whole lowered launch from `σ` has a run of the projection from `stage σ` under the same
schedule. The two final configurations are related by `Sim`: the same pending transfers, the
same issued events and deliveries position by position (up to segment footprints and the
b1 quiet's actor), the same program positions, and the same cells outside the staged cells
of CTAs that have not staged yet. The whole run completes exactly when the projection's run
does, and then both hold the same cells. -/
theorem whole_matched (adm : Admissible c bank roundCount count σ w) (reach : ShmemReach) {cs : Schedule}
    {sw : Config WholeLaunch.PC}
    (run : Run (wholeL wq c bank roundCount count reach w) ((wholeL wq c bank roundCount count reach w).initial σ) cs sw) :
    ∃ sp, Run (projL wq c bank roundCount count reach w)
        ((projL wq c bank roundCount count reach w).initial (stage c bank count σ)) cs sp ∧
      Sim wq c bank roundCount count σ sw sp ∧ (Complete sw ↔ Complete sp) ∧
      (Complete sw → sw.mem.cell = sp.mem.cell) := by
  obtain ⟨sp, r, hsim⟩ := run_fwd adm run (sim_init adm reach) (.nil _)
  refine ⟨sp, r, hsim, hsim.complete_iff, fun hc => hsim.cells_eq (fun q => ?_)⟩
  rw [(hsim.pc_none _).mp (hc.1 _)]; simp

/-- **The projection, matched by the whole launch.** For admissible inputs, every run of
the projection from `stage σ` has a run of the whole lowered launch from `σ` under the same
schedule, with the same relation, completion and final cells as in `whole_matched`. -/
theorem proj_matched (adm : Admissible c bank roundCount count σ w) (reach : ShmemReach) {cs : Schedule}
    {sp : Config Nat}
    (run : Run (projL wq c bank roundCount count reach w)
      ((projL wq c bank roundCount count reach w).initial (stage c bank count σ)) cs sp) :
    ∃ sw, Run (wholeL wq c bank roundCount count reach w) ((wholeL wq c bank roundCount count reach w).initial σ) cs sw ∧
      Sim wq c bank roundCount count σ sw sp ∧ (Complete sw ↔ Complete sp) ∧
      (Complete sp → sw.mem.cell = sp.mem.cell) := by
  obtain ⟨sw, r, hsim⟩ := run_bwd adm run (sim_init adm reach) (.nil _)
  refine ⟨sw, r, hsim, hsim.complete_iff, fun hc => hsim.cells_eq (fun q => ?_)⟩
  rw [hc.1 _]; simp

end runs

/-! ### Witness: admissible inputs exist -/

/-- The plain cell store; it keeps the rank count. -/
def plainWrites : CellWrites where
  put := DistState.putCell
  read_same := DistState.cell_putCell
  read_other := fun s _ _ v h => s.cell_putCell_ne h v
  local_frame := by intro s p v a; cases a <;> rfl
  commute := fun s _ _ u v h => s.putCell_commute h u v

theorem plainWrites_keeps : KeepsRanks plainWrites := fun _ _ _ => rfl

/-- CTA entry registers at the given bank and round count. -/
def exRegs (a : Agent) (bank count : Nat) : RegFile :=
  ((((default : BlockState).setReg "rank" .int [] (Tile.scalar a.rankOf)).setReg "act_pos" .int []
    (Tile.scalar bank)).setReg "call_count" .int [] (Tile.scalar count)).regs

/-- The example state: two ranks, every cell holds integer zero, and every agent has the
CTA entry registers at bank and round count zero. -/
def exState : DistState where
  numRanks := 2
  cell _ := .of .int (0 : Nat)
  context a := ⟨exRegs a 0 0, fun _ _ => 0, fun i => if i = 0 then 2 else 1⟩

theorem before_zero (k : Nat) : HostLayout.before (fun _ => 0) k = 0 := by
  induction k with
  | zero => rfl
  | succ k ih => simp [HostLayout.before, ih]

theorem exState_entry (c : Bool) (q : Route 2) :
    exState.view (agentOf q) = entry c q 0 0 (mstOf c (fun _ _ => 0) q) (rowsOf c (fun _ _ => 0) q)
      (recvOf (fun _ _ => 0) q) { (default : BlockState) with mem := fun _ _ => .of .int (0 : Nat) } := by
  have h0 : mstOf c (fun _ _ => 0) q = 0 := by cases c <;> simp [mstOf, HostLayout.rows, before_zero]
  have h1 : rowsOf c (fun _ _ => 0) q = 0 := by cases c <;> simp [rowsOf, HostLayout.rows, before_zero]
  have h2 : recvOf (fun _ _ => 0) q = 0 := by simp [recvOf, before_zero]
  rw [h0, h1, h2]
  apply BlockState.ext
  · intro r o
    rw [view_mem]
    show MemCell.of .int (0 : Nat) = _
    simp only [entry, BlockState.setReg]
    split_ifs <;> rfl
  · intro d s n; rfl
  · intro x; cases x <;> rfl
  · intro r o; rfl
  · intro x; rfl

/-- **Non-vacuity.** The admissibility hypothesis of `whole_matched` and `proj_matched`
holds: at bank, round count and expert counts zero, the example state and the plain cell
store are admissible for both directions of the launch. -/
theorem admissible_example (c : Bool) : Admissible c 0 0 (fun _ _ => 0) exState plainWrites where
  fits := by
    intro s d
    show HostLayout.rows 1 (fun _ _ => 0) s d ≤ 4
    simp [HostLayout.rows, before_zero]
  bound := by norm_num
  ranks := rfl
  entry q := ⟨_, exState_entry c q⟩
  keeps := plainWrites_keeps

#axiomsClean proj_stage_access
#axiomsClean stage_run
#axiomsClean step_fwd
#axiomsClean step_bwd
#axiomsClean whole_matched
#axiomsClean proj_matched
#axiomsClean admissible_example
#print_trust_assumptions whole_matched
#print_trust_assumptions proj_matched

end
end VeriTile.Bench.T04.WholeSim
