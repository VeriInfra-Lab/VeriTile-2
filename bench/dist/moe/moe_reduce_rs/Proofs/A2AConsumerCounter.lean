-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/moe_reduce_rs.py:243-246
-- Licence: MIT
-- Changes: the producers' counter along every run of the launch, and the exclusion of the stopped producer stage
import bench.dist.moe.moe_reduce_rs.Proofs.A2AConsumerGuards

/-! Step 2 of the source-level D4 consumer obligations (#187), part 2, item 1 (counter):
the counter invariant of `A2AConsumerSound.launch` and the exclusion of `stuck`.

- `rmw_group`: the start group of producer `j` of rank `r` is one update of
  `counterAddr r` whose function maps `.of .nat 0` to `.of .nat 1` and `.of .nat 1`
  to `.of .nat 2` (kernel-checked on the compiled group).
- `cinv_run`: from a launch state whose counters hold `.of .nat 0` (`CounterZero`, a
  stated premise: `.of .nat 0` is the int32 counting view of the host's zero, #897;
  `counterZero_install`), while some producer of rank `r` has not fired its RMW, the counter of
  rank `r` is `.of .nat n`, where `n` is the number that have.
- `no_stuck`: hence every RMW reads 0 or 1, and no agent ever reaches `stuck`.
- `guard_reachable_all`: every ready agent of a reachable configuration satisfies its
  stage guard.
-/

namespace VeriTile.Bench.MoeReduceRS.A2AConsumerCounter
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Dist.Frontend.RegionHandoff
open VeriTile.Bench.MoeReduceRS VeriTile.Bench.MoeReduceRS.A2AConsumer
open VeriTile.Bench.MoeReduceRS.A2AConsumerRun VeriTile.Bench.MoeReduceRS.A2AConsumerCta
open VeriTile.Bench.MoeReduceRS.A2AConsumerCuts VeriTile.Bench.MoeReduceRS.A2AConsumerLaunch
open VeriTile.Bench.MoeReduceRS.A2AConsumerProducer VeriTile.Bench.MoeReduceRS.A2AConsumerSound
open VeriTile.Bench.MoeReduceRS.A2AConsumerGuards
open private bumpMem from VeriTile.Dist.Exec
noncomputable section

/-! ### The cells that events write -/

/-- The counter word of rank `r` (pin 243). -/
def counterAddr (r : Nat) : Addr := ⟨.global r, "counter", 0⟩

/-- The cell an event writes, if any: a store, an update, or a bump of a memory word. -/
def writeAddr : Event → Option Addr
  | .access .store p _ => some p
  | .access .update p _ => some p
  | .bump b => match b.counter with
    | .word p => some p
    | _ => none
  | _ => none

/-- The event writes no `counter` cell. -/
def noCounter (e : Event) : Bool :=
  match writeAddr e with
  | some p => p.region != "counter"
  | none => Bool.true

theorem ne_counter {p : Addr} (h : (p.region != "counter") = Bool.true) (r : Nat) : counterAddr r ≠ p := by
  rintro rfl; simp [counterAddr] at h

theorem fire_counter {P : Type} {l : Launch P} {s : Machine} {x : Emission} {mem : DistState}
    {pend : List Outstanding} {v : Option MemCell}
    (fire : Fire l s x mem pend v) (hx : noCounter x.event = Bool.true) (r : Nat) :
    mem.cell (counterAddr r) = s.mem.cell (counterAddr r) := by
  cases fire with
  | load => rfl
  | store a p m v => exact l.cells.read_other _ _ _ _ (ne_counter hx r)
  | update a p m f => exact l.cells.read_other _ _ _ _ (ne_counter hx r)
  | fence => rfl
  | wait => rfl
  | bump a b old _ =>
    unfold bumpMem
    split
    · rename_i p hp
      simp only [noCounter, writeAddr, hp] at hx
      exact l.cells.read_other _ _ _ _ (ne_counter hx r)
    · rfl
  | discardAdd a p n m old _ => exact l.cells.read_other _ _ _ _ (ne_counter hx r)
  | initiate => rfl

/-- A group none of whose events writes a counter leaves every counter as it was. -/
theorem fireGroup_counter {P : Type} {l : Launch P} {a : Agent} {m final : Machine} {xs : List Emission}
    {vs : List (Option MemCell)} (g : FireGroup l a m xs final vs)
    (hx : ∀ x ∈ xs, noCounter x.event = Bool.true) (r : Nat) :
    final.mem.cell (counterAddr r) = m.mem.cell (counterAddr r) := by
  induction g with
  | nil => rfl
  | cons _ _ _ fire _ ih =>
    rw [ih (fun x hx' => hx x (List.mem_cons_of_mem _ hx'))]
    exact fire_counter fire (hx _ (by simp)) r

/-- A one-event update group returns the old cell and writes its image. -/
theorem rmw_fire {P : Type} {l : Launch P} {a : Agent} {m final : Machine} {b : Agent} {p : Addr} {md : Mode}
    {f : MemCell → MemCell} {vs : List (Option MemCell)}
    (g : FireGroup l a m [⟨b, .access .update p md, .update f⟩] final vs) :
    vs = [some (m.mem.cell p)] ∧ final.mem.cell p = f (m.mem.cell p) ∧
      ∀ q, q ≠ p → final.mem.cell q = m.mem.cell q := by
  cases g with
  | cons _ _ _ fire rest =>
    cases rest
    cases fire
    exact ⟨rfl, l.cells.read_same _ _ _, fun q hq => l.cells.read_other _ _ _ _ hq⟩

/-! ### Kernel-checked facts of the groups -/

/-- The start group of a producer, with its update function at 0 and 1. -/
def rmwView : Option (Emission × List Emission) → Option (Agent × Event × List Emission × MemCell × MemCell)
  | some (⟨a, e, .update f⟩, t) => some (a, e, t, f (.of .nat 0), f (.of .nat 1))
  | some (⟨a, e, _⟩, t) => some (a, e, t, .of .bool Bool.false, .of .bool Bool.false)
  | none => none

def rmwEvent (r : Nat) : Event := .access .update (counterAddr r) (.atomic .gpu .acqRel)

@[irreducible] def RmwView (keep : Bool) (r j : Nat) : Prop :=
  rmwView (prodGroup keep r j .start) = some (prodAgent r j, rmwEvent r, [], .of .nat 1, .of .nat 2)

theorem rmwView_false_0_0 : RmwView Bool.false 0 0 := by unfold RmwView; kernel_rfl
theorem rmwView_false_0_1 : RmwView Bool.false 0 1 := by unfold RmwView; kernel_rfl
theorem rmwView_false_1_0 : RmwView Bool.false 1 0 := by unfold RmwView; kernel_rfl
theorem rmwView_false_1_1 : RmwView Bool.false 1 1 := by unfold RmwView; kernel_rfl
theorem rmwView_true_0_0 : RmwView Bool.true 0 0 := by unfold RmwView; kernel_rfl
theorem rmwView_true_0_1 : RmwView Bool.true 0 1 := by unfold RmwView; kernel_rfl
theorem rmwView_true_1_0 : RmwView Bool.true 1 0 := by unfold RmwView; kernel_rfl
theorem rmwView_true_1_1 : RmwView Bool.true 1 1 := by unfold RmwView; kernel_rfl

/-- The producer's counter RMW (pin 243–246): one update of its rank's counter whose
function adds one to `.of .nat 0` and `.of .nat 1`. -/
theorem rmw_group (keep : Bool) (r j : Fin 2) : ∃ f : MemCell → MemCell,
    grpOf keep (.prod r j) (.prod .start) = some (⟨prodAgent r j, rmwEvent r, .update f⟩, []) ∧
      f (.of .nat 0) = .of .nat 1 ∧ f (.of .nat 1) = .of .nat 2 := by
  have h : RmwView keep r j := by
    cases keep <;> fin_cases r <;> fin_cases j
    exacts [rmwView_false_0_0, rmwView_false_0_1, rmwView_false_1_0, rmwView_false_1_1,
      rmwView_true_0_0, rmwView_true_0_1, rmwView_true_1_0, rmwView_true_1_1]
  unfold RmwView at h
  show ∃ f, prodGroup keep r j .start = _ ∧ _
  rcases hg : prodGroup keep r j .start with _ | ⟨⟨a, e, d⟩, t⟩
  · rw [hg] at h; cases h
  · rw [hg] at h
    cases d with
    | update f =>
      simp only [rmwView, Option.some.injEq, Prod.mk.injEq] at h
      obtain ⟨rfl, rfl, rfl, h0, h1⟩ := h
      exact ⟨f, rfl, h0, h1⟩
    | _ => simp [rmwView, MemCell.of] at h

/-- Every event of the group writes no counter. -/
def grpNoCounter : Option (Emission × List Emission) → Bool
  | some (h, t) => (h :: t).all fun x => noCounter x.event
  | none => Bool.true

theorem grpNoCounter_mem {h : Emission} {t : List Emission} (hg : grpNoCounter (some (h, t)) = Bool.true) :
    ∀ x ∈ h :: t, noCounter x.event = Bool.true :=
  List.all_eq_true.mp hg

theorem cta_noCounter (r : Fin 2) (s : CPC) : grpNoCounter (cpcGroup r s) = Bool.true := by
  fin_cases r <;> cases s <;> kernel_rfl

theorem lane_noCounter (r t : Fin 2) (i : Nat) : grpNoCounter (laneGroup r t i) = Bool.true := by
  rcases Nat.lt_or_ge i 6 with hi | hi
  · obtain ⟨k, rfl⟩ : ∃ k : Fin 6, (k : Nat) = i := ⟨⟨i, hi⟩, rfl⟩
    fin_cases r <;> fin_cases t <;> fin_cases k <;> kernel_rfl
  · have : (k11Groups r t)[i]? = none := List.getElem?_eq_none (by simp [k11Groups]; omega)
    simp [laneGroup, this, grpNoCounter]

theorem ready_noCounter (keep : Bool) (r j : Fin 2) :
    grpNoCounter (prodGroup keep r j (.rmw Bool.true)) = Bool.true := by
  cases keep <;> fin_cases r <;> fin_cases j <;> kernel_rfl

/-- Every group other than a producer's counter RMW writes no counter. -/
theorem grp_noCounter (keep : Bool) (x : Who) (p : PC)
    (hx : ∀ r j, x = .prod r j → p ≠ .prod .start) : grpNoCounter (grpOf keep x p) = Bool.true := by
  cases x with
  | cta r =>
    cases p with
    | cta s => exact cta_noCounter r s
    | _ => rfl
  | lane r t =>
    cases p with
    | lane i => exact lane_noCounter r t i
    | _ => rfl
  | prod r j =>
    have G := prod_groups keep r j
    cases p with
    | prod s =>
      cases s with
      | start => exact (hx r j rfl rfl).elim
      | rmw last =>
        cases last
        · simp [grpOf, G.2.2.1, grpNoCounter]
        · exact ready_noCounter keep r j
      | ready => simp [grpOf, G.2.2.2.1, grpNoCounter]
      | stuck => simp [grpOf, G.2.2.2.2, grpNoCounter]
    | _ => rfl

/-! ### The counter cells in the views of the agents -/

/-- The name of rank `r'`'s counter in the view of agent `a`. -/
def cn (a : Agent) (r' : Nat) : RegionName := ViewName.ofSpace a (.global r') "counter"

theorem who_cta (x : Who) : ∃ c, x.agent.cta? = some c := by
  cases x <;> exact ⟨_, rfl⟩

theorem counter_visible (x : Who) (r' : Fin 2) : ViewName.Visible x.agent (counterAddr r') := by
  cases x with
  | cta r => fin_cases r <;> fin_cases r' <;> decide
  | lane r t => fin_cases r <;> fin_cases t <;> fin_cases r' <;> decide
  | prod r j => fin_cases r <;> fin_cases j <;> fin_cases r' <;> decide

/-- A counter cell is the cell of its name in every launched agent's view. -/
theorem cell_counter (x : Who) (σ : DistState) (r' : Fin 2) :
    σ.cell (counterAddr r') = (σ.view x.agent).mem (cn x.agent r') 0 := by
  obtain ⟨c, hc⟩ := who_cta x
  rw [DistState.view_eq_subView]
  exact (DistState.subView_mem_visible σ hc (counterAddr r') (counter_visible x r')).symm

/-! ### Kernel-checked facts: segments leave the counters as they were -/

theorem sA_mem_0 (m : RegionName → Nat → MemCell) : (sA 0 m).mem = m := by kernel_rfl
theorem sA_mem_1 (m : RegionName → Nat → MemCell) : (sA 1 m).mem = m := by kernel_rfl

theorem sA_mem (r : Fin 2) (m : RegionName → Nat → MemCell) : (sA r m).mem = m := by
  fin_cases r; exacts [sA_mem_0 m, sA_mem_1 m]

@[irreducible] def ArrCnt (r r' : Nat) (m₀ m₁ : RegionName → Nat → MemCell) : Prop :=
  (gArr r (mixA r m₀ m₁)).mem (cn (ctaAgent r) r') 0 = m₁ (cn (ctaAgent r) r') 0

theorem arrCnt_0_0 (m₀ m₁ : RegionName → Nat → MemCell) : ArrCnt 0 0 m₀ m₁ := by unfold ArrCnt; kernel_rfl
theorem arrCnt_0_1 (m₀ m₁ : RegionName → Nat → MemCell) : ArrCnt 0 1 m₀ m₁ := by unfold ArrCnt; kernel_rfl
theorem arrCnt_1_0 (m₀ m₁ : RegionName → Nat → MemCell) : ArrCnt 1 0 m₀ m₁ := by unfold ArrCnt; kernel_rfl
theorem arrCnt_1_1 (m₀ m₁ : RegionName → Nat → MemCell) : ArrCnt 1 1 m₀ m₁ := by unfold ArrCnt; kernel_rfl

/-- Cut B (the peer stores, pin 595–614) writes no counter. -/
theorem arr_cnt (r r' : Fin 2) (m₀ m₁ : RegionName → Nat → MemCell) :
    (gArr r (mixA r m₀ m₁)).mem (cn (ctaAgent r) r') 0 = m₁ (cn (ctaAgent r) r') 0 := by
  have h : ArrCnt r r' m₀ m₁ := by
    fin_cases r <;> fin_cases r'
    exacts [arrCnt_0_0 m₀ m₁, arrCnt_0_1 m₀ m₁, arrCnt_1_0 m₀ m₁, arrCnt_1_1 m₀ m₁]
  unfold ArrCnt at h; exact h

/-- The producer stages leave the counters as they were; the `.ready` stage (the
counter reset, pin 246) the other rank's. -/
@[irreducible] def ProdCnt (keep : Bool) (r j r' : Nat) (m₀ m : RegionName → Nat → MemCell) : Prop :=
  (stateOf ((prodCursor keep r j .start).prepare (prodArgs r j) { prodRegs j with mem := m })).mem
      (cn (prodAgent r j) r') 0 = m (cn (prodAgent r j) r') 0 ∧
    (stateOf ((prodCursor keep r j (.rmw Bool.false)).prepare (prodArgs r j) { st0 keep r j m₀ with mem := m })).mem
      (cn (prodAgent r j) r') 0 = m (cn (prodAgent r j) r') 0 ∧
    (stateOf ((prodCursor keep r j (.rmw Bool.true)).prepare (prodArgs r j) { st0 keep r j m₀ with mem := m })).mem
      (cn (prodAgent r j) r') 0 = m (cn (prodAgent r j) r') 0 ∧
    (r' ≠ r → (stateOf ((prodCursor keep r j .ready).prepare (prodArgs r j) { st1 keep r j m₀ with mem := m })).mem
      (cn (prodAgent r j) r') 0 = m (cn (prodAgent r j) r') 0)

macro "prod_cnt" : tactic =>
  `(tactic| (unfold ProdCnt; exact ⟨by kernel_rfl, by kernel_rfl, by kernel_rfl, fun h => by first | exact (h rfl).elim | kernel_rfl⟩))

theorem prodCnt_false_0_0_0 (m₀ m : RegionName → Nat → MemCell) : ProdCnt Bool.false 0 0 0 m₀ m := by prod_cnt
theorem prodCnt_false_0_0_1 (m₀ m : RegionName → Nat → MemCell) : ProdCnt Bool.false 0 0 1 m₀ m := by prod_cnt
theorem prodCnt_false_0_1_0 (m₀ m : RegionName → Nat → MemCell) : ProdCnt Bool.false 0 1 0 m₀ m := by prod_cnt
theorem prodCnt_false_0_1_1 (m₀ m : RegionName → Nat → MemCell) : ProdCnt Bool.false 0 1 1 m₀ m := by prod_cnt
theorem prodCnt_false_1_0_0 (m₀ m : RegionName → Nat → MemCell) : ProdCnt Bool.false 1 0 0 m₀ m := by prod_cnt
theorem prodCnt_false_1_0_1 (m₀ m : RegionName → Nat → MemCell) : ProdCnt Bool.false 1 0 1 m₀ m := by prod_cnt
theorem prodCnt_false_1_1_0 (m₀ m : RegionName → Nat → MemCell) : ProdCnt Bool.false 1 1 0 m₀ m := by prod_cnt
theorem prodCnt_false_1_1_1 (m₀ m : RegionName → Nat → MemCell) : ProdCnt Bool.false 1 1 1 m₀ m := by prod_cnt
theorem prodCnt_true_0_0_0 (m₀ m : RegionName → Nat → MemCell) : ProdCnt Bool.true 0 0 0 m₀ m := by prod_cnt
theorem prodCnt_true_0_0_1 (m₀ m : RegionName → Nat → MemCell) : ProdCnt Bool.true 0 0 1 m₀ m := by prod_cnt
theorem prodCnt_true_0_1_0 (m₀ m : RegionName → Nat → MemCell) : ProdCnt Bool.true 0 1 0 m₀ m := by prod_cnt
theorem prodCnt_true_0_1_1 (m₀ m : RegionName → Nat → MemCell) : ProdCnt Bool.true 0 1 1 m₀ m := by prod_cnt
theorem prodCnt_true_1_0_0 (m₀ m : RegionName → Nat → MemCell) : ProdCnt Bool.true 1 0 0 m₀ m := by prod_cnt
theorem prodCnt_true_1_0_1 (m₀ m : RegionName → Nat → MemCell) : ProdCnt Bool.true 1 0 1 m₀ m := by prod_cnt
theorem prodCnt_true_1_1_0 (m₀ m : RegionName → Nat → MemCell) : ProdCnt Bool.true 1 1 0 m₀ m := by prod_cnt
theorem prodCnt_true_1_1_1 (m₀ m : RegionName → Nat → MemCell) : ProdCnt Bool.true 1 1 1 m₀ m := by prod_cnt

theorem prod_cnt (keep : Bool) (r j r' : Fin 2) (m₀ m : RegionName → Nat → MemCell) : ProdCnt keep r j r' m₀ m := by
  cases keep <;> fin_cases r <;> fin_cases j <;> fin_cases r'
  exacts [prodCnt_false_0_0_0 m₀ m, prodCnt_false_0_0_1 m₀ m, prodCnt_false_0_1_0 m₀ m, prodCnt_false_0_1_1 m₀ m,
    prodCnt_false_1_0_0 m₀ m, prodCnt_false_1_0_1 m₀ m, prodCnt_false_1_1_0 m₀ m, prodCnt_false_1_1_1 m₀ m,
    prodCnt_true_0_0_0 m₀ m, prodCnt_true_0_0_1 m₀ m, prodCnt_true_0_1_0 m₀ m, prodCnt_true_0_1_1 m₀ m,
    prodCnt_true_1_0_0 m₀ m, prodCnt_true_1_0_1 m₀ m, prodCnt_true_1_1_0 m₀ m, prodCnt_true_1_1_1 m₀ m]

theorem state_of_prepare {x : Option CutResult} {cut : CutResult} (h : x = some cut) :
    cut.evaluated.state = stateOf x := by rw [h]; rfl

/-- One segment leaves every counter as it was, except the counter reset of the last
producer of rank `r` (the `.ready` stage) on rank `r`'s counter. -/
theorem seg_counter (keep : Bool) (x : Who) (p : PC) {σ σ' : DistState}
    (hI : Inv keep x p (σ.view x.agent))
    (hrun : ((stagesOf keep x).program.segment p).run σ = some σ') (r' : Fin 2)
    (hex : ∀ r j, x = .prod r j → p = .prod .ready → r' ≠ r) :
    σ'.cell (counterAddr r') = σ.cell (counterAddr r') := by
  have hb : ((stagesOf keep x).base.segment ((stagesOf keep x).cursorOf p)).run σ = some σ' := by
    have hgd := inv_guard hI
    have hag : (stagesOf keep x).agent = x.agent := by cases x <;> rfl
    rw [← hag] at hgd
    simpa [Stages.program, hgd] using hrun
  rw [cell_counter x σ', cell_counter x σ]
  cases x <;> cases p <;> try exact hI.elim
  case cta.cta r s =>
    obtain ⟨cut, hp, hv⟩ := run_view (args := runArgs r) (c := ⟨r, [0]⟩) rfl hb
    change (cpcCursor r s).prepare (runArgs r) (σ.view (ctaAgent r)) = some cut at hp
    change (σ'.view (ctaAgent r)).mem (cn (ctaAgent r) r') 0 = (σ.view (ctaAgent r)).mem (cn (ctaAgent r) r') 0
    change ctaInv r s (σ.view (ctaAgent r)) at hI
    change σ'.view (ctaAgent r) = _ at hv
    rw [hv]
    generalize σ.view (ctaAgent r) = b at hI hp ⊢
    cases s with
    | start =>
      rw [hI] at hp
      simp only [cpcCursor] at hp
      rw [(cta_cuts r b.mem b.mem b.mem).1] at hp
      cases hp
      exact congrFun (congrFun (sA_mem r b.mem) _) 0
    | afterReady =>
      obtain ⟨m₀, hI⟩ := hI
      rw [hI] at hp
      simp only [cpcCursor] at hp
      have h := (cta_cuts r m₀ b.mem b.mem).2.1
      rw [hp] at h
      simp only [Option.map, Option.some.injEq, Prod.mk.injEq] at h
      rw [h.1]
      exact arr_cnt r r' m₀ b.mem
    | afterArrive =>
      simp only [cpcCursor] at hp
      rw [(cta_cuts r b.mem b.mem b.mem).2.2.1 b] at hp
      cases hp; rfl
    | afterGridWait =>
      obtain ⟨m₀, m₁, hI⟩ := hI
      unfold arrView at hI
      rw [hI] at hp
      simp only [cpcCursor] at hp
      have h := (cta_cuts r m₀ m₁ b.mem).2.2.2.1
      rw [hp] at h
      simp only [Option.map, Option.some.injEq, Prod.mk.injEq] at h
      rw [h.1]; rfl
    | afterEntry =>
      simp only [cpcCursor] at hp
      rw [(cta_cuts r b.mem b.mem b.mem).2.2.2.2.1 b] at hp
      cases hp; rfl
    | done =>
      simp only [cpcCursor] at hp
      rw [(cta_cuts r b.mem b.mem b.mem).2.2.2.2.2 b] at hp
      cases hp; rfl
  case lane.lane r t i =>
    obtain ⟨cut, hp, hv⟩ := run_view (args := laneArgs r t) (c := ⟨r, [0]⟩) rfl hb
    change (laneCursor r t i).prepare (laneArgs r t) (σ.view (laneAgent r t)) = some cut at hp
    change (σ'.view (laneAgent r t)).mem (cn (laneAgent r t) r') 0 = (σ.view (laneAgent r t)).mem (cn (laneAgent r t) r') 0
    change σ'.view (laneAgent r t) = _ at hv
    rw [hv]
    obtain ⟨hi6, hI⟩ := hI
    change σ.view (laneAgent r t) = { laneState r t i with mem := (σ.view (laneAgent r t)).mem } at hI
    generalize σ.view (laneAgent r t) = b at hI hp ⊢
    rw [hI] at hp
    rcases Nat.lt_or_ge i 6 with hi | hi
    · have h := lane_regs r t ⟨i, hi⟩ b.mem
      unfold LaneRegs at h
      rw [(state_of_prepare hp).trans h]
    · obtain rfl : i = 6 := by omega
      rw [state_of_prepare hp, lane_end r t b.mem]
  case prod.prod r j s =>
    obtain ⟨cut, hp, hv⟩ := run_view (args := prodArgs r j) (c := ⟨r, [j + 1]⟩) rfl hb
    change (prodCursor keep r j s).prepare (prodArgs r j) (σ.view (prodAgent r j)) = some cut at hp
    change (σ'.view (prodAgent r j)).mem (cn (prodAgent r j) r') 0 = (σ.view (prodAgent r j)).mem (cn (prodAgent r j) r') 0
    change prodGuard keep r j s (σ.view (prodAgent r j)) at hI
    change σ'.view (prodAgent r j) = _ at hv
    rw [hv]
    generalize σ.view (prodAgent r j) = b at hI hp ⊢
    have F := prod_cnt keep r j r'
    cases s with
    | start =>
      change b = _ at hI
      rw [hI] at hp
      rw [state_of_prepare hp]
      have F := F b.mem b.mem; unfold ProdCnt at F; exact F.1
    | rmw last =>
      obtain ⟨m₀, hI⟩ := hI
      rw [hI] at hp
      rw [state_of_prepare hp]
      have F := F m₀ b.mem; unfold ProdCnt at F
      cases last
      · exact F.2.1
      · exact F.2.2.1
    | ready =>
      obtain ⟨m₀, hI⟩ := hI
      rw [hI] at hp
      rw [state_of_prepare hp]
      have F := F m₀ b.mem; unfold ProdCnt at F
      exact F.2.2.2 (fun h => hex r j rfl rfl (Fin.ext h))
    | stuck => exact hI.elim

/-! ### The counter invariant -/

/-- Producer `j` of rank `r` has not fired its counter RMW: it is at its start stage,
or waits on its start group. -/
def PendC (keep : Bool) (r j : Fin 2) : Option (Cursor PC) → Prop
  | some (.ready (.prod .start)) => True
  | some (.waiting h t _) => grpOf keep (.prod r j) (.prod .start) = some (h, t)
  | _ => False

/-- Producer `j` of rank `r` read 1 from the counter: it is past that RMW and before or
at its counter reset. -/
def LastC (keep : Bool) (r j : Fin 2) : Option (Cursor PC) → Prop
  | some (.ready (.prod (.rmw Bool.true))) => True
  | some (.ready (.prod .ready)) => True
  | some (.waiting h t _) => grpOf keep (.prod r j) (.prod (.rmw Bool.true)) = some (h, t)
  | _ => False

def Pending (keep : Bool) (s : Config PC) (r j : Fin 2) : Prop := PendC keep r j (s.pc (prodAgent r j))

open Classical in
/-- The number of producers of rank `r` that have fired their RMW. -/
def done (keep : Bool) (s : Config PC) (r : Fin 2) : Nat :=
  (if Pending keep s r 0 then 0 else 1) + (if Pending keep s r 1 then 0 else 1)

/-- The counter invariant: while a producer of rank `r` has not fired its RMW, the
counter of rank `r` holds the number that have; a producer that read 1 sees no
producer of its rank pending; no agent is stopped. -/
def CInv (keep : Bool) (s : Config PC) : Prop :=
  (∀ r : Fin 2, (∃ j, Pending keep s r j) → s.mem.cell (counterAddr r) = .of .nat (done keep s r)) ∧
  (∀ r j : Fin 2, LastC keep r j (s.pc (prodAgent r j)) → ∀ j', ¬ Pending keep s r j') ∧
  (∀ x : Who, s.pc x.agent ≠ some (.ready (.prod .stuck)))

/-- The premise on the launch state: both counters hold `.of .nat 0`. -/
def CounterZero (init : DistState) : Prop := ∀ r : Fin 2, init.cell (counterAddr r) = .of .nat 0

/-- The producers read both counters with the int32 reading of #897. -/
theorem counter_reading (r j r' : Nat) :
    (prodArgs r j).signalRegion (counterAddr r') = some .int32 := by
  simp [prodArgs, counterAddr]

/-- **`CounterZero` is the host's zero.** Installing a state whose counters hold the host's
signed zero `.of .int 0` through the int32 reading (`SignalRegion.Reading.install`, #897)
is exactly the state with both counters set to `.of .nat 0`, the int32 counting view; every
other cell is as it was. -/
theorem counterZero_install (s : DistState) (h0 : s.cell (counterAddr 0) = .of .int 0)
    (h1 : s.cell (counterAddr 1) = .of .int 0) :
    ((Frontend.SignalRegion.Reading.int32.install "counter" s (counterAddr 0)).bind fun s₀ =>
      Frontend.SignalRegion.Reading.int32.install "counter" s₀ (counterAddr 1)) =
        .ok ((s.putCell (counterAddr 0) (.of .nat 0)).putCell (counterAddr 1) (.of .nat 0)) ∧
      CounterZero ((s.putCell (counterAddr 0) (.of .nat 0)).putCell (counterAddr 1) (.of .nat 0)) := by
  have hne : counterAddr 1 ≠ counterAddr 0 := by simp [counterAddr]
  have h1' : (s.putCell (counterAddr 0) (.of .nat 0)).cell (counterAddr 1) = .of .int 0 := by
    rw [DistState.cell_putCell_ne _ hne]; exact h1
  refine ⟨?_, ?_⟩
  · have inst : ∀ (t : DistState) (a : Addr), t.cell a = .of .int 0 →
        Frontend.SignalRegion.Reading.int32.install "counter" t a = .ok (t.putCell a (.of .nat 0)) := by
      intro t a h; unfold Frontend.SignalRegion.Reading.install; rw [h]; rfl
    rw [inst s _ h0]; exact inst _ _ h1'
  · intro r
    fin_cases r
    · change ((s.putCell (counterAddr 0) _).putCell (counterAddr 1) _).cell (counterAddr 0) = _
      rw [DistState.cell_putCell_ne _ hne.symm, DistState.cell_putCell]
    · exact DistState.cell_putCell _ _ _

theorem prodAgent_inj {r j r' j' : Fin 2} (h : prodAgent r j = prodAgent r' j') : r = r' ∧ j = j' := by
  have := Who.agent_inj (w := .prod r j) (w' := .prod r' j') h
  cases this; exact ⟨rfl, rfl⟩

theorem start_ne_last {keep : Bool} {r j : Fin 2} {h : Emission} {t : List Emission}
    (h0 : grpOf keep (.prod r j) (.prod .start) = some (h, t))
    (h1 : grpOf keep (.prod r j) (.prod (.rmw Bool.true)) = some (h, t)) : False := by
  have G := prod_groups keep r j
  change prodGroup keep r j .start = _ at h0
  change prodGroup keep r j (.rmw Bool.true) = _ at h1
  rw [h0] at G; rw [h1] at G
  simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at G
  obtain ⟨⟨_, e0, _⟩, ⟨_, e1, _⟩, _⟩ := G
  rw [e0] at e1; cases e1

theorem cinv_init (keep : Bool) (w : CellWrites) (init : DistState) (hz : CounterZero init) :
    CInv keep ((launch keep w).initial init) := by
  have hpc : ∀ x : Who, ((launch keep w).initial init).pc x.agent = some (.ready (startOf x)) := by
    intro x; simp only [Launch.initial, launch, who?_agent, Option.map_some]
  have hP : ∀ r j : Fin 2, Pending keep ((launch keep w).initial init) r j := by
    intro r j
    change PendC keep r j (((launch keep w).initial init).pc (Who.prod r j).agent)
    rw [hpc (.prod r j)]; trivial
  refine ⟨fun r _ => ?_, fun r j hl => ?_, fun x => ?_⟩
  · simp only [done, hP, if_true]; exact hz r
  · change LastC keep r j (((launch keep w).initial init).pc (Who.prod r j).agent) at hl
    rw [hpc (.prod r j)] at hl; exact hl.elim
  · rw [hpc x]; cases x <;> simp [startOf]

/-- `CInv` carries over to a configuration with the same pending producers, no new
last producer, and unchanged counters where some producer is pending. -/
theorem cinv_of {keep : Bool} {s u : Config PC} (hc : CInv keep s)
    (hP : ∀ r j, Pending keep u r j ↔ Pending keep s r j)
    (hL : ∀ r j, LastC keep r j (u.pc (prodAgent r j)) → LastC keep r j (s.pc (prodAgent r j)))
    (hM : ∀ r, (∃ j, Pending keep s r j) → u.mem.cell (counterAddr r) = s.mem.cell (counterAddr r))
    (hN : ∀ x : Who, u.pc x.agent ≠ some (.ready (.prod .stuck))) : CInv keep u := by
  obtain ⟨hC, hL0, _⟩ := hc
  have hd : ∀ r, done keep u r = done keep s r := fun r => by
    simp only [done]; rw [propext (hP r 0), propext (hP r 1)]
  refine ⟨fun r ⟨j, hj⟩ => ?_, fun r j hl j' => ?_, hN⟩
  · have hj' := (hP r j).1 hj
    rw [hM r ⟨j, hj'⟩, hd r]; exact hC r ⟨j, hj'⟩
  · rw [hP]; exact hL0 r j (hL r j hl) j'

theorem upd_prod (f : Agent → Option (Cursor PC)) (x : Who) (c : Option (Cursor PC)) (r j : Fin 2)
    (h : x ≠ .prod r j) : Function.update f x.agent c (prodAgent r j) = f (prodAgent r j) :=
  Function.update_of_ne (fun e => h (Who.agent_inj (w := .prod r j) e).symm) _ _

theorem upd_prod2 (f : Agent → Option (Cursor PC)) (c : Option (Cursor PC)) (r0 j0 r j : Fin 2)
    (h : Who.prod r0 j0 ≠ .prod r j) : Function.update f (prodAgent r0 j0) c (prodAgent r j) = f (prodAgent r j) :=
  upd_prod f (.prod r0 j0) c r j h

/-- After a producer's segment at a non-stopped stage, its pending and last status are
those of the stage it ran. -/
theorem seg_prod_pc (keep : Bool) (r j : Fin 2) (s : PPC) (hs : s ≠ .stuck) :
    (PendC keep r j (fixedNext ((prodPC keep r j).cont (.prod s)) (grpOf keep (.prod r j) (.prod s))).cursor ↔
      PendC keep r j (some (.ready (.prod s)))) ∧
    (LastC keep r j (fixedNext ((prodPC keep r j).cont (.prod s)) (grpOf keep (.prod r j) (.prod s))).cursor →
      LastC keep r j (some (.ready (.prod s)))) := by
  have G := prod_groups keep r j
  cases s with
  | start =>
    obtain ⟨f, hf, -⟩ := rmw_group keep r j
    rw [hf]
    refine ⟨by simp [fixedNext, Next.cursor, PendC, hf], fun h => ?_⟩
    simp only [fixedNext, Next.cursor, LastC] at h
    exact (start_ne_last hf h).elim
  | rmw last =>
    cases last
    · have e : grpOf keep (.prod r j) (.prod (.rmw Bool.false)) = none := G.2.2.1
      rw [e]; exact ⟨by simp [fixedNext, Next.cursor, PendC], fun h => h.elim⟩
    · rcases hg : grpOf keep (.prod r j) (.prod (.rmw Bool.true)) with _ | ⟨h, t⟩
      · exact ⟨by simp [fixedNext, Next.cursor, PendC], fun _ => trivial⟩
      · refine ⟨?_, fun _ => trivial⟩
        simp only [fixedNext, Next.cursor, PendC, iff_false]
        exact fun h0 => start_ne_last h0 hg
  | ready =>
    have e : grpOf keep (.prod r j) (.prod .ready) = none := G.2.2.2.1
    rw [e]; exact ⟨by simp [fixedNext, Next.cursor, PendC], fun _ => trivial⟩
  | stuck => exact (hs rfl).elim

theorem fin2_cases (j : Fin 2) : j = 0 ∨ j = 1 := by fin_cases j <;> simp

theorem done_le {keep : Bool} {s : Config PC} {r j0 : Fin 2} (h0 : Pending keep s r j0) :
    done keep s r ≤ 1 := by
  rcases fin2_cases j0 with rfl | rfl
  · simp only [done, if_pos h0]; split <;> omega
  · simp only [done, if_pos h0]; split <;> omega

/-- The count of the producers of rank `r` that fired, when one more fires. -/
theorem done_succ {keep : Bool} {s u : Config PC} {r j0 : Fin 2} (h0 : Pending keep s r j0)
    (h1 : ¬ Pending keep u r j0) (ho : ∀ j, j ≠ j0 → (Pending keep u r j ↔ Pending keep s r j)) :
    done keep u r = done keep s r + 1 ∧ (done keep s r = 1 → ∀ j, j ≠ j0 → ¬ Pending keep s r j) := by
  rcases fin2_cases j0 with rfl | rfl
  · have e := ho 1 (by decide)
    have hj : ∀ j : Fin 2, j ≠ 0 → j = 1 := fun j hj => (fin2_cases j).resolve_left hj
    by_cases hp : Pending keep s r 1
    · have hs : done keep s r = 0 := by simp [done, h0, hp]
      have hu : done keep u r = 1 := by simp [done, h1, e.2 hp]
      exact ⟨by omega, fun h => by omega⟩
    · have hs : done keep s r = 1 := by simp [done, h0, hp]
      have hpu : ¬ Pending keep u r 1 := fun h => hp (e.1 h)
      have hu : done keep u r = 2 := by simp [done, h1, hpu]
      exact ⟨by omega, fun _ j hj' => by rw [hj j hj']; exact hp⟩
  · have e := ho 0 (by decide)
    have hj : ∀ j : Fin 2, j ≠ 1 → j = 0 := fun j hj => (fin2_cases j).resolve_right hj
    by_cases hp : Pending keep s r 0
    · have hs : done keep s r = 0 := by simp [done, h0, hp]
      have hu : done keep u r = 1 := by simp [done, h1, e.2 hp]
      exact ⟨by omega, fun h => by omega⟩
    · have hs : done keep s r = 1 := by simp [done, h0, hp]
      have hpu : ¬ Pending keep u r 0 := fun h => hp (e.1 h)
      have hu : done keep u r = 2 := by simp [done, h1, hpu]
      exact ⟨by omega, fun _ j hj' => by rw [hj j hj']; exact hp⟩

theorem counterAddr_inj {r r' : Fin 2} (h : counterAddr r = counterAddr r') : r = r' := by
  simp only [counterAddr, Addr.mk.injEq, Space.global.injEq, and_true] at h
  exact Fin.ext h

/-- `CInv` after the counter RMW of producer `j0` of rank `r0`. -/
theorem cinv_rmw {keep : Bool} {s u : Config PC} {r0 j0 : Fin 2} (hc : CInv keep s) (hp0 : Pending keep s r0 j0)
    (hpc : ∀ y : Who, y ≠ .prod r0 j0 → u.pc y.agent = s.pc y.agent)
    (hself : u.pc (prodAgent r0 j0) = some (.ready (.prod (.rmw (done keep s r0 == 1)))))
    (hcell : u.mem.cell (counterAddr r0) = .of .nat (done keep s r0 + 1))
    (hother : ∀ r, r ≠ r0 → u.mem.cell (counterAddr r) = s.mem.cell (counterAddr r)) : CInv keep u := by
  obtain ⟨hC, hL, hN⟩ := hc
  have hu0 : ¬ Pending keep u r0 j0 := by
    change ¬ PendC keep r0 j0 (u.pc (prodAgent r0 j0)); rw [hself]; exact id
  have hoth : ∀ r j, (r ≠ r0 ∨ j ≠ j0) → u.pc (prodAgent r j) = s.pc (prodAgent r j) := by
    intro r j h; exact hpc (.prod r j) (by intro e; cases e; simp at h)
  have hPo : ∀ r j, (r ≠ r0 ∨ j ≠ j0) → (Pending keep u r j ↔ Pending keep s r j) := by
    intro r j h; simp only [Pending]; rw [hoth r j h]
  obtain ⟨hD, hone⟩ := done_succ hp0 hu0 (fun j hj => hPo r0 j (.inr hj))
  refine ⟨fun r hex => ?_, fun r j hl j' => ?_, fun y => ?_⟩
  · by_cases er : r = r0
    · subst er; rw [hcell, hD]
    · have hP : ∀ j, Pending keep u r j ↔ Pending keep s r j := fun j => hPo r j (.inl er)
      obtain ⟨j, hj⟩ := hex
      rw [hother r er, hC r ⟨j, (hP j).1 hj⟩]
      simp only [done]; rw [propext (hP 0), propext (hP 1)]
  · by_cases e : r = r0 ∧ j = j0
    · obtain ⟨rfl, rfl⟩ := e
      rw [hself] at hl
      have h1 : done keep s r = 1 := by
        cases h : (done keep s r == 1)
        · rw [h] at hl; exact (hl : False).elim
        · exact beq_iff_eq.mp h
      by_cases ej : j' = j
      · subst ej; exact hu0
      · rw [hPo r j' (.inr ej)]; exact hone h1 j' ej
    · have hrj : r ≠ r0 ∨ j ≠ j0 := by
        by_cases er : r = r0
        · exact .inr (fun ej => e ⟨er, ej⟩)
        · exact .inl er
      rw [hoth r j hrj] at hl
      have hn := hL r j hl
      by_cases er : r = r0
      · subst er; exact (hn j0 hp0).elim
      · rw [hPo r j' (.inl er)]; exact hn j'
  · by_cases e : y = .prod r0 j0
    · subst e; change u.pc (prodAgent r0 j0) ≠ _; rw [hself]; simp
    · rw [hpc y e]; exact hN y

theorem cinv_step {keep : Bool} {w : CellWrites} {s u : Config PC} {ch : Choice} (hu : UInv keep w s)
    (hi : GInv keep s) (hc : CInv keep s) (st : step (launch keep w) s ch u) : CInv keep u := by
  obtain ⟨_, hdom, hpend, _, harr⟩ := hu
  have hc0 := hc
  obtain ⟨hC, hL, hN⟩ := hc
  cases st with
  | @segment a p seg mem atPC hcode _ _ success =>
    subst hcode
    obtain ⟨x, rfl⟩ := hdom a (by rw [atPC]; exact Option.some_ne_none _)
    have hx := hi x
    rw [atPC] at hx
    have hI : Inv keep x p (s.mem.view x.agent) := by
      rcases hx with hx | rfl
      · exact hx
      · exact (hN x atPC).elim
    have hag : (stagesOf keep x).agent = x.agent := by cases x <;> rfl
    have g : (stagesOf keep x).guard p (s.mem.view (stagesOf keep x).agent) := by
      rw [hag]; exact inv_guard hI
    have hnx : ((launch keep w).program x.agent).next p s.mem =
        fixedNext ((stagesOf keep x).cont p) (grpOf keep x p) := by
      rw [launch_program]; exact (stagesOf_good keep x).next p s.mem g
    rw [launch_program] at success
    rw [hnx]
    have hnr : ∀ y : Who, Function.update s.pc x.agent
        (fixedNext ((stagesOf keep x).cont p) (grpOf keep x p)).cursor y.agent ≠ some (.ready (.prod .stuck)) := by
      intro y
      by_cases e : y = x
      · subst e; rw [Function.update_self]; cases grpOf keep y p <;> simp [fixedNext, Next.cursor]
      · rw [Function.update_of_ne (fun h => e (Who.agent_inj h))]; exact hN y
    have hnp : (∀ r j, x ≠ .prod r j) ∨ ∃ r0 j0, x = .prod r0 j0 := by
      cases x with
      | prod r0 j0 => exact .inr ⟨r0, j0, rfl⟩
      | _ => exact .inl (fun r j h => by cases h)
    rcases hnp with hnp | ⟨r0, j0, rfl⟩
    · refine cinv_of hc0 (fun r j => ?_) (fun r j h => ?_)
        (fun r _ => seg_counter keep x p hI success r (fun r' j' h _ => (hnp r' j' h).elim)) hnr
      · change PendC keep r j (Function.update s.pc x.agent _ (prodAgent r j)) ↔ PendC keep r j (s.pc (prodAgent r j))
        rw [upd_prod _ _ _ r j (hnp r j)]
      · change LastC keep r j (Function.update s.pc x.agent _ (prodAgent r j)) at h
        rwa [upd_prod _ _ _ r j (hnp r j)] at h
    · obtain ⟨s0, rfl⟩ : ∃ s0, p = .prod s0 := by
        cases p with
        | prod s0 => exact ⟨s0, rfl⟩
        | _ => exact hI.elim
      have hs0 : s0 ≠ .stuck := by rintro rfl; exact hI
      have SP := seg_prod_pc keep r0 j0 s0 hs0
      refine cinv_of hc0 (fun r j => ?_) (fun r j h => ?_) (fun r ⟨j, hj⟩ => ?_) hnr
      · change PendC keep r j (Function.update s.pc (prodAgent r0 j0) _ (prodAgent r j)) ↔ PendC keep r j (s.pc (prodAgent r j))
        by_cases e : Who.prod r0 j0 = .prod r j
        · cases e; rw [Function.update_self]
          change _ ↔ PendC keep r0 j0 (s.pc (Who.prod r0 j0).agent)
          rw [atPC]; exact SP.1
        · rw [upd_prod2 _ _ r0 j0 r j e]
      · change LastC keep r j (Function.update s.pc (prodAgent r0 j0) _ (prodAgent r j)) at h
        by_cases e : Who.prod r0 j0 = .prod r j
        · cases e; rw [Function.update_self] at h
          change LastC keep r0 j0 (s.pc (Who.prod r0 j0).agent)
          rw [atPC]; exact SP.2 h
        · rwa [upd_prod2 _ _ r0 j0 r j e] at h
      · by_cases e : s0 = .ready ∧ r = r0
        · obtain ⟨rfl, rfl⟩ := e
          have hl : LastC keep r j0 (s.pc (prodAgent r j0)) := by
            change LastC keep r j0 (s.pc (Who.prod r j0).agent)
            rw [atPC]; trivial
          exact (hL r j0 hl j hj).elim
        · exact seg_counter keep (.prod r0 j0) (.prod s0) hI success r
            (fun r' j' h hp => by cases h; cases hp; exact fun hr => e ⟨rfl, hr⟩)
  | @fire a h t k final vs atPC owned events =>
    obtain ⟨x, rfl⟩ := hdom a (by rw [atPC]; exact Option.some_ne_none _)
    have hx := harr x
    rw [atPC] at hx
    obtain ⟨p, hgp, rfl, -⟩ := hx
    by_cases hr : ∃ r0 j0, x = .prod r0 j0 ∧ p = .prod .start
    · -- the counter RMW
      obtain ⟨r0, j0, rfl, rfl⟩ := hr
      obtain ⟨f, hf, f0, f1⟩ := rmw_group keep r0 j0
      rw [hf] at hgp
      obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj hgp)
      obtain ⟨hvs, hnew, hold⟩ := rmw_fire events
      have hp0 : Pending keep s r0 j0 := by
        change PendC keep r0 j0 (s.pc (Who.prod r0 j0).agent)
        rw [atPC]; exact hf
      have hcell := hC r0 ⟨j0, hp0⟩
      have hle := done_le hp0
      have hread : s.mem.cell (counterAddr r0) = lastVal (done keep s r0 == 1) := by
        rw [hcell]
        rcases Nat.le_one_iff_eq_zero_or_eq_one.mp hle with h | h <;> (rw [h]; try rfl)
      have hcont : prodCont .start vs = .rmw (done keep s r0 == 1) := by
        rw [hvs]
        rw [hread]
        cases (done keep s r0 == 1)
        · simp [prodCont]
        · simp [prodCont, lastVal_ne]
      apply cinv_rmw hc0 hp0
      · intro y hy; exact Function.update_of_ne (fun e => hy (Who.agent_inj e)) _ _
      · change Function.update s.pc (Who.prod r0 j0).agent _ (Who.prod r0 j0).agent = _
        rw [Function.update_self]
        change some (Cursor.ready (PC.prod (prodCont .start vs))) = _
        rw [hcont]
      · change final.mem.cell (counterAddr r0) = _
        rw [hnew]
        rw [hcell]
        rcases Nat.le_one_iff_eq_zero_or_eq_one.mp hle with h | h <;> rw [h]
        · exact f0
        · exact f1
      · intro r hr
        exact hold _ (fun e => hr (counterAddr_inj e))
    · -- any other group writes no counter
      have hnc := grp_noCounter keep x p (fun r j hx hp => hr ⟨r, j, hx, hp⟩)
      rw [hgp] at hnc
      have hM := fireGroup_counter events (grpNoCounter_mem hnc)
      refine cinv_of hc0 (fun r j => ?_) (fun r j hl => ?_) (fun r _ => hM r) (fun y => ?_)
      · change PendC keep r j (Function.update s.pc x.agent _ (prodAgent r j)) ↔ PendC keep r j (s.pc (prodAgent r j))
        by_cases e : x = .prod r j
        · subst e
          change PendC keep r j (Function.update s.pc (prodAgent r j) _ (prodAgent r j)) ↔ _
          rw [Function.update_self]
          change _ ↔ PendC keep r j (s.pc (Who.prod r j).agent)
          rw [atPC]
          obtain ⟨s0, rfl⟩ : ∃ s0, p = .prod s0 := by
            cases p with
            | prod s0 => exact ⟨s0, rfl⟩
            | _ => cases hgp
          cases s0 with
          | start => exact (hr ⟨r, j, rfl, rfl⟩).elim
          | rmw last =>
            cases last
            · simp [grpOf, (prod_groups keep r j).2.2.1] at hgp
            · refine ⟨fun hc' => ?_, fun h0 => (start_ne_last h0 hgp).elim⟩
              change PendC keep r j (some (.ready (.prod (prodCont (.rmw Bool.true) vs)))) at hc'
              simp [prodCont, PendC] at hc'
          | ready => simp [grpOf, (prod_groups keep r j).2.2.2.1] at hgp
          | stuck => simp [grpOf, (prod_groups keep r j).2.2.2.2] at hgp
        · rw [upd_prod _ _ _ r j e]
      · change LastC keep r j (Function.update s.pc x.agent _ (prodAgent r j)) at hl
        by_cases e : x = .prod r j
        · subst e
          change LastC keep r j (s.pc (Who.prod r j).agent)
          rw [atPC]
          obtain ⟨s0, rfl⟩ : ∃ s0, p = .prod s0 := by
            cases p with
            | prod s0 => exact ⟨s0, rfl⟩
            | _ => cases hgp
          cases s0 with
          | start => exact (hr ⟨r, j, rfl, rfl⟩).elim
          | rmw last =>
            cases last
            · simp [grpOf, (prod_groups keep r j).2.2.1] at hgp
            · exact hgp
          | ready => simp [grpOf, (prod_groups keep r j).2.2.2.1] at hgp
          | stuck => simp [grpOf, (prod_groups keep r j).2.2.2.2] at hgp
        · rwa [upd_prod _ _ _ r j e] at hl
      · change Function.update s.pc x.agent _ y.agent ≠ _
        by_cases e : y = x
        · subst e; rw [Function.update_self]
          cases y with
          | cta r0 => cases p <;> first | cases hgp | simp [stagesOf, Stages.embed, PC.cta?]
          | lane r0 t0 => cases p <;> first | cases hgp | simp [stagesOf, Stages.embed, PC.lane?]
          | prod r0 j0 =>
            obtain ⟨s0, rfl⟩ : ∃ s0, p = .prod s0 := by
              cases p with
              | prod s0 => exact ⟨s0, rfl⟩
              | _ => cases hgp
            cases s0 with
            | start => exact (hr ⟨r0, j0, rfl, rfl⟩).elim
            | rmw last => simp [stagesOf, prodPC, localStages, prodCont]
            | ready => simp [grpOf, (prod_groups keep r0 j0).2.2.2.1] at hgp
            | stuck => simp [grpOf, (prod_groups keep r0 j0).2.2.2.2] at hgp
        · rw [Function.update_of_ne (fun h => e (Who.agent_inj h))]; exact hN y
  | deliver outstanding _ _ _ _ _ _ =>
    rw [hpend] at outstanding
    simp at outstanding

/-! ### Along every run -/

theorem cinv_run {keep : Bool} {w : CellWrites} {init : DistState} {sched : Schedule} {f : Config PC}
    (hstart : ∀ x : Who, Inv keep x (startOf x) (init.view x.agent)) (hz : CounterZero init)
    (run : Run (launch keep w) ((launch keep w).initial init) sched f) : CInv keep f ∧ GInv keep f := by
  have key : ∀ s sched f, Run (launch keep w) s sched f → UInv keep w s → GInv keep s → CInv keep s →
      CInv keep f ∧ GInv keep f := by
    intro s sched f run
    induction run with
    | nil => exact fun _ hg hc => ⟨hc, hg⟩
    | cons st _ ih => exact fun hu hg hc => ih (uinv_step hu st) (ginv_step hu hg st) (cinv_step hu hg hc st)
  exact key _ _ _ run (uinv_init keep w init) (ginv_init keep w init hstart) (cinv_init keep w init hz)

/-- **No agent stops.** On every run of the launch from launch registers and zero
counters, no agent is ever at the `stuck` stage: every producer's counter RMW reads
`.of .nat 0` or `.of .nat 1`. -/
theorem no_stuck {keep : Bool} {w : CellWrites} {init : DistState} {sched : Schedule} {f : Config PC}
    (hstart : ∀ x : Who, Inv keep x (startOf x) (init.view x.agent)) (hz : CounterZero init)
    (run : Run (launch keep w) ((launch keep w).initial init) sched f) (x : Who) :
    f.pc x.agent ≠ some (.ready (.prod .stuck)) :=
  (cinv_run hstart hz run).1.2.2 x

/-- **The counter.** While a producer of rank `r` has not fired its RMW, the counter
of rank `r` holds the number that have. -/
theorem counter_count {keep : Bool} {w : CellWrites} {init : DistState} {sched : Schedule} {f : Config PC}
    (hstart : ∀ x : Who, Inv keep x (startOf x) (init.view x.agent)) (hz : CounterZero init)
    (run : Run (launch keep w) ((launch keep w).initial init) sched f) (r j : Fin 2)
    (hj : Pending keep f r j) : f.mem.cell (counterAddr r) = .of .nat (done keep f r) :=
  (cinv_run hstart hz run).1.1 r ⟨j, hj⟩

/-- **Guards on every reachable state.** Every ready agent satisfies its stage guard.
The stages after a wait are reached: `A2AConsumerComplete.a2a_completes` (on a concrete first-call state, `A2AConsumerComplete.firstCall_completes`) gives a finished
run of this launch, from these premises with `ReadyClear` and `WordsZero`, in which every
wait fires (W1). -/
theorem guard_reachable_all {keep : Bool} {w : CellWrites} {init : DistState} {sched : Schedule} {f : Config PC}
    (hstart : ∀ x : Who, Inv keep x (startOf x) (init.view x.agent)) (hz : CounterZero init)
    (run : Run (launch keep w) ((launch keep w).initial init) sched f) (x : Who) {p : PC}
    (hp : f.pc x.agent = some (.ready p)) : (stagesOf keep x).guard p (f.mem.view x.agent) := by
  obtain ⟨hc, hg⟩ := cinv_run hstart hz run
  have h := hg x
  rw [hp] at h
  rcases h with h | rfl
  · exact inv_guard h
  · exact (hc.2.2 x hp).elim

#axiomsClean rmw_group
#axiomsClean seg_counter
#axiomsClean cinv_step
#axiomsClean no_stuck
#axiomsClean counter_count
#axiomsClean guard_reachable_all
#axiomsClean counterZero_install
#print_trust_assumptions no_stuck
#print_trust_assumptions guard_reachable_all

end
end VeriTile.Bench.MoeReduceRS.A2AConsumerCounter
