-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/moe_reduce_rs.py:573-619
-- Licence: MIT
-- Changes: the accesses of the launch's events, toward its data-race freedom
import bench.dist.moe.moe_reduce_rs.Proofs.A2AConsumerFoot

/-! Step 2 of the source-level D4 consumer obligations (#187), part 2, item 2 (DRF),
third step: the memory accesses of every group of `A2AConsumerSound.launch`.

- `grp_ok`: every access of every event is atomic at GPU or system scope; a
  `symm_barrier` word is accessed at system scope only, any other cell only by an agent of
  its own rank (kernel-checked on the groups). Hence two event accesses of one cell are
  atomic with respect to each other (`evOk_atomicFor`).
- `grp_free`: no event touches a cell a segment touches (`input`, `gemm_out`, `symm`), the
  counter or the ready word, except the three groups that `Special` names: a producer's
  counter RMW, the last producer's ready store and the consumer's ready wait.
-/

namespace VeriTile.Bench.MoeReduceRS.A2AConsumerEvents
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Dist.Frontend.RegionHandoff
open VeriTile.Bench.MoeReduceRS VeriTile.Bench.MoeReduceRS.A2AConsumer
open VeriTile.Bench.MoeReduceRS.A2AConsumerRun VeriTile.Bench.MoeReduceRS.A2AConsumerCta
open VeriTile.Bench.MoeReduceRS.A2AConsumerCuts VeriTile.Bench.MoeReduceRS.A2AConsumerLaunch
open VeriTile.Bench.MoeReduceRS.A2AConsumerProducer VeriTile.Bench.MoeReduceRS.A2AConsumerSound
open VeriTile.Bench.MoeReduceRS.A2AConsumerGuards VeriTile.Bench.MoeReduceRS.A2AConsumerCounter
noncomputable section

/-- The rank whose memory holds a space. -/
def spaceRank : Space → Nat
  | .global r => r
  | .shared c | .fragment c | .barrier c | .tmem c => c.rank
  | .local c _ => c.rank

/-- An event access of the launch: atomic at GPU or system scope; a `symm_barrier` word
at system scope, any other cell on the issuer's own rank. -/
def evOk (a : Agent) (x : AccessKind × Addr × Mode) : Bool :=
  match x.2.2 with
  | .atomic s _ => decide (s ≠ .cta) &&
      (if x.2.1.region = "symm_barrier" then decide (s = .sys) else decide (spaceRank x.2.1.space = a.rankOf))
  | _ => Bool.false

/-- The access touches none of the cells segments touch, nor the counter or ready word. -/
def segFree (x : AccessKind × Addr × Mode) : Bool :=
  !(decide (x.2.1.region = "input") || decide (x.2.1.region = "gemm_out") || decide (x.2.1.region = "symm") ||
    decide (x.2.1.region = "counter") || decide (x.2.1.region = "ready"))

def grpAll (f : Emission → Bool) : Option (Emission × List Emission) → Bool
  | some (h, t) => (h :: t).all f
  | none => Bool.true

def emOk (e : Emission) : Bool := e.event.accesses.all (evOk e.actor)
def emFree (e : Emission) : Bool := e.event.accesses.all segFree

/-- The three groups that touch the counter or the ready word. -/
def Special : Who → PC → Prop
  | .prod _ _, .prod .start => True
  | .prod _ _, .prod (.rmw Bool.true) => True
  | .cta _, .cta .start => True
  | _, _ => False

/-- Both checks of a group, the second only for groups that are not special. -/
def grpChk (sp : Bool) (g : Option (Emission × List Emission)) : Bool :=
  grpAll emOk g && (sp || grpAll emFree g)

/-! ### Kernel-checked group facts -/

theorem cta_chk (r : Fin 2) (s : CPC) : grpChk (decide (s = .start)) (cpcGroup r s) = Bool.true := by
  fin_cases r <;> cases s <;> kernel_rfl

theorem lane_chk (r t : Fin 2) (i : Nat) : grpChk Bool.false (laneGroup r t i) = Bool.true := by
  rcases Nat.lt_or_ge i 6 with hi | hi
  · obtain ⟨k, rfl⟩ : ∃ k : Fin 6, (k : Nat) = i := ⟨⟨i, hi⟩, rfl⟩
    fin_cases r <;> fin_cases t <;> fin_cases k <;> kernel_rfl
  · have : (k11Groups r t)[i]? = none := List.getElem?_eq_none (by simp [k11Groups]; omega)
    simp [laneGroup, this, grpChk, grpAll]

/-- The special producer stages: the counter RMW and the ready store. -/
def prodSp : PPC → Bool
  | .start => Bool.true
  | .rmw Bool.true => Bool.true
  | _ => Bool.false

theorem prod_chk (keep : Bool) (r j : Fin 2) (s : PPC) :
    grpChk (prodSp s) (prodGroup keep r j s) = Bool.true := by
  have G := prod_groups keep r j
  cases s with
  | start =>
    obtain ⟨f, hf, -⟩ := rmw_group keep r j
    change prodGroup keep r j .start = _ at hf
    rw [hf]; fin_cases r <;> rfl
  | rmw last =>
    cases last
    · rw [G.2.2.1]; rfl
    · rcases hg : prodGroup keep r j (.rmw Bool.true) with _ | ⟨⟨a, e, v⟩, t⟩
      · rfl
      · rw [hg] at G
        simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at G
        obtain ⟨-, ⟨rfl, rfl, rfl⟩, -⟩ := G
        cases keep <;> fin_cases r <;> fin_cases j <;> rfl
  | ready => rw [G.2.2.2.1]; rfl
  | stuck => rw [G.2.2.2.2]; rfl

/-- Every event of every group passes `evOk`. -/
theorem grp_ok (keep : Bool) (x : Who) (p : PC) : grpAll emOk (grpOf keep x p) = Bool.true := by
  have h : ∀ sp g, grpChk sp g = Bool.true → grpAll emOk g = Bool.true := fun sp g h => by
    simp only [grpChk, Bool.and_eq_true] at h; exact h.1
  cases x with
  | cta r => cases p with
    | cta s => exact h _ _ (cta_chk r s)
    | _ => rfl
  | lane r t => cases p with
    | lane i => exact h _ _ (lane_chk r t i)
    | _ => rfl
  | prod r j => cases p with
    | prod s => exact h _ _ (prod_chk keep r j s)
    | _ => rfl

/-- Every event of every group other than the special ones passes `segFree`. -/
theorem grp_free (keep : Bool) (x : Who) (p : PC) (hs : ¬ Special x p) : grpAll emFree (grpOf keep x p) = Bool.true := by
  have h : ∀ g, grpChk Bool.false g = Bool.true → grpAll emFree g = Bool.true := fun g h => by
    simp only [grpChk, Bool.and_eq_true, Bool.false_or] at h; exact h.2
  cases x with
  | cta r => cases p with
    | cta s =>
      have hc := cta_chk r s
      cases s <;> first | exact (hs trivial).elim | exact h _ hc
    | _ => rfl
  | lane r t => cases p with
    | lane i => exact h _ (lane_chk r t i)
    | _ => rfl
  | prod r j => cases p with
    | prod s =>
      have hc := prod_chk keep r j s
      cases s with
      | start => exact (hs trivial).elim
      | rmw last => cases last
                    · exact h _ hc
                    · exact (hs trivial).elim
      | ready => exact h _ hc
      | stuck => exact h _ hc
    | _ => rfl

theorem grpAll_mem {f : Emission → Bool} {g : Option (Emission × List Emission)} {h : Emission} {t : List Emission}
    (hg : g = some (h, t)) (ha : grpAll f g = Bool.true) : ∀ e ∈ h :: t, f e = Bool.true := by
  subst hg; exact List.all_eq_true.mp ha

/-! ### Two event accesses of one cell are atomic for each other -/

theorem evOk_atomicFor {a b : Agent} {k k' : AccessKind} {p : Addr} {m m' : Mode}
    (ha : evOk a (k, p, m) = Bool.true) (hb : evOk b (k', p, m') = Bool.true) : Mode.AtomicFor a b m m' := by
  cases m with
  | atomic s o =>
    cases m' with
    | atomic s' o' =>
      simp only [evOk, Bool.and_eq_true, decide_eq_true_eq] at ha hb
      obtain ⟨hs, ha⟩ := ha
      obtain ⟨hs', hb⟩ := hb
      by_cases hr : p.region = "symm_barrier"
      · simp only [hr, if_true, decide_eq_true_eq] at ha hb
        subst ha; subst hb; exact ⟨trivial, trivial⟩
      · simp only [hr, if_false, decide_eq_true_eq] at ha hb
        have he : a.rankOf = b.rankOf := ha.symm.trans hb
        have cov : ∀ t : Scope, t ≠ .cta → t.covers a b := by
          intro t ht; cases t
          · exact (ht rfl).elim
          · exact he
          · trivial
        exact ⟨cov s hs, cov s' hs'⟩
    | _ => simp [evOk] at hb
  | _ => simp [evOk] at ha

#axiomsClean grp_ok
#axiomsClean grp_free
#axiomsClean evOk_atomicFor

end
end VeriTile.Bench.MoeReduceRS.A2AConsumerEvents
