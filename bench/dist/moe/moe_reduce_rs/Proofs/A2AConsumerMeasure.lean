-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a python/triton_dist/kernels/nvidia/moe_reduce_rs.py:243-246,573-619
-- Licence: MIT
-- Changes: agent positions along the stages of the launch, and a measure that every step decreases
import bench.dist.moe.moe_reduce_rs.Proofs.A2AConsumerRace

/-! Step 2 of the source-level D4 consumer obligations (#187), part 2, item 3
(`Completes`), first step: every step of `A2AConsumerSound.launch` decreases a measure.

- `pos x c`: the position of agent `x` with cursor `c` on its path of stages: `2 * ord p`
  when ready at stage `p`, one less than that of the next stage while waiting on a group,
  and `top x` once finished. A group is resumed at stage `ord p + 1` whatever it reads
  (`ord_cont`; `stuck` has the order of the RMW stages).
- `meas s`: the sum over the ten agents of `top x - pos x`.
- `meas_step`: on a configuration that satisfies the run invariants `UInv` and `GInv`, every
  step moves one agent forward and leaves the others, so `meas` decreases.
-/

namespace VeriTile.Bench.MoeReduceRS.A2AConsumerMeasure
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Dist.Frontend.RegionHandoff
open VeriTile.Bench.MoeReduceRS VeriTile.Bench.MoeReduceRS.A2AConsumer
open VeriTile.Bench.MoeReduceRS.A2AConsumerRun VeriTile.Bench.MoeReduceRS.A2AConsumerCta
open VeriTile.Bench.MoeReduceRS.A2AConsumerCuts VeriTile.Bench.MoeReduceRS.A2AConsumerLaunch
open VeriTile.Bench.MoeReduceRS.A2AConsumerProducer VeriTile.Bench.MoeReduceRS.A2AConsumerSound
open VeriTile.Bench.MoeReduceRS.A2AConsumerGuards VeriTile.Bench.MoeReduceRS.A2AConsumerCounter
noncomputable section

/-! ### Positions -/

def ordC : CPC → Nat
  | .start => 0
  | .afterReady => 1
  | .afterArrive => 2
  | .afterGridWait => 3
  | .afterEntry => 4
  | .done => 5

def ordP : PPC → Nat
  | .start => 0
  | .rmw _ => 1
  | .ready => 2
  | .stuck => 1

def ord : PC → Nat
  | .cta s => ordC s
  | .lane i => i
  | .prod s => ordP s

/-- The read result at which a waiting cursor's next stage is read off. -/
def vstar : List (Option MemCell) := [some (lastVal Bool.true)]

def top : Who → Nat
  | .cta _ => 12
  | .lane _ _ => 14
  | .prod _ _ => 6

/-- The position of agent `x` with cursor `c`. -/
def pos (x : Who) : Option (Cursor PC) → Nat
  | none => top x
  | some (.ready p) => 2 * ord p
  | some (.waiting _ _ k) => 2 * ord (k vstar) - 1

/-- Every stage with a group resumes one stage further, for every read result. -/
theorem ord_cont (keep : Bool) (x : Who) (p : PC) (hg : (grpOf keep x p).isSome)
    (vs : List (Option MemCell)) :
    ord ((stagesOf keep x).cont p vs) = ord p + 1 ∧ 2 * ord p + 2 ≤ top x := by
  cases x with
  | cta r =>
    cases p with
    | cta s =>
      cases s <;> simp_all [stagesOf, Stages.embed, ctaStages, grpOf, PC.cta?, cpcCont, cpcGroup, ord,
        ordC, top, oneEvent]
    | _ => simp [grpOf, PC.cta?] at hg
  | lane r t =>
    cases p with
    | lane i =>
      have := lane_lt (r := r) (t := t) (i := i) hg
      exact ⟨rfl, by simp only [ord, top]; omega⟩
    | _ => simp [grpOf, PC.lane?] at hg
  | prod r j =>
    cases p with
    | prod s =>
      have G := prod_groups keep r j
      cases s with
      | start =>
        have h1 : ordP (prodCont .start vs) = 1 := by simp only [prodCont]; split_ifs <;> rfl
        exact ⟨h1, by simp [ord, ordP, top]⟩
      | rmw last =>
        cases last
        · simp [grpOf, G.2.2.1] at hg
        · exact ⟨rfl, by simp [ord, ordP, top]⟩
      | ready => simp [grpOf, G.2.2.2.1] at hg
      | stuck => simp [grpOf, G.2.2.2.2] at hg
    | _ => simp [grpOf] at hg

/-- The position after the segment of stage `p`, run under its invariant: one past the
stage while the agent waits on its group, or `top` when the stage has no group. -/
def segPos (keep : Bool) (x : Who) (p : PC) : Nat :=
  pos x (fixedNext ((stagesOf keep x).cont p) (grpOf keep x p)).cursor

theorem segPos_some (keep : Bool) (x : Who) (p : PC) (hg : (grpOf keep x p).isSome) :
    segPos keep x p = 2 * ord p + 1 := by
  obtain ⟨⟨h, t⟩, e⟩ := Option.isSome_iff_exists.mp hg
  have := (ord_cont keep x p hg vstar).1
  simp only [segPos, e, fixedNext, Next.cursor, pos, this]
  omega

/-- A stage without a group is the last one: the CTA's `done`, the lane's stage 6, or a
producer's finishing stage. -/
theorem seg_last (keep : Bool) (x : Who) (p : PC) {b : BlockState} (hI : Inv keep x p b)
    (hg : grpOf keep x p = none) :
    segPos keep x p = top x ∧ 2 * ord p < top x ∧
      (∀ r, x = .cta r → ord p = 5) ∧ (∀ r t, x = .lane r t → ord p = 6) := by
  have hs : segPos keep x p = top x := by simp [segPos, hg, fixedNext, Next.cursor, pos]
  refine ⟨hs, ?_⟩
  cases x with
  | cta r =>
    cases p with
    | cta s => cases s <;> simp_all [grpOf, PC.cta?, cpcGroup, oneEvent, ord, ordC, top]
    | _ => exact hI.elim
  | lane r t =>
    cases p with
    | lane i =>
      have hi : i ≤ 6 := hI.1
      have h6 : 6 ≤ i := by
        simp [grpOf, PC.lane?, laneGroup] at hg
        simpa [k11Groups] using hg
      simp only [ord, top]
      refine ⟨by omega, ?_, ?_⟩
      · intro r' h; exact Who.noConfusion h
      · intro r' t' _; omega
    | _ => exact hI.elim
  | prod r j =>
    cases p with
    | prod s =>
      refine ⟨?_, ?_, ?_⟩
      · cases s <;> simp [ord, ordP, top]
      · intro r' h; exact Who.noConfusion h
      · intro r' t' h; exact Who.noConfusion h
    | _ => exact hI.elim

/-- The segment moves its agent forward, and does not pass an even position it has not
reached already, except at the end. -/
theorem seg_pos (keep : Bool) (x : Who) (p : PC) {b : BlockState} (hI : Inv keep x p b) :
    2 * ord p < top x ∧ 2 * ord p < segPos keep x p ∧
      (∀ r, x = .cta r → ∀ T, T ≤ 10 → T % 2 = 0 → (T ≤ segPos keep x p ↔ T ≤ 2 * ord p)) ∧
      (∀ r t, x = .lane r t → ∀ T, T ≤ 12 → T % 2 = 0 → (T ≤ segPos keep x p ↔ T ≤ 2 * ord p)) := by
  cases hg : grpOf keep x p with
  | some ht =>
    have hs : (grpOf keep x p).isSome := by rw [hg]; rfl
    have e := segPos_some keep x p hs
    have := (ord_cont keep x p hs []).2
    refine ⟨by omega, by omega, fun _ _ T _ _ => by omega, fun _ _ _ T _ _ => by omega⟩
  | none =>
    obtain ⟨e, hlt, hc, hl⟩ := seg_last keep x p hI hg
    refine ⟨hlt, by omega, fun r hx T hT _ => ?_, fun r t hx T hT _ => ?_⟩
    · have := hc r hx; subst hx; simp only [top] at e; omega
    · have := hl r t hx; subst hx; simp only [top] at e; omega

/-! ### The measure -/

def allWho : List Who :=
  [.cta 0, .cta 1, .lane 0 0, .lane 0 1, .lane 1 0, .lane 1 1, .prod 0 0, .prod 0 1, .prod 1 0, .prod 1 1]

theorem mem_allWho (x : Who) : x ∈ allWho := by
  rcases x with r | ⟨r, t⟩ | ⟨r, j⟩ <;> fin_cases r <;> (try fin_cases t) <;> (try fin_cases j) <;> decide

theorem allWho_nodup : allWho.Nodup := by decide

def cost (s : Config PC) (x : Who) : Nat := top x - pos x (s.pc x.agent)

def meas (s : Config PC) : Nat := (allWho.map (cost s)).sum

theorem sum_lt {l : List Who} (hl : l.Nodup) {f g : Who → Nat} {x : Who} (hx : x ∈ l)
    (hlt : f x < g x) (heq : ∀ y, y ≠ x → f y = g y) : (l.map f).sum < (l.map g).sum := by
  induction l with
  | nil => cases hx
  | cons y l ih =>
    simp only [List.map_cons, List.sum_cons]
    rcases List.mem_cons.mp hx with rfl | hx
    · have : (l.map f).sum = (l.map g).sum := by
        congr 1
        apply List.map_congr_left
        intro z hz
        exact heq z (fun e => (List.nodup_cons.mp hl).1 (e ▸ hz))
      omega
    · have hy : f y = g y := heq y (fun e => (List.nodup_cons.mp hl).1 (e ▸ hx))
      have := ih (List.nodup_cons.mp hl).2 hx
      omega

/-- A step of agent `x` that moves it forward and leaves every other agent decreases `meas`. -/
theorem meas_lt {s u : Config PC} (x : Who) (hlt : cost u x < cost s x)
    (hoth : ∀ y : Who, y ≠ x → u.pc y.agent = s.pc y.agent) : meas u < meas s :=
  sum_lt allWho_nodup (mem_allWho x) hlt (fun y hy => by simp only [cost, hoth y hy])

/-- **Every step decreases the measure.** -/
theorem meas_step {keep : Bool} {w : CellWrites} {s u : Config PC} {ch : Choice} (hu : UInv keep w s)
    (hi : GInv keep s) (st : step (launch keep w) s ch u) : meas u < meas s := by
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
      · have ng : ¬ (stagesOf keep x).guard (.prod .stuck) (s.mem.view (stagesOf keep x).agent) := by
          cases x <;> simp [stagesOf, Stages.embed, PC.cta?, PC.lane?, prodPC, localStages, prodGuard]
        rw [launch_program, (Stages.Exact.not_guard ng).1] at success
        cases success
    have hag : (stagesOf keep x).agent = x.agent := by cases x <;> rfl
    have g : (stagesOf keep x).guard p (s.mem.view (stagesOf keep x).agent) := by
      rw [hag]; exact inv_guard hI
    have hnx : ((launch keep w).program x.agent).next p s.mem =
        fixedNext ((stagesOf keep x).cont p) (grpOf keep x p) := by
      rw [launch_program]; exact (stagesOf_good keep x).next p s.mem g
    obtain ⟨h1, h2, -⟩ := seg_pos keep x p hI
    refine meas_lt x ?_ (fun y hy => ?_)
    · simp only [cost, Function.update_self, hnx, atPC, pos]
      change top x - segPos keep x p < top x - 2 * ord p
      omega
    · exact Function.update_of_ne (fun h => hy (Who.agent_inj h)) _ _
  | @fire a h t k final vs atPC owned events =>
    obtain ⟨x, rfl⟩ := hdom a (by rw [atPC]; exact Option.some_ne_none _)
    have hcur : ∃ p, grpOf keep x p = some (h, t) ∧ k = (stagesOf keep x).cont p ∧
        ∀ c, c.IsBarrier → Trace.arrivals s.trace x.agent c = arrOf x p c := by
      have := harr x; rw [atPC] at this; exact this
    obtain ⟨p, hg, rfl, -⟩ := hcur
    have hs : (grpOf keep x p).isSome := by rw [hg]; rfl
    obtain ⟨e1, hle⟩ := ord_cont keep x p hs vs
    have e2 := (ord_cont keep x p hs vstar).1
    refine meas_lt x ?_ (fun y hy => ?_)
    · simp only [cost, Function.update_self, atPC, pos, e1, e2]
      omega
    · exact Function.update_of_ne (fun h => hy (Who.agent_inj h)) _ _
  | deliver outstanding _ _ _ _ _ _ =>
    rw [hpend] at outstanding
    simp at outstanding

#axiomsClean ord_cont
#axiomsClean seg_pos
#axiomsClean meas_step

end
end VeriTile.Bench.MoeReduceRS.A2AConsumerMeasure
