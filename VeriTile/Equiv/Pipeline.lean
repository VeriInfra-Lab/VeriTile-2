import VeriTile.Equiv.Judgment
import VeriTile.Dist.Protocol.RingQueue
import VeriTile.TileLang.DSL.Syntax
import VeriTile.TileLang.DSL.Loops
import VeriTile.TileLang.DSL.Elab
import VeriTile.TileLang.Erase
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! V1.7 (#243): software pipelining and warp specialization over a bounded
ring queue.

* `pipeline` proves that every positive-stage realization of `RingQueue.body`
  (for arbitrary `q.items` and `q.width`, with `0 < q.stages` carried by
  `RingQueue`) satisfying launch soundness, accessibility, initialization,
  reuse waits, and epoch parity is `Safe`, `Completes`, and is `DistEquiv` on
  `ringOutputs` to the single-agent `sequentialLoop`. Non-empty observation
  (`0 < q.items`, `0 < q.width`) is witnessed by concrete clients such as
  `pipelinePremises`.
* `stageModulus_not_equiv` proves that replacing epoch parity (`e % 2`) with
  stage modulus (`e % num_stages`) violates `UsesEpochBit` and fails `DistEquiv`
  for every `num_stages ≥ 1` with `num_stages ≠ 2` (while `stageModulusOf_two_equiv`
  shows that `num_stages = 2` is the sole modulus value where equivalence holds).
* `pipelinedRing_equiv` and `wsRing_equiv` instantiate `pipeline` for every
  `num_stages ≥ 1` on hand-written bounded ring models (`pipelinedRing`,
  `wsRing`). Separately, `pipelinedLoopProgram_form` and
  `wsPipelineProgram_project` check syntactic TileLang loop-form extraction
  (`Program.loops`, `LoopForm.erasePipelining`) and two-role projection
  (`Program.project`); the TileLang lowering / `Realizes` relation from those
  quoted programs to the ring models is not proved here. -/

namespace VeriTile.Equiv.Optimization
open Triton Dist

open Dist.Protocol

/-- Sequential source loop: finish each item's owned output tile before the
next item. Only public output cells are compared to the pipelined execution. -/
def sequentialLoop (q : RingQueue) (a : Agent) : Option (List Instr) :=
  if a = q.consumer then some ((List.finRange q.items).flatMap fun i =>
    (List.finRange q.width).map fun k => store (q.address (.output i k)) (q.value i k))
  else none

def ringOutputs (q : RingQueue) (m : Addr → MemCell) (i : Fin q.items) (k : Fin q.width) :
    MemCell := m (q.address (.output i k))

/-! ### Helper lemmas for cell folds and single-agent pure-store programs -/

namespace PipelineProof

private theorem foldl_put_other {α : Type} (w : CellWrites) (f : α → Addr) (g : α → MemCell)
    (p : Addr) (xs : List α) (h : ∀ x ∈ xs, f x ≠ p) (m : DistState) :
    (xs.foldl (fun acc x => w.put acc (f x) (g x)) m).cell p = m.cell p := by
  induction xs generalizing m with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.foldl_cons]
    rw [ih (fun y hy => h y (List.mem_cons_of_mem x hy)),
      w.read_other m (f x) p (g x) (h x List.mem_cons_self).symm]

private theorem foldl_put_mem {α : Type} (w : CellWrites) (f : α → Addr) (g : α → MemCell)
    (hinj : Function.Injective f) (xs : List α) (hnd : xs.Nodup)
    (x₀ : α) (hmem : x₀ ∈ xs) (m : DistState) :
    (xs.foldl (fun acc x => w.put acc (f x) (g x)) m).cell (f x₀) = g x₀ := by
  induction xs generalizing m with
  | nil => cases hmem
  | cons x xs ih =>
    rw [List.nodup_cons] at hnd
    simp only [List.foldl_cons]
    rcases List.mem_cons.mp hmem with rfl | htl
    · rw [foldl_put_other w f g (f x₀) xs (fun y hy eq => hnd.1 (hinj eq ▸ hy)), w.read_same]
    · exact ih hnd.2 htl (w.put m (f x) (g x))

private theorem foldl_pairs_other (w : CellWrites) (p : Addr) (xs : List (Addr × MemCell))
    (h : ∀ pv ∈ xs, pv.1 ≠ p) (m : DistState) :
    (xs.foldl (fun acc pv => w.put acc pv.1 pv.2) m).cell p = m.cell p :=
  foldl_put_other w Prod.fst Prod.snd p xs h m

private theorem foldl_pairs_mem (w : CellWrites) (xs : List (Addr × MemCell))
    (hnd : (xs.map Prod.fst).Nodup) (p : Addr) (v : MemCell) (hmem : (p, v) ∈ xs)
    (m : DistState) :
    (xs.foldl (fun acc pv => w.put acc pv.1 pv.2) m).cell p = v := by
  induction xs generalizing m with
  | nil => cases hmem
  | cons pv rest ih =>
    simp only [List.map_cons, List.nodup_cons] at hnd
    simp only [List.foldl_cons]
    rcases List.mem_cons.mp hmem with rfl | htl
    · rw [foldl_pairs_other w p rest
        (fun q hq eq => hnd.1 (eq ▸ List.mem_map.mpr ⟨q, hq, rfl⟩)),
        w.read_same]
    · exact ih hnd.2 htl (w.put m pv.1 pv.2)

/-- Every public output cell of `q.sequential w s` holds `q.value i k`. -/
theorem ringOutputs_sequential (q : RingQueue) (w : CellWrites) (s : DistState) :
    ringOutputs q (q.sequential w s).cell = fun i k => q.value i k := by
  funext i₀ k₀
  let p := q.address (.output i₀ k₀)
  let stepItem : DistState → Fin q.items → DistState := fun mem i =>
    let j := q.slot i
    let cells := List.finRange q.width
    let bit := MemCell.of .nat (q.epoch i % 2)
    let m₁ := cells.foldl (fun m k => w.put m (q.address (.slot j k)) (q.value i k)) mem
    let m₂ := w.put m₁ (q.address (.full j)) bit
    let m₃ := cells.foldl (fun m k => w.put m (q.address (.output i k)) (q.value i k)) m₂
    w.put m₃ (q.address (.empty j)) bit
  have hother : ∀ (i : Fin q.items) (m : DistState), i ≠ i₀ → (stepItem m i).cell p = m.cell p := by
    intro i m hne
    dsimp only [stepItem]
    rw [w.read_other _ _ p _ (fun h => by cases q.disjoint h)]
    rw [foldl_put_other w (fun k => q.address (.output i k)) (fun k => q.value i k) p _
      (fun k _ h => hne (by cases q.disjoint h; rfl))]
    rw [w.read_other _ _ p _ (fun h => by cases q.disjoint h)]
    exact foldl_put_other w (fun k => q.address (.slot (q.slot i) k)) (fun k => q.value i k) p _
      (fun k _ h => by cases q.disjoint h) m
  have hsame : ∀ (m : DistState), (stepItem m i₀).cell p = q.value i₀ k₀ := by
    intro m
    dsimp only [stepItem]
    rw [w.read_other _ _ p _ (fun h => by cases q.disjoint h)]
    exact foldl_put_mem w (fun k => q.address (.output i₀ k)) (fun k => q.value i₀ k)
      (fun k₁ k₂ h => by cases q.disjoint h; rfl)
      (List.finRange q.width) (List.nodup_finRange q.width) k₀ (List.mem_finRange k₀) _
  have go : ∀ (is : List (Fin q.items)) (m : DistState),
      is.Nodup → i₀ ∈ is → (is.foldl stepItem m).cell p = q.value i₀ k₀ := by
    intro is
    induction is with
    | nil => intro _ _ h; cases h
    | cons i rest ih =>
      intro m hnd hmem
      rw [List.nodup_cons] at hnd
      simp only [List.foldl_cons]
      rcases List.mem_cons.mp hmem with rfl | htl
      · have hpres : ∀ (js : List (Fin q.items)) (m' : DistState),
            (∀ j ∈ js, j ≠ i₀) → (js.foldl stepItem m').cell p = m'.cell p := by
          intro js
          induction js with
          | nil => intro _ _; rfl
          | cons j js ihj =>
            intro m' hne
            simp only [List.foldl_cons]
            rw [ihj _ (fun x hx => hne x (List.mem_cons_of_mem j hx)),
              hother j m' (hne j List.mem_cons_self)]
        rw [hpres rest _ (fun j hj eq => hnd.1 (eq ▸ hj)), hsame m]
      · exact ih (stepItem m i) hnd.2 htl
  exact go (List.finRange q.items) s (List.nodup_finRange q.items) (List.mem_finRange i₀)

/-- Address-value pairs written by `sequentialLoop q`. -/
def seqPairs (q : RingQueue) : List (Addr × MemCell) :=
  (List.finRange q.items).flatMap fun i =>
    (List.finRange q.width).map fun k => (q.address (.output i k), q.value i k)

def singleStores (a : Agent) (xs : List (Addr × MemCell)) (b : Agent) : Option (List Instr) :=
  if b = a then some (xs.map fun pv => store pv.1 pv.2) else none

theorem sequentialLoop_eq_singleStores (q : RingQueue) :
    sequentialLoop q = singleStores q.consumer (seqPairs q) := by
  funext b
  simp only [sequentialLoop, singleStores, seqPairs]
  split
  · simp [List.map_flatMap, List.map_map]; rfl
  · rfl

theorem seqPairs_mem (q : RingQueue) (i : Fin q.items) (k : Fin q.width) :
    (q.address (.output i k), q.value i k) ∈ seqPairs q := by
  simp only [seqPairs, List.mem_flatMap, List.mem_map]
  exact ⟨i, List.mem_finRange i, k, List.mem_finRange k, rfl⟩

theorem seqPairs_nodup (q : RingQueue) : ((seqPairs q).map Prod.fst).Nodup := by
  have hmap : (seqPairs q).map Prod.fst =
      (List.finRange q.items).flatMap fun i =>
        (List.finRange q.width).map fun k => q.address (.output i k) := by
    simp [seqPairs, List.map_flatMap, List.map_map]; rfl
  rw [hmap, List.nodup_flatMap]
  refine ⟨fun i _ => (List.nodup_finRange q.width).map fun k₁ k₂ h => by cases q.disjoint h; rfl, ?_⟩
  refine (List.nodup_finRange q.items).imp_of_mem fun {i₁ i₂} _ _ hne p hp₁ hp₂ => ?_
  rw [List.mem_map] at hp₁ hp₂
  obtain ⟨k₁, _, rfl⟩ := hp₁
  obtain ⟨k₂, _, eq⟩ := hp₂
  cases q.disjoint eq
  exact hne rfl

private def readyBit (cur : Option (Cursor (List Instr))) : Nat :=
  match cur with
  | some (.ready _) => 1
  | _ => 0

private def storeInstrs (xs : List (Addr × MemCell)) : List Instr :=
  xs.map fun pv => store pv.1 pv.2

private structure SeqInv {P : Type} (env : Launch P) (a : Agent) (s : DistState)
    (xs : List (Addr × MemCell)) (c : Config (List Instr)) (rem : List (Addr × MemCell)) : Prop where
  pending : c.pending = []
  history : ∀ x ∈ c.history, x.program? = some a ∧
    (x = .segment a ∅ ∅ ∨ ∃ p v, x = .issued a ⟨a, .access .store p .plain, .store v⟩)
  outside : ∀ b, b ≠ a → c.pc b = none
  mem : ∃ done, xs = done ++ rem ∧ c.mem = done.foldl (fun m pv => env.cells.put m pv.1 pv.2) s
  cursor : (c.pc a = none ∧ rem = []) ∨
    c.pc a = some (.ready (storeInstrs rem)) ∨
    ∃ p v rest, rem = (p, v) :: rest ∧
      c.pc a = some (.waiting ⟨a, .access .store p .plain, .store v⟩ [] (fun _ => storeInstrs rest))

private def seqWeight (c : Config (List Instr)) (a : Agent) (rem : List (Addr × MemCell)) : Nat :=
  2 * rem.length + readyBit (c.pc a)

private theorem SeqInv.free {P : Type} {env : Launch P} {a : Agent} {s : DistState}
    {xs : List (Addr × MemCell)} {c : Config (List Instr)} {rem : List (Addr × MemCell)}
    (inv : SeqInv env a s xs c rem) (p : Addr) : ¬ InFlight c.trace p := by
  rintro ⟨t, pos, _⟩
  have hz : c.trace.countP (fun x => decide (x.2 = .initiate t)) = 0 := by
    apply List.countP_eq_zero.mpr
    intro x hx
    obtain ⟨o, ho, ev⟩ := List.mem_filterMap.mp hx
    rcases (inv.history o ho).2 with rfl | ⟨q, v, rfl⟩
    · simp [Occurrence.event?] at ev
    · simp only [Occurrence.event?, Option.some.injEq] at ev
      subst ev
      simp
  simp [Transfer.pending, hz] at pos

private theorem SeqInv.init {P : Type} (env : Launch P) (a : Agent) (s : DistState)
    (xs : List (Addr × MemCell)) :
    SeqInv env a s xs ((launch env (singleStores a xs)).initial s) xs where
  pending := rfl
  history := by simp [Launch.initial]
  outside := fun b hb => by simp [Launch.initial, launch, singleStores, hb]
  mem := ⟨[], rfl, rfl⟩
  cursor := .inr (.inl (by simp [Launch.initial, launch, singleStores, storeInstrs]))

private theorem SeqInv.step {P : Type} {env : Launch P} {a : Agent} {s : DistState}
    {xs : List (Addr × MemCell)} {c t : Config (List Instr)} {rem : List (Addr × MemCell)}
    {ch : Choice} (inv : SeqInv env a s xs c rem)
    (mv : VeriTile.Dist.step (launch env (singleStores a xs)) c ch t) :
    ∃ rem', SeqInv env a s xs t rem' ∧ seqWeight t a rem' + 1 = seqWeight c a rem := by
  cases mv with
  | @segment b pc seg mem atPC hcode _ _ success =>
    change seg = idleSegment b at hcode
    subst hcode
    by_cases hba : b = a
    swap
    · simp [inv.outside b hba] at atPC
    subst b
    rcases inv.cursor with ⟨hn, _⟩ | hr | ⟨p, v, rest, _, hw⟩
    · simp [hn] at atPC
    swap
    · simp [hw] at atPC
    rw [hr] at atPC
    cases atPC
    obtain rfl : c.mem = mem := Option.some.inj success
    refine ⟨rem, ?_, ?_⟩
    · refine ⟨inv.pending, ?_, ?_, inv.mem, ?_⟩
      · intro x hx
        rcases List.mem_append.mp hx with old | new
        · exact inv.history x old
        · rw [List.mem_singleton.mp new]; exact ⟨rfl, .inl rfl⟩
      · intro d hd; simp [Function.update_of_ne hd, inv.outside d hd]
      · cases rem with
        | nil => exact .inl ⟨by simp [storeInstrs, launch, nextAction, Next.cursor], rfl⟩
        | cons pv rest =>
          exact .inr (.inr ⟨pv.1, pv.2, rest, rfl,
            by simp [storeInstrs, launch, store, nextAction, Next.cursor]⟩)
    · unfold seqWeight
      rw [hr]
      cases rem <;> simp [storeInstrs, launch, store, nextAction, Next.cursor, readyBit]
  | @fire b h es k final values atPC _ events =>
    by_cases hba : b = a
    swap
    · simp [inv.outside b hba] at atPC
    subst b
    rcases inv.cursor with ⟨hn, _⟩ | hr | ⟨p, v, rest, hrem, hw⟩
    · simp [hn] at atPC
    · simp [hr] at atPC
    rw [hw] at atPC
    cases atPC
    cases events with
    | cons _ _ _ fire tail =>
      cases tail
      cases fire
      obtain ⟨done, hxs, hmem⟩ := inv.mem
      refine ⟨rest, ?_, ?_⟩
      · refine ⟨inv.pending, ?_, ?_, ?_, .inr (.inl (by simp))⟩
        · intro x hx
          rcases List.mem_append.mp hx with old | new
          · exact inv.history x old
          · rw [List.mem_singleton.mp new]; exact ⟨rfl, .inr ⟨p, v, rfl⟩⟩
        · intro d hd; simp [Function.update_of_ne hd, inv.outside d hd]
        · refine ⟨done ++ [(p, v)], ?_, ?_⟩
          · rw [hxs, hrem, List.append_assoc]; rfl
          · rw [List.foldl_append, ← hmem]; rfl
      · unfold seqWeight
        rw [hw, hrem]
        simp [readyBit]
        omega
  | deliver outstanding => simp [inv.pending] at outstanding

private theorem SeqInv.run {P : Type} {env : Launch P} {a : Agent} {s : DistState}
    {xs : List (Addr × MemCell)} {c f : Config (List Instr)} {sched : Schedule}
    (r : Run (launch env (singleStores a xs)) c sched f) {rem : List (Addr × MemCell)}
    (inv : SeqInv env a s xs c rem) : ∃ rem', SeqInv env a s xs f rem' := by
  induction r generalizing rem with
  | nil => exact ⟨rem, inv⟩
  | cons mv _ ih =>
    obtain ⟨rem', inv', _⟩ := inv.step mv
    exact ih inv'

private theorem SeqInv.progress {P : Type} {env : Launch P} {a : Agent} {s : DistState}
    {xs : List (Addr × MemCell)} (hacc : ∀ pv ∈ xs, AccessibleAt env.symm a pv.1)
    {c : Config (List Instr)} {rem : List (Addr × MemCell)} (inv : SeqInv env a s xs c rem)
    {b : Agent} {cur : Cursor (List Instr)} (hat : c.pc b = some cur) :
    ∃ t, VeriTile.Dist.step (launch env (singleStores a xs)) c (.agent b) t := by
  by_cases hba : b = a
  swap
  · simp [inv.outside b hba] at hat
  subst b
  rcases inv.cursor with ⟨hn, _⟩ | hr | ⟨p, v, rest, hrem, hw⟩
  · simp [hn] at hat
  · exact ⟨_, .segment (seg := idleSegment a) hr rfl rfl (by simp [idleSegment]) rfl⟩
  · obtain ⟨done, hxs, _⟩ := inv.mem
    have hmem : (p, v) ∈ xs := by rw [hxs, hrem]; simp
    refine ⟨_, .fire (t := []) hw (by simp [withinSelf])
      (.cons ?_ (fun _ q _ _ => inv.free q) ?_ (.store a p .plain v) (.nil _))⟩
    · intro k q m hm
      simp [Event.accesses] at hm
      rw [hm.2.1]
      exact hacc (p, v) hmem
    · simp [PendingFence, inv.pending]

private theorem SeqInv.finish {P : Type} {env : Launch P} {a : Agent} {s : DistState}
    {xs : List (Addr × MemCell)} (hacc : ∀ pv ∈ xs, AccessibleAt env.symm a pv.1) :
    ∀ n (c : Config (List Instr)) rem, seqWeight c a rem = n → SeqInv env a s xs c rem →
      ∃ sched g, Run (launch env (singleStores a xs)) c sched g ∧ Complete g := by
  intro n
  induction n using Nat.strong_induction_on with
  | _ n ih =>
    intro c rem hw inv
    by_cases done : ∀ b, c.pc b = none
    · exact ⟨[], c, .nil _, done, by simp [inv.pending]⟩
    simp only [not_forall] at done
    obtain ⟨b, hb⟩ := done
    obtain ⟨cur, hcur⟩ := Option.ne_none_iff_exists'.mp hb
    obtain ⟨t, mv⟩ := inv.progress hacc hcur
    obtain ⟨rem', inv', dec⟩ := inv.step mv
    obtain ⟨sched, g, run, comp⟩ := ih _ (by omega) t rem' rfl inv'
    exact ⟨_, g, .cons mv run, comp⟩

/-- Outcome of any single-agent pure-store client launch. -/
theorem singleStores_outcome {P : Type} (env : Launch P) (a : Agent) (s : DistState)
    (xs : List (Addr × MemCell))
    (hdim : ∀ c, a.cta? = some c → c.pid.length = env.gridRank c.rank)
    (hacc : ∀ pv ∈ xs, AccessibleAt env.symm a pv.1) :
    Outcome (launch env (singleStores a xs)) s
      (fun final => final = xs.foldl (fun m pv => env.cells.put m pv.1 pv.2) s) := by
  have hsound : SoundLaunch (launch env (singleStores a xs)) := by
    refine launch_sound env (singleStores a xs) ?_ (launch_rosters env (singleStores a xs) ?_)
    · intro b c active hc
      simp only [singleStores] at active
      split at active
      · rename_i eq; subst eq; exact hdim c hc
      · cases active
    · intro b entry active
      simp only [singleStores] at active
      split at active
      · cases active
        simp [BarrierFreeCode, List.all_map, store, touchesBarrier]
      · cases active
  have hinit := SeqInv.init env a s xs
  have hreach : ∀ sched f, Run (launch env (singleStores a xs))
      ((launch env (singleStores a xs)).initial s) sched f → ∃ rem, SeqInv env a s xs f rem :=
    fun _ _ r => SeqInv.run r hinit
  have hdrf : DRF (launch env (singleStores a xs)) s := by
    intro sched f r
    obtain ⟨rem, inv⟩ := hreach sched f r
    rintro ⟨i, j, x, y, p, k, k', m, m', lt, hx, hy, _, _, _, _, nhb⟩
    exact nhb (Relation.TransGen.single ⟨x, y, hx, hy, lt,
      Or.inl ⟨a, (inv.history x (List.mem_of_getElem? hx)).1,
        (inv.history y (List.mem_of_getElem? hy)).1⟩⟩)
  refine ⟨⟨⟨hsound, hdrf, ?_⟩, ?_⟩, ?_⟩
  · intro sched f r fault
    obtain ⟨rem, inv⟩ := hreach sched f r
    rcases fault with ⟨b, cur, hcur, stuck, _⟩ | ⟨o, ho, _⟩
    · exact stuck (inv.progress hacc hcur)
    · simp [inv.pending] at ho
  · intro sched f r done
    obtain ⟨rem, inv⟩ := hreach sched f r
    have hrem : rem = [] := by
      rcases inv.cursor with ⟨_, h⟩ | hr | ⟨_, _, _, _, hw⟩
      · exact h
      · simp [done.1 a] at hr
      · simp [done.1 a] at hw
    obtain ⟨donePairs, hxs, hmem⟩ := inv.mem
    rw [hrem, List.append_nil] at hxs
    subst hxs
    exact hmem
  · obtain ⟨sched, g, run, comp⟩ := SeqInv.finish hacc _ _ _ rfl hinit
    exact ⟨sched, g, run, comp, hdrf sched g run⟩

/-- Outcome of `launch l (sequentialLoop q)` when `q.consumer` satisfies `l`'s
CTA-dimension requirement and can access all output cells. -/
theorem sequentialLoop_outcome {P : Type} (q : RingQueue) (l : Launch P) (s : DistState)
    (hdim : ∀ c, q.consumer.cta? = some c → c.pid.length = l.gridRank c.rank)
    (hacc : ∀ i k, AccessibleAt l.symm q.consumer (q.address (.output i k))) :
    Outcome (launch l (sequentialLoop q)) s
      (fun final => final = (seqPairs q).foldl (fun m pv => l.cells.put m pv.1 pv.2) s) := by
  rw [sequentialLoop_eq_singleStores]
  refine singleStores_outcome l q.consumer s (seqPairs q) hdim ?_
  intro pv hpv
  simp only [seqPairs, List.mem_flatMap, List.mem_map] at hpv
  obtain ⟨i, _, k, _, rfl⟩ := hpv
  exact hacc i k

theorem ringOutputs_seqPairs (q : RingQueue) (w : CellWrites) (s : DistState) :
    ringOutputs q ((seqPairs q).foldl (fun m pv => w.put m pv.1 pv.2) s).cell =
      fun i k => q.value i k := by
  funext i k
  exact foldl_pairs_mem w (seqPairs q) (seqPairs_nodup q) (q.address (.output i k)) (q.value i k)
    (seqPairs_mem q i k) s

end PipelineProof

/-- Signed (#243, owner list 63 item 3, 2026-12-21; FrozenStatements row 460).
Every positive stage count is permitted (`0 < q.stages` is carried by
`RingQueue`). Holds for arbitrary `q.items` and `q.width`; non-empty
observation is witnessed by concrete clients such as `pipelinePremises`. The
source front end owes the `Realizes` link to the concrete ring, including both
handshakes. The result holds on the hand-written ring model `RingQueue`; the lowering from
TileLang source (`T.Pipelined`, `T.ws`) to the ring model is not proved. -/
theorem pipeline (q : RingQueue) (l : Launch P) (s : DistState)
    (sound : SoundLaunch l) (code : Realizes l q.body)
    (accessible : q.AccessibleIn l.symm) (init : q.Initialized s)
    (reuse : q.WaitsOnReuse) (bits : q.UsesEpochBit) :
    let sequential := launch l (sequentialLoop q)
    Safe l s ∧ Completes l s ∧ Safe sequential s ∧ Completes sequential s ∧
      DistEquiv l sequential s (ringOutputs q) := by
  have hring : Outcome l s (fun final => final = q.sequential l.cells s) :=
    RingQueue.ringQueue_correct q l s sound code accessible init reuse bits
  have hdimC : ∀ c, q.consumer.cta? = some c → c.pid.length = l.gridRank c.rank := by
    intro c hc
    obtain ⟨encode, hstart, _⟩ := code
    have hsome : (l.start q.consumer).isSome := by
      rw [hstart q.consumer]
      simp [RingQueue.body, q.different.symm]
    exact sound.pidLength q.consumer c hsome hc
  have hseq : Outcome (launch l (sequentialLoop q)) s
      (fun final => final = (PipelineProof.seqPairs q).foldl (fun m pv => l.cells.put m pv.1 pv.2) s) :=
    PipelineProof.sequentialLoop_outcome q l s hdimC (fun i k => (accessible (.output i k)).1)
  refine ⟨hring.1.1, hring.2, hseq.1.1, hseq.2, ?_⟩
  intro out
  constructor
  · rintro ⟨sched, final, run, done, rfl⟩
    obtain ⟨sSched, sFinal, sRun, sDone, _⟩ := hseq.2
    refine ⟨sSched, sFinal, sRun, sDone, ?_⟩
    rw [hseq.1.2 sSched sFinal sRun sDone, hring.1.2 sched final run done,
      PipelineProof.ringOutputs_seqPairs, PipelineProof.ringOutputs_sequential]
  · rintro ⟨sSched, sFinal, sRun, sDone, rfl⟩
    obtain ⟨sched, final, run, done, _⟩ := hring.2
    refine ⟨sched, final, run, done, ?_⟩
    rw [hring.1.2 sched final run done, hseq.1.2 sSched sFinal sRun sDone,
      PipelineProof.ringOutputs_sequential, PipelineProof.ringOutputs_seqPairs]

#axiomsClean pipeline

/--
info: Trust assumptions used by VeriTile.Equiv.Optimization.pipeline:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Equiv.Optimization.pipeline

/-- Every premise of the ring statement holds together for ten items, three
stages, one output cell per item and the actual two-agent protocol program. -/
theorem pipelinePremises :
    let q := RingQueue.threeStage
    let l := launch (Examples.exampleEnv Examples.writes) q.body
    let s := RingQueue.threeStageInitial
    0 < q.items ∧ 0 < q.width ∧ SoundLaunch l ∧ Realizes l q.body ∧ q.AccessibleIn l.symm ∧
      q.Initialized s ∧ q.WaitsOnReuse ∧ q.UsesEpochBit ∧
      ringOutputs q (q.sequential l.cells s).cell ⟨9, by decide⟩ ⟨0, by decide⟩ = .of .nat 19 := by
  refine ⟨by decide, by decide, launch_sound _ _ ?_ (launch_rosters _ _ ?_), launch_realizes _ _,
    RingQueue.threeStage_accessible _, fun _ => ⟨rfl, rfl⟩, RingQueue.threeStage_reuse,
    RingQueue.threeStage_bits, ?_⟩
  · intro a c active hc
    simp only [RingQueue.body] at active
    split at active <;> rename_i h
    · subst a; cases hc; rfl
    · split at active
      · rename_i he; subst a; cases hc; rfl
      · cases active
  · intro a entry active
    simp only [RingQueue.body] at active
    split at active
    · cases active; rfl
    · split at active
      · cases active; rfl
      · cases active
  · rfl

/-- Non-vacuity check: `pipeline` applies to `pipelinePremises` (which also
witnesses `0 < q.items`, `0 < q.width`, and a non-trivial output cell). -/
example :
    let q := RingQueue.threeStage
    let l := launch (Examples.exampleEnv Examples.writes) q.body
    let s := RingQueue.threeStageInitial
    let sequential := launch l (sequentialLoop q)
    Safe l s ∧ Completes l s ∧ Safe sequential s ∧ Completes sequential s ∧
      DistEquiv l sequential s (ringOutputs q) :=
  have hp := pipelinePremises
  pipeline _ _ _ hp.2.2.1 hp.2.2.2.1 hp.2.2.2.2.1 hp.2.2.2.2.2.1 hp.2.2.2.2.2.2.1 hp.2.2.2.2.2.2.2.1

/-- With stage modulus in place of epoch parity there is a reachable race,
even though all three slots are distinct. The witness comes from a real Run. -/
example :
    let l := launch (Examples.exampleEnv Examples.writes) RingQueue.stageModulus.body
    ∃ sched final, Run l (l.initial RingQueue.threeStageInitial) sched final ∧ DataRace l final.history :=
  @RingQueue.ParityRace.stageModulus_races

/-! ### Generalized `num_stages ≠ 2` negative theorem -/

/-- Parameterized stage-modulus ring for any positive stage count `stages`.
It uses `3 * stages + 1` items (reaching epoch 3 on slot 0), width 1, and
replaces epoch parity `e % 2` with `e % stages`. At `stages = 3` it is
definitionally identical to `RingQueue.stageModulus`. -/
def stageModulusOf (stages : Nat) (hpos : 0 < stages) : RingQueue where
  stages := stages
  stages_pos := hpos
  items := 3 * stages + 1
  width := 1
  producer := .thread ⟨0, [0]⟩ 0 0
  consumer := .thread ⟨0, [0]⟩ 0 1
  different := by decide
  scope := .cta
  covers := by decide
  address
    | .slot j k => ⟨.shared ⟨0, [0]⟩, ⟨"slot"⟩, k.val * stages + j.val⟩
    | .full j => ⟨.shared ⟨0, [0]⟩, ⟨"full"⟩, j.val⟩
    | .empty j => ⟨.shared ⟨0, [0]⟩, ⟨"empty"⟩, j.val⟩
    | .output i k => ⟨.global 0, ⟨"out"⟩, k.val * (3 * stages + 1) + i.val⟩
  disjoint := by
    intro x y h
    cases x <;> cases y <;> simp_all [Fin.ext_iff]
  value i k := .of .nat (i.val + 10 + 100 * k.val)
  phase e := e % stages
  waitEmpty i := decide (stages ≤ i.val)

namespace StageModulusNegative
open private bumpMem from VeriTile.Dist.Exec

private theorem barrierFree_produce (q : RingQueue) (i : Fin q.items) :
    BarrierFreeCode (q.produce i) := by
  unfold BarrierFreeCode RingQueue.produce
  simp only [List.all_append, Bool.and_eq_true, List.all_map, List.all_cons, List.all_nil,
    and_true]
  refine ⟨⟨?_, ?_⟩, rfl⟩
  · split <;> simp [wait, touchesBarrier, barrierCounter]
  · rw [List.all_eq_true]; intro _ _; rfl

private theorem barrierFree_consume (q : RingQueue) (i : Fin q.items) :
    BarrierFreeCode (q.consume i) := by
  unfold BarrierFreeCode RingQueue.consume
  simp only [List.all_append, Bool.and_eq_true, List.all_map, List.all_cons, List.all_nil,
    and_true]
  refine ⟨⟨rfl, ?_⟩, rfl⟩
  rw [List.all_eq_true]; intro _ _; rfl

private theorem barrierFree_flatMap {α : Type} (xs : List α) (f : α → List Instr)
    (h : ∀ x ∈ xs, BarrierFreeCode (f x)) : BarrierFreeCode (xs.flatMap f) := by
  unfold BarrierFreeCode at h ⊢
  rw [List.all_eq_true]
  intro inst hi
  rw [List.mem_flatMap] at hi
  obtain ⟨x, hx, hix⟩ := hi
  exact List.all_eq_true.mp (h x hx) inst hix

theorem stageModulusOf_other_premises (stages : Nat) (hpos : 0 < stages) :
    let q := stageModulusOf stages hpos
    let l := launch (Examples.exampleEnv Examples.writes) q.body
    let s := RingQueue.threeStageInitial
    0 < q.items ∧ 0 < q.width ∧ SoundLaunch l ∧ Realizes l q.body ∧ q.AccessibleIn l.symm ∧
      q.Initialized s ∧ q.WaitsOnReuse := by
  dsimp only
  refine ⟨by simp [stageModulusOf], by simp [stageModulusOf],
    launch_sound _ _ ?_ (launch_rosters _ _ ?_), launch_realizes _ _, ?_, ?_, ?_⟩
  · intro a c active hc
    simp only [RingQueue.body] at active
    split at active
    · rename_i h; subst a; cases hc; rfl
    · split at active
      · rename_i h; subst a; cases hc; rfl
      · cases active
  · intro a entry active
    simp only [RingQueue.body] at active
    split at active
    · cases active; exact barrierFree_flatMap _ _ (fun i _ => barrierFree_produce _ i)
    · split at active
      · cases active; exact barrierFree_flatMap _ _ (fun i _ => barrierFree_consume _ i)
      · cases active
  · intro c
    cases c <;> simp [stageModulusOf, AccessibleAt, Accessible, Agent.within, Agent.cta?, Agent.rankOf]
  · intro j; exact ⟨rfl, rfl⟩
  · intro i hi; simpa [stageModulusOf] using hi

/-- At `stages = 2`, stage modulus agrees with epoch parity, so `pipeline` applies. -/
theorem stageModulusOf_two_equiv :
    let q := stageModulusOf 2 (by decide)
    let l := launch (Examples.exampleEnv Examples.writes) q.body
    let sequential := launch l (sequentialLoop q)
    q.UsesEpochBit ∧ Safe l RingQueue.threeStageInitial ∧ Completes l RingQueue.threeStageInitial ∧
      Safe sequential RingQueue.threeStageInitial ∧ Completes sequential RingQueue.threeStageInitial ∧
      DistEquiv l sequential RingQueue.threeStageInitial (ringOutputs q) := by
  have hp := stageModulusOf_other_premises 2 (by decide)
  have hbits : (stageModulusOf 2 (by decide)).UsesEpochBit := fun _ => rfl
  exact ⟨hbits, pipeline _ _ _ hp.2.2.1 hp.2.2.2.1 hp.2.2.2.2.1 hp.2.2.2.2.2.1
    hp.2.2.2.2.2.2 hbits⟩

theorem stageModulusOf_not_usesEpochBit (stages : Nat) (hpos : 0 < stages) (hne : stages ≠ 2) :
    ¬ (stageModulusOf stages hpos).UsesEpochBit := by
  intro h
  by_cases h1 : stages = 1
  · subst h1
    have bad := h ⟨1, by simp [stageModulusOf]⟩
    simp [stageModulusOf, RingQueue.epoch] at bad
  · have h3 : 3 ≤ stages := by omega
    have bad := h ⟨2 * stages, by simp [stageModulusOf]; omega⟩
    have he : (stageModulusOf stages hpos).epoch ⟨2 * stages, by simp [stageModulusOf]; omega⟩ = 2 := by
      simp [RingQueue.epoch, stageModulusOf, Nat.mul_div_cancel _ hpos]
    rw [he] at bad
    simp [stageModulusOf, Nat.mod_eq_of_lt (by omega : 2 < stages)] at bad

/-! #### Case `stages = 1`: producer overwrites slot 0 before consumer reads item 0 -/

private def s1Choices : List Agent :=
  let p := (stageModulusOf 1 (by decide)).producer
  let c := (stageModulusOf 1 (by decide)).consumer
  -- Producer: item 0 (2 instrs = 4 steps) + items 1,2,3 (3 instrs each = 6 steps each) + finish (1 step) = 23 steps
  -- Consumer: items 0..3 (wait:2, copy:4, signal:2 = 8 steps each) + finish (1 step) = 33 steps
  List.replicate 23 p ++ List.replicate 33 c

set_option maxRecDepth 10000 in
set_option maxHeartbeats 4000000 in
private theorem stageModulusOf_one_not_equiv :
    let q := stageModulusOf 1 (by decide)
    let l := launch (Examples.exampleEnv Examples.writes) q.body
    let sequential := launch l (sequentialLoop q)
    ¬ DistEquiv l sequential RingQueue.threeStageInitial (ringOutputs q) := by
  dsimp only
  let q := stageModulusOf 1 (by decide)
  let l := launch (Examples.exampleEnv Examples.writes) q.body
  let res := SourceReplay.replay (Examples.exampleEnv Examples.writes) q.body
    (SourceReplay.start (Examples.exampleEnv Examples.writes) q.body RingQueue.threeStageInitial) s1Choices
  have ok : res.isSome := by decide +revert
  have hcheck : (res.map fun w =>
      ((w.1.cfg.pc q.producer).isNone, (w.1.cfg.pc q.consumer).isNone,
        (ringOutputs q w.1.cfg.mem.cell ⟨0, by decide⟩ ⟨0, by decide⟩).readAs .nat)) =
      some (true, true, some 13) := by decide +revert
  cases hres : res with
  | none => simp [hres] at ok
  | some w =>
    simp only [hres, Option.map_some, Option.some.injEq, Prod.mk.injEq,
      Option.isNone_iff_eq_none] at hcheck
    obtain ⟨hpcP, hpcC, hval⟩ := hcheck
    have hcomp : Complete w.1.cfg := by
      refine ⟨fun a => ?_, fun o ho => by rw [w.1.pending] at ho; cases ho⟩
      by_cases hp : a = q.producer
      · subst a; exact hpcP
      by_cases hc : a = q.consumer
      · subst a; exact hpcC
      exact RingQueue.ParityRace.inactivePC w.2 a (by
        change (q.body a).map Cursor.ready = none
        simp [RingQueue.body, hp, hc])
    intro heq
    have hout : CompleteOutput l RingQueue.threeStageInitial (ringOutputs q) (ringOutputs q w.1.cfg.mem.cell) :=
      ⟨_, w.1.cfg, w.2, hcomp, rfl⟩
    obtain ⟨sched, f, run, done, eqf⟩ := (heq _).mp hout
    have hseq := PipelineProof.sequentialLoop_outcome q l RingQueue.threeStageInitial
      (fun c hc => by cases hc; rfl)
      (fun i k => by
        simp [q, stageModulusOf, AccessibleAt, Accessible, Agent.rankOf])
    have hmem := hseq.1.2 sched f run done
    have hobs : ringOutputs q f.mem.cell = fun i k => q.value i k := by
      rw [hmem]; exact PipelineProof.ringOutputs_seqPairs q l.cells RingQueue.threeStageInitial
    have h10 : (ringOutputs q w.1.cfg.mem.cell ⟨0, by decide⟩ ⟨0, by decide⟩).readAs .nat = some 10 := by
      rw [← eqf, hobs]; rfl
    rw [hval] at h10
    cases h10

/-! #### Case `stages = 3`: item 9 overwrites slot 0 before item 6 loads it, then completes -/

private def s3Choices : List Agent :=
  let p := fun n => List.replicate n (stageModulusOf 3 (by decide)).producer
  let c := fun n => List.replicate n (stageModulusOf 3 (by decide)).consumer
  -- Items 0..2: p 4 + c 8; items 3..5: p 6 + c 8; items 6..8 produced (p 18);
  -- consumer passes item 6's wait (c 2); producer runs item 9 and finishes (p 6 + p 1 = p 7);
  -- consumer finishes item 6 (copy+signal = 6) + items 7,8,9 (8 each = 24) + finish (1) = c 31.
  (List.replicate 3 (p 4 ++ c 8)).flatten ++
    (List.replicate 3 (p 6 ++ c 8)).flatten ++ p 18 ++ c 2 ++ p 7 ++ c 31

set_option maxRecDepth 20000 in
set_option maxHeartbeats 8000000 in
private theorem stageModulusOf_three_not_equiv :
    let q := stageModulusOf 3 (by decide)
    let l := launch (Examples.exampleEnv Examples.writes) q.body
    let sequential := launch l (sequentialLoop q)
    ¬ DistEquiv l sequential RingQueue.threeStageInitial (ringOutputs q) := by
  dsimp only
  let q := stageModulusOf 3 (by decide)
  let l := launch (Examples.exampleEnv Examples.writes) q.body
  let res := SourceReplay.replay (Examples.exampleEnv Examples.writes) q.body
    (SourceReplay.start (Examples.exampleEnv Examples.writes) q.body RingQueue.threeStageInitial) s3Choices
  have ok : res.isSome := by decide +revert
  have hcheck : (res.map fun w =>
      ((w.1.cfg.pc q.producer).isNone, (w.1.cfg.pc q.consumer).isNone,
        (ringOutputs q w.1.cfg.mem.cell ⟨6, by decide⟩ ⟨0, by decide⟩).readAs .nat)) =
      some (true, true, some 19) := by decide +revert
  cases hres : res with
  | none => simp [hres] at ok
  | some w =>
    simp only [hres, Option.map_some, Option.some.injEq, Prod.mk.injEq,
      Option.isNone_iff_eq_none] at hcheck
    obtain ⟨hpcP, hpcC, hval⟩ := hcheck
    have hcomp : Complete w.1.cfg := by
      refine ⟨fun a => ?_, fun o ho => by rw [w.1.pending] at ho; cases ho⟩
      by_cases hp : a = q.producer
      · subst a; exact hpcP
      by_cases hc : a = q.consumer
      · subst a; exact hpcC
      exact RingQueue.ParityRace.inactivePC w.2 a (by
        change (q.body a).map Cursor.ready = none
        simp [RingQueue.body, hp, hc])
    intro heq
    have hout : CompleteOutput l RingQueue.threeStageInitial (ringOutputs q) (ringOutputs q w.1.cfg.mem.cell) :=
      ⟨_, w.1.cfg, w.2, hcomp, rfl⟩
    obtain ⟨sched, f, run, done, eqf⟩ := (heq _).mp hout
    have hseq := PipelineProof.sequentialLoop_outcome q l RingQueue.threeStageInitial
      (fun c hc => by cases hc; rfl)
      (fun i k => by
        simp [q, stageModulusOf, AccessibleAt, Accessible, Agent.rankOf])
    have hmem := hseq.1.2 sched f run done
    have hobs : ringOutputs q f.mem.cell = fun i k => q.value i k := by
      rw [hmem]; exact PipelineProof.ringOutputs_seqPairs q l.cells RingQueue.threeStageInitial
    have h16 : (ringOutputs q w.1.cfg.mem.cell ⟨6, by decide⟩ ⟨0, by decide⟩).readAs .nat = some 16 := by
      rw [← eqf, hobs]; rfl
    rw [hval] at h16
    cases h16

/-! #### Case `stages ≥ 4`: permanent deadlock on `empty 0` at epoch 3 (item `3 * stages`) -/

private def emptySignalVal (empty0 : Addr) : Agent × Event → Option Nat
  | (_, .bump ⟨.word p, .set, n, _⟩) => if p == empty0 then some n else none
  | _ => none

private def emptyWaitVal (empty0 : Addr) : Agent × Event → Option Nat
  | (_, .wait (.word p) .eq n _) => if p == empty0 then some n else none
  | _ => none

private theorem scriptTrace_append (a : Agent) (xs ys : List Instr) :
    scriptTrace a (xs ++ ys) = scriptTrace a xs ++ scriptTrace a ys := by
  induction xs with
  | nil => rfl
  | cons i rest ih => cases i <;> simp [scriptTrace, ih]

private theorem scriptTrace_flatMap {α : Type} (a : Agent) (xs : List α) (f : α → List Instr) :
    scriptTrace a (xs.flatMap f) = xs.flatMap (fun x => scriptTrace a (f x)) := by
  induction xs with
  | nil => rfl
  | cons x rest ih => simp [List.flatMap_cons, scriptTrace_append, ih]

private theorem noInit_produce (q : RingQueue) (i : Fin q.items) (a : Agent) (t : Transfer) :
    (a, .initiate t) ∉ scriptTrace a (q.produce i) := by
  unfold RingQueue.produce
  simp only [scriptTrace_append, List.mem_append, not_or]
  refine ⟨⟨?_, ?_⟩, by simp [signal, scriptTrace]⟩
  · split <;> simp [wait, scriptTrace]
  · intro h
    have hmap : ∀ (ks : List (Fin q.width)),
        (a, .initiate t) ∉ scriptTrace a (ks.map fun k => store (q.address (.slot (q.slot i) k)) (q.value i k)) := by
      intro ks
      induction ks with
      | nil => simp [scriptTrace]
      | cons k ks ih =>
        simp only [List.map_cons, store, scriptTrace, List.mem_cons, not_or]
        exact ⟨by simp, ih⟩
    exact hmap _ h

private theorem noInit_consume (q : RingQueue) (i : Fin q.items) (a : Agent) (t : Transfer) :
    (a, .initiate t) ∉ scriptTrace a (q.consume i) := by
  unfold RingQueue.consume
  simp only [scriptTrace_append, List.mem_append, not_or]
  refine ⟨⟨by simp [wait, scriptTrace], ?_⟩, by simp [signal, scriptTrace]⟩
  intro h
  have hmap : ∀ (ks : List (Fin q.width)),
      (a, .initiate t) ∉ scriptTrace a (ks.map fun k => .copy (q.address (.slot (q.slot i) k)) (q.address (.output i k))) := by
    intro ks
    induction ks with
    | nil => simp [scriptTrace]
    | cons k ks ih => simp [scriptTrace, ih]
  exact hmap _ h

private theorem noInit_ringBody (q : RingQueue) (a : Agent) (t : Transfer) :
    (a, .initiate t) ∉ scriptTrace a ((q.body a).getD []) := by
  simp only [RingQueue.body]
  split
  · simp only [Option.getD_some, scriptTrace_flatMap, List.mem_flatMap, not_exists, not_and]
    intro i _; exact noInit_produce q i a t
  · split
    · simp only [Option.getD_some, scriptTrace_flatMap, List.mem_flatMap, not_exists, not_and]
      intro i _; exact noInit_consume q i a t
    · simp [scriptTrace]

private theorem map_val_finRange : ∀ n, (List.finRange n).map Fin.val = List.range n
  | 0 => rfl
  | n + 1 => by
    rw [List.finRange_succ_last, List.map_append, List.map_map, List.map_singleton,
      List.range_succ]
    have hcomp : (Fin.val ∘ Fin.castSucc : Fin n → Nat) = Fin.val := rfl
    rw [hcomp, map_val_finRange n]
    simp

private theorem flatMap_finRange_eq_range {n : Nat} {α : Type} (f : Nat → List α) :
    (List.finRange n).flatMap (fun i => f i.val) = (List.range n).flatMap f := by
  rw [← map_val_finRange n, List.flatMap_map]

private theorem flatMap_mod_nonzero (s m : Nat) (hs : 0 < s) (f : Nat → List Nat) :
    ((List.range (s - 1)).map fun k => m * s + (k + 1)).flatMap
      (fun i => if i % s = 0 then f i else []) = [] := by
  rw [List.flatMap_eq_nil_iff]
  intro i hi
  rw [List.mem_map] at hi
  obtain ⟨k, hk, rfl⟩ := hi
  rw [List.mem_range] at hk
  have hne : (m * s + (k + 1)) % s ≠ 0 := by
    rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt (by omega)]
    omega
  rw [if_neg hne]

private theorem range_four_epochs (s : Nat) (h4 : 4 ≤ s) (f : Nat → List Nat) :
    (List.range (3 * s + 1)).flatMap (fun i => if i % s = 0 then f i else []) =
      f 0 ++ f s ++ f (2 * s) ++ f (3 * s) := by
  have hs : 0 < s := by omega
  have hblock : ∀ m, List.range ((m + 1) * s) =
      List.range (m * s) ++ [m * s] ++ ((List.range (s - 1)).map fun k => m * s + (k + 1)) := by
    intro m
    have hsplit : (m + 1) * s = (m * s + 1) + (s - 1) := by
      rw [Nat.add_mul, Nat.one_mul]; omega
    rw [hsplit, List.range_add, List.range_succ]
    simp only [List.append_assoc]
    congr 2
    apply List.map_congr_left
    intro k _
    omega
  have h3s1 : List.range (3 * s + 1) = List.range (3 * s) ++ [3 * s] := List.range_succ
  rw [h3s1, show 3 * s = (2 + 1) * s by omega, hblock 2,
    show 2 * s = (1 + 1) * s by omega, hblock 1,
    show 1 * s = (0 + 1) * s by omega, hblock 0]
  have hz : ((List.range (s - 1)).map fun k => k + 1).flatMap
      (fun i => if i % s = 0 then f i else []) = [] := by
    rw [List.flatMap_eq_nil_iff]
    intro i hi
    rw [List.mem_map] at hi
    obtain ⟨k, hk, rfl⟩ := hi
    rw [List.mem_range] at hk
    have hne : (k + 1) % s ≠ 0 := by rw [Nat.mod_eq_of_lt (by omega)]; omega
    rw [if_neg hne]
  simp only [List.flatMap_append, List.flatMap_cons, List.flatMap_nil,
    flatMap_mod_nonzero s 1 hs, flatMap_mod_nonzero s 2 hs,
    Nat.zero_mul, List.range_zero, Nat.zero_add, hz,
    Nat.zero_mod, Nat.mul_mod_left, ↓reduceIte,
    List.nil_append, List.append_nil]
  simp only [Nat.one_mul]

private theorem consumer_emptySignals_eq (stages : Nat) (h4 : 4 ≤ stages) :
    let hpos : 0 < stages := by omega
    let q := stageModulusOf stages hpos
    let empty0 := q.address (.empty ⟨0, hpos⟩)
    (scriptTrace q.consumer ((q.body q.consumer).getD [])).filterMap (emptySignalVal empty0) =
      [0, 1, 2, 3] := by
  intro hpos q empty0
  have hne : q.consumer ≠ q.producer := q.different.symm
  simp only [RingQueue.body, hne, if_false, if_true, Option.getD_some, scriptTrace_flatMap,
    List.filterMap_flatMap]
  have hitem : ∀ (i : Fin q.items),
      (scriptTrace q.consumer (q.consume i)).filterMap (emptySignalVal empty0) =
        if i.val % stages = 0 then [i.val / stages % stages] else [] := by
    intro i
    unfold RingQueue.consume
    simp only [scriptTrace_append, List.filterMap_append]
    have hwait : (scriptTrace q.consumer
        [wait (.word (q.address (.full (q.slot i)))) .eq (q.phase (q.epoch i)) (.atomic q.scope .acquire)]).filterMap
        (emptySignalVal empty0) = [] := by
      simp [wait, scriptTrace, emptySignalVal]
    have hcopy : (scriptTrace q.consumer ((List.finRange q.width).map fun k =>
        Instr.copy (q.address (.slot (q.slot i) k)) (q.address (.output i k)))).filterMap
        (emptySignalVal empty0) = [] := by
      simp [q, stageModulusOf, List.finRange_succ, List.finRange_zero, scriptTrace, emptySignalVal]
    rw [hwait, hcopy, List.nil_append, List.nil_append]
    have heq : (q.address (.empty (q.slot i)) == empty0) = decide (i.val % stages = 0) := by
      by_cases hm : i.val % stages = 0
      · have hs : q.slot i = ⟨0, hpos⟩ := Fin.ext hm
        simp [empty0, hs, hm]
      · have hne' : q.address (.empty (q.slot i)) ≠ empty0 := fun h =>
          hm (congrArg Fin.val (RingCell.empty.inj (q.disjoint h)))
        simp [hne', hm]
    simp only [signal, scriptTrace, List.filterMap_cons, List.filterMap_nil, emptySignalVal, heq]
    by_cases hm : i.val % stages = 0 <;> simp [hm, q, stageModulusOf, RingQueue.epoch]
  simp only [hitem]
  have hconv : (List.finRange q.items).flatMap
      (fun i => if i.val % stages = 0 then [i.val / stages % stages] else []) =
      (List.range (3 * stages + 1)).flatMap
      (fun n => if n % stages = 0 then [n / stages % stages] else []) :=
    flatMap_finRange_eq_range (n := 3 * stages + 1)
      (fun n => if n % stages = 0 then [n / stages % stages] else [])
  rw [hconv, range_four_epochs stages h4]
  simp [Nat.div_self hpos, Nat.mul_div_cancel _ hpos,
    Nat.mod_eq_of_lt (by omega : 1 < stages),
    Nat.mod_eq_of_lt (by omega : 2 < stages),
    Nat.mod_eq_of_lt (by omega : 3 < stages)]

private theorem producer_emptyWaits_eq (stages : Nat) (h4 : 4 ≤ stages) :
    let hpos : 0 < stages := by omega
    let q := stageModulusOf stages hpos
    let empty0 := q.address (.empty ⟨0, hpos⟩)
    (scriptTrace q.producer ((q.body q.producer).getD [])).filterMap (emptyWaitVal empty0) =
      [0, 1, 0] := by
  intro hpos q empty0
  simp only [RingQueue.body, if_true, Option.getD_some, scriptTrace_flatMap,
    List.filterMap_flatMap]
  have hitem : ∀ (i : Fin q.items),
      (scriptTrace q.producer (q.produce i)).filterMap (emptyWaitVal empty0) =
        if i.val % stages = 0 then
          if stages ≤ i.val then [(i.val / stages % stages + 1) % 2] else []
        else [] := by
    intro i
    unfold RingQueue.produce
    simp only [scriptTrace_append, List.filterMap_append]
    have hstore : (scriptTrace q.producer ((List.finRange q.width).map fun k =>
        store (q.address (.slot (q.slot i) k)) (q.value i k))).filterMap
        (emptyWaitVal empty0) = [] := by
      simp [q, stageModulusOf, List.finRange_succ, List.finRange_zero, store, scriptTrace, emptyWaitVal]
    have hsig : (scriptTrace q.producer
        [signal (.word (q.address (.full (q.slot i)))) .set (q.phase (q.epoch i)) (.atomic q.scope .release)]).filterMap
        (emptyWaitVal empty0) = [] := by
      simp [signal, scriptTrace, emptyWaitVal]
    rw [hstore, hsig, List.append_nil, List.append_nil]
    have heq : (q.address (.empty (q.slot i)) == empty0) = decide (i.val % stages = 0) := by
      by_cases hm : i.val % stages = 0
      · have hs : q.slot i = ⟨0, hpos⟩ := Fin.ext hm
        simp [empty0, hs, hm]
      · have hne' : q.address (.empty (q.slot i)) ≠ empty0 := fun h =>
          hm (congrArg Fin.val (RingCell.empty.inj (q.disjoint h)))
        simp [hne', hm]
    by_cases hge : stages ≤ i.val
    · have hw : q.waitEmpty i = true := by simp [q, stageModulusOf, hge]
      simp only [hw, if_true, wait, scriptTrace, emptyWaitVal, List.filterMap_cons,
        List.filterMap_nil, heq]
      by_cases hm : i.val % stages = 0 <;> simp [hm, hge, q, stageModulusOf, RingQueue.epoch]
    · have hw : q.waitEmpty i = false := by simp [q, stageModulusOf, hge]
      simp [hw, hge, scriptTrace]
  simp only [hitem]
  have hconv : (List.finRange q.items).flatMap
      (fun i => if i.val % stages = 0 then
        if stages ≤ i.val then [(i.val / stages % stages + 1) % 2] else []
      else []) =
      (List.range (3 * stages + 1)).flatMap
      (fun n => if n % stages = 0 then
        if stages ≤ n then [(n / stages % stages + 1) % 2] else []
      else []) :=
    flatMap_finRange_eq_range (n := 3 * stages + 1)
      (fun n => if n % stages = 0 then
        if stages ≤ n then [(n / stages % stages + 1) % 2] else []
      else [])
  rw [hconv, range_four_epochs stages h4]
  have h0 : ¬ stages ≤ 0 := by omega
  have h2 : stages ≤ 2 * stages := by omega
  have h3 : stages ≤ 3 * stages := by omega
  simp [h0, h2, h3, Nat.div_self hpos, Nat.mul_div_cancel _ hpos,
    Nat.mod_eq_of_lt (by omega : 1 < stages),
    Nat.mod_eq_of_lt (by omega : 2 < stages),
    Nat.mod_eq_of_lt (by omega : 3 < stages)]

/-- Only consumer `signal empty0` events touch `empty0` as writes, and no other
producer/consumer instruction matches `emptySignalVal` or `emptyWaitVal` on the
wrong actor. -/
private theorem body_event_shapes (stages : Nat) (hpos : 0 < stages) :
    let q := stageModulusOf stages hpos
    let empty0 := q.address (.empty ⟨0, hpos⟩)
    ∀ a e, (a, e) ∈ scriptTrace a ((q.body a).getD []) →
      (emptySignalVal empty0 (a, e) ≠ none → a = q.consumer) ∧
      (emptyWaitVal empty0 (a, e) ≠ none → a = q.producer) ∧
      (∀ p m, e = .access .store p m → p ≠ empty0) ∧
      (∀ p m, e = .access .update p m → p ≠ empty0) ∧
      (∀ b, e = .bump b → b.counter = .word empty0 → a = q.consumer ∧ b.op = .set) ∧
      (∀ c cmp n m, e = .wait c cmp n m → c = .word empty0 → cmp = .eq) := by
  intro q empty0 a e hmem
  simp only [RingQueue.body] at hmem
  split at hmem
  · rename_i ha
    subst ha
    simp only [Option.getD_some, scriptTrace_flatMap, List.mem_flatMap] at hmem
    obtain ⟨i, _, hi⟩ := hmem
    unfold RingQueue.produce at hi
    simp only [scriptTrace_append, List.mem_append] at hi
    rcases hi with (hw | hst) | hsig
    · split at hw
      · simp only [wait, scriptTrace, List.mem_singleton, Prod.mk.injEq] at hw
        obtain ⟨_, rfl⟩ := hw
        exact ⟨by simp [emptySignalVal], fun _ => rfl, by simp, by simp, by simp,
          fun _ _ _ _ h _ => by cases h; rfl⟩
      · simp [scriptTrace] at hw
    · have hneS : ∀ k, q.address (.slot (q.slot i) k) ≠ empty0 := fun k eq => by
        cases q.disjoint eq
      have h0w : 0 < q.width := Nat.zero_lt_one
      have hst' : (q.producer, e) ∈ scriptTrace q.producer
          [store (q.address (.slot (q.slot i) ⟨0, h0w⟩)) (q.value i ⟨0, h0w⟩)] := by
        simpa [show q.width = 1 from rfl, List.finRange_succ, List.finRange_zero] using hst
      simp only [store, scriptTrace, List.mem_singleton, Prod.mk.injEq] at hst'
      obtain ⟨_, rfl⟩ := hst'
      refine ⟨by simp [emptySignalVal], fun _ => rfl, ?_, by simp, by simp, by simp⟩
      intro p _ h; cases h; exact hneS ⟨0, h0w⟩
    · simp only [signal, scriptTrace, List.mem_singleton, Prod.mk.injEq] at hsig
      obtain ⟨_, rfl⟩ := hsig
      have hne : q.address (.full (q.slot i)) ≠ empty0 := fun eq => by cases q.disjoint eq
      refine ⟨by simp [emptySignalVal, hne], fun _ => rfl, by simp, by simp, ?_, by simp⟩
      intro b h hb
      cases h
      simp [empty0] at hb
      exact absurd hb hne
  · split at hmem
    · rename_i hne ha
      subst ha
      simp only [Option.getD_some, scriptTrace_flatMap, List.mem_flatMap] at hmem
      obtain ⟨i, _, hi⟩ := hmem
      unfold RingQueue.consume at hi
      simp only [scriptTrace_append, List.mem_append] at hi
      rcases hi with (hw | hcp) | hsig
      · simp only [wait, scriptTrace, List.mem_singleton, Prod.mk.injEq] at hw
        obtain ⟨_, rfl⟩ := hw
        have hneF : q.address (.full (q.slot i)) ≠ empty0 := fun eq => by cases q.disjoint eq
        exact ⟨by simp [emptySignalVal], by simp [emptyWaitVal, hneF], by simp, by simp,
          by simp, fun _ _ _ _ h hc => by cases h; simp [empty0] at hc; exact absurd hc hneF⟩
      · have hneO : ∀ k, q.address (.output i k) ≠ empty0 := fun k eq => by
          cases q.disjoint eq
        have h0w : 0 < q.width := Nat.zero_lt_one
        have hcp' : (q.consumer, e) ∈ scriptTrace q.consumer
            [.copy (q.address (.slot (q.slot i) ⟨0, h0w⟩)) (q.address (.output i ⟨0, h0w⟩))] := by
          simpa [show q.width = 1 from rfl, List.finRange_succ, List.finRange_zero] using hcp
        simp only [scriptTrace, List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq] at hcp'
        rcases hcp' with ⟨_, rfl⟩ | ⟨_, rfl⟩
        · exact ⟨by simp [emptySignalVal], by simp [emptyWaitVal], by simp, by simp, by simp, by simp⟩
        · refine ⟨by simp [emptySignalVal], by simp [emptyWaitVal], ?_, by simp, by simp, by simp⟩
          intro p _ h; cases h; exact hneO ⟨0, h0w⟩
      · simp only [signal, scriptTrace, List.mem_singleton, Prod.mk.injEq] at hsig
        obtain ⟨_, rfl⟩ := hsig
        refine ⟨fun _ => rfl, by simp [emptyWaitVal], by simp, by simp, ?_, by simp⟩
        intro b h _; cases h; exact ⟨rfl, rfl⟩
    · simp [scriptTrace] at hmem

private theorem prefix_filterMap {α β : Type} (f : α → Option β) {xs ys : List α} (h : xs <+: ys) :
    xs.filterMap f <+: ys.filterMap f := by
  obtain ⟨t, rfl⟩ := h
  exact ⟨t.filterMap f, by rw [List.filterMap_append]⟩

private theorem filterMap_eq_filter_of_only {α β : Type} (f : α → Option β) (p : α → Bool)
    (xs : List α) (h : ∀ x ∈ xs, f x ≠ none → p x = true) :
    xs.filterMap f = (xs.filter p).filterMap f := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    have ih' := ih (fun y hy => h y (List.mem_cons_of_mem x hy))
    cases hfx : f x with
    | none =>
      by_cases hpx : p x = true
      · simp [hpx, hfx, ih']
      · have hpf : p x = false := Bool.eq_false_iff.mpr hpx
        simp [hpf, hfx, ih']
    | some b =>
      have hpx : p x = true := h x List.mem_cons_self (by simp [hfx])
      simp [hpx, hfx, ih']

private theorem prefix_snoc_getElem {α : Type} {xs ys : List α} {x : α}
    (h : xs ++ [x] <+: ys) : xs.length < ys.length ∧ ys[xs.length]? = some x := by
  obtain ⟨t, rfl⟩ := h
  refine ⟨by simp, by simp⟩

private theorem run_append {Q : Type} {l : Launch Q} {s t u : Config Q} {xs ys : Schedule}
    (h : Run l s xs t) (k : Run l t ys u) : Run l s (xs ++ ys) u := by
  induction h with
  | nil => exact k
  | cons first _ ih => exact .cons first (ih k)

private theorem nextAction_singleton (a : Agent) (pc : List Instr) (h : Emission) (t : List Emission)
    (k : List (Option MemCell) → List Instr) (eq : nextAction a id pc = .emitGroup h t k) :
    h.actor = a ∧ t = [] := by
  cases pc with
  | nil => cases eq
  | cons i rest => cases i <;> cases eq <;> exact ⟨rfl, rfl⟩

private theorem stageModulusOf_ge4_no_complete (stages : Nat) (h4 : 4 ≤ stages) :
    let hpos : 0 < stages := by omega
    let q := stageModulusOf stages hpos
    let l := launch (Examples.exampleEnv Examples.writes) q.body
    ∀ sched f, Run l (l.initial RingQueue.threeStageInitial) sched f → ¬ Complete f := by
  intro hpos q l
  let empty0 := q.address (.empty ⟨0, hpos⟩)
  let sigs (c : Config (List Instr)) : List Nat := c.trace.filterMap (emptySignalVal empty0)
  let waits (c : Config (List Instr)) : List Nat := c.trace.filterMap (emptyWaitVal empty0)
  let LocalWaiting (c : Config (List Instr)) : Prop :=
    ∀ a h t k, c.pc a = some (.waiting h t k) → h.actor = a ∧ t = []
  have htrace_mem : ∀ {sched f}, Run l (l.initial RingQueue.threeStageInitial) sched f →
      ∀ x ∈ f.trace, x ∈ scriptTrace x.1 ((q.body x.1).getD []) := by
    intro sched f r x hx
    have hpre := script_prefix (noInit_ringBody q) r x.1
    have hxf : x ∈ f.trace.filter (fun y => decide (y.1 = x.1)) :=
      List.mem_filter.mpr ⟨hx, decide_eq_true rfl⟩
    exact hpre.subset hxf
  have hsigs_pref : ∀ {sched f}, Run l (l.initial RingQueue.threeStageInitial) sched f →
      sigs f <+: [0, 1, 2, 3] := by
    intro sched f r
    have heq : sigs f = (f.trace.filter (fun y => decide (y.1 = q.consumer))).filterMap
        (emptySignalVal empty0) :=
      filterMap_eq_filter_of_only _ _ _ fun x hx hne =>
        decide_eq_true ((body_event_shapes stages hpos x.1 x.2 (htrace_mem r x hx)).1 hne)
    rw [heq, ← consumer_emptySignals_eq stages h4]
    exact prefix_filterMap _ (script_prefix (noInit_ringBody q) r q.consumer)
  have hwaits_pref : ∀ {sched f}, Run l (l.initial RingQueue.threeStageInitial) sched f →
      waits f <+: [0, 1, 0] := by
    intro sched f r
    have heq : waits f = (f.trace.filter (fun y => decide (y.1 = q.producer))).filterMap
        (emptyWaitVal empty0) :=
      filterMap_eq_filter_of_only _ _ _ fun x hx hne =>
        decide_eq_true ((body_event_shapes stages hpos x.1 x.2 (htrace_mem r x hx)).2.1 hne)
    rw [heq, ← producer_emptyWaits_eq stages h4]
    exact prefix_filterMap _ (script_prefix (noInit_ringBody q) r q.producer)
  have hinv : ∀ sched f, Run l (l.initial RingQueue.threeStageInitial) sched f →
      LocalWaiting f ∧ f.pending = [] ∧
      f.mem.cell empty0 = .of .nat (if (sigs f).length = 0 then 1 else (sigs f).length - 1) ∧
      (waits f).length ≤ (sigs f).length ∧ (waits f).length ≤ 2 := by
    have go : ∀ {sched1 f1 sched2 f2},
        Run l (l.initial RingQueue.threeStageInitial) sched1 f1 →
        Run l f1 sched2 f2 →
        (LocalWaiting f1 ∧ f1.pending = [] ∧
          f1.mem.cell empty0 = .of .nat (if (sigs f1).length = 0 then 1 else (sigs f1).length - 1) ∧
          (waits f1).length ≤ (sigs f1).length ∧ (waits f1).length ≤ 2) →
        (LocalWaiting f2 ∧ f2.pending = [] ∧
          f2.mem.cell empty0 = .of .nat (if (sigs f2).length = 0 then 1 else (sigs f2).length - 1) ∧
          (waits f2).length ≤ (sigs f2).length ∧ (waits f2).length ≤ 2) := by
      intro sched1 f1 sched2 f2 r1 r2
      induction r2 generalizing sched1 with
      | nil => exact id
      | @cons c mid u ch rest mv rrest ih =>
        intro ⟨hlw, hpend, hcell, hle, hle2⟩
        have rmid : Run l (l.initial RingQueue.threeStageInitial) (sched1 ++ [ch]) mid :=
          run_append r1 (.cons mv (.nil _))
        apply ih rmid
        have hstep : LocalWaiting mid ∧ mid.pending = [] ∧
            mid.mem.cell empty0 = .of .nat (if (sigs mid).length = 0 then 1 else (sigs mid).length - 1) ∧
            (waits mid).length ≤ (sigs mid).length ∧ (waits mid).length ≤ 2 := by
          cases mv with
          | @segment a pc seg mem atPC hcode _ _ success =>
            change seg = idleSegment a at hcode
            subst hcode
            obtain rfl : c.mem = mem := Option.some.inj success
            let midCfg : Config (List Instr) :=
              { c with
                history := c.history ++ [.segment a ((idleSegment a).reads c.mem) ((idleSegment a).writes c.mem)],
                pc := Function.update c.pc a (((l.program a).next pc c.mem).cursor) }
            change LocalWaiting midCfg ∧ midCfg.pending = [] ∧
              midCfg.mem.cell empty0 = .of .nat (if (sigs midCfg).length = 0 then 1 else (sigs midCfg).length - 1) ∧
              (waits midCfg).length ≤ (sigs midCfg).length ∧ (waits midCfg).length ≤ 2
            have hlw' : LocalWaiting midCfg := by
              intro b h t k hpc
              by_cases hba : b = a
              · subst b
                simp only [midCfg, Function.update_self] at hpc
                change (nextAction a id pc).cursor = some (.waiting h t k) at hpc
                cases hn : nextAction a id pc with
                | finish => simp [hn, Next.cursor] at hpc
                | emitGroup h' t' k' =>
                  simp [hn, Next.cursor] at hpc
                  obtain ⟨rfl, rfl, rfl⟩ := hpc
                  exact nextAction_singleton a pc h' t' k' hn
              · exact hlw b h t k (by simpa [midCfg, Function.update_of_ne hba] using hpc)
            have htr : midCfg.trace = c.trace := by
              simp [midCfg, Machine.trace, Occurrence.event?]
            have hs : sigs midCfg = sigs c := by simp [sigs, htr]
            have hw : waits midCfg = waits c := by simp [waits, htr]
            exact ⟨hlw', hpend, by rw [hs]; exact hcell, by rw [hw, hs]; exact hle, by rw [hw]; exact hle2⟩
          | @fire a h es k final values atPC _ events =>
            obtain ⟨hactor, rfl⟩ := hlw a h es k atPC
            let midCfg : Config (List Instr) :=
              { final with pc := Function.update c.pc a (some (.ready (k values))) }
            have rmid' : Run l (l.initial RingQueue.threeStageInitial) (sched1 ++ [.agent a]) midCfg := rmid
            change LocalWaiting midCfg ∧ midCfg.pending = [] ∧
              midCfg.mem.cell empty0 = .of .nat (if (sigs midCfg).length = 0 then 1 else (sigs midCfg).length - 1) ∧
              (waits midCfg).length ≤ (sigs midCfg).length ∧ (waits midCfg).length ≤ 2
            have hlw' : LocalWaiting midCfg := by
              intro b hb tb kb hpc
              by_cases hba : b = a
              · subst b; simp [midCfg, Function.update_self] at hpc
              · exact hlw b hb tb kb (by simpa [midCfg, Function.update_of_ne hba] using hpc)
            cases events with
            | cons _ _ _ fire tail =>
              cases tail
              have htr : midCfg.trace = c.trace ++ [(a, h.event)] := by
                cases fire <;> (simp [midCfg, Machine.trace, Occurrence.event?]; exact hactor)
              have hmemEv : (a, h.event) ∈ scriptTrace a ((q.body a).getD []) :=
                htrace_mem rmid' (a, h.event) (by rw [htr]; simp)
              have hshape := body_event_shapes stages hpos a h.event hmemEv
              have hs_append : sigs midCfg = sigs c ++ [(a, h.event)].filterMap (emptySignalVal empty0) := by
                simp [sigs, htr]
              have hw_append : waits midCfg = waits c ++ [(a, h.event)].filterMap (emptyWaitVal empty0) := by
                simp [waits, htr]
              cases fire with
              | load _ p m =>
                have hs : sigs midCfg = sigs c := by simpa [emptySignalVal] using hs_append
                have hw : waits midCfg = waits c := by simpa [emptyWaitVal] using hw_append
                exact ⟨hlw', hpend, by rw [hs]; exact hcell, by rw [hw, hs]; exact hle, by rw [hw]; exact hle2⟩
              | store _ p m v =>
                have hne : p ≠ empty0 := hshape.2.2.1 p m rfl
                have hs : sigs midCfg = sigs c := by simpa [emptySignalVal] using hs_append
                have hw : waits midCfg = waits c := by simpa [emptyWaitVal] using hw_append
                have hcell' : midCfg.mem.cell empty0 = c.mem.cell empty0 :=
                  l.cells.read_other c.mem p empty0 v hne.symm
                exact ⟨hlw', hpend, by rw [hcell', hs]; exact hcell, by rw [hw, hs]; exact hle, by rw [hw]; exact hle2⟩
              | update _ p m f =>
                have hne : p ≠ empty0 := hshape.2.2.2.1 p m rfl
                have hs : sigs midCfg = sigs c := by simpa [emptySignalVal] using hs_append
                have hw : waits midCfg = waits c := by simpa [emptyWaitVal] using hw_append
                have hcell' : midCfg.mem.cell empty0 = c.mem.cell empty0 :=
                  l.cells.read_other c.mem p empty0 _ hne.symm
                exact ⟨hlw', hpend, by rw [hcell', hs]; exact hcell, by rw [hw, hs]; exact hle, by rw [hw]; exact hle2⟩
              | fence _ m =>
                have hs : sigs midCfg = sigs c := by simpa [emptySignalVal] using hs_append
                have hw : waits midCfg = waits c := by simpa [emptyWaitVal] using hw_append
                exact ⟨hlw', hpend, by rw [hs]; exact hcell, by rw [hw, hs]; exact hle, by rw [hw]; exact hle2⟩
              | wait _ ctr cmp n m old hread henabled =>
                have hs : sigs midCfg = sigs c := by simpa [emptySignalVal] using hs_append
                by_cases hctr : ctr = .word empty0
                · subst hctr
                  have hcmp : cmp = .eq := hshape.2.2.2.2.2 (.word empty0) cmp n m rfl rfl
                  subst hcmp
                  have hval : n = if (sigs c).length = 0 then 1 else (sigs c).length - 1 := by
                    simp [Machine.count?, hcell] at hread
                    cases henabled
                    simpa [List.length_eq_zero_iff] using hread.symm
                  have hw : waits midCfg = waits c ++ [n] := by simpa [emptyWaitVal] using hw_append
                  have hwp := hwaits_pref rmid'
                  rw [hw] at hwp
                  obtain ⟨_, hget⟩ := prefix_snoc_getElem hwp
                  have hcases : (waits c).length = 0 ∨ (waits c).length = 1 ∨ (waits c).length = 2 := by omega
                  rcases hcases with h0 | h1 | h2
                  · rw [h0] at hget; simp at hget; subst hget
                    have hk1 : (sigs c).length = 1 := by
                      by_cases hz : (sigs c).length = 0
                      · simp [hz] at hval
                      · simp [hz] at hval; omega
                    refine ⟨hlw', hpend, by rw [hs]; exact hcell, ?_, ?_⟩ <;> simp [hw, hs, h0, hk1]
                  · rw [h1] at hget; simp at hget; subst hget
                    have hk2 : (sigs c).length = 2 := by
                      have hnz : (sigs c).length ≠ 0 := by omega
                      simp [hnz] at hval; omega
                    refine ⟨hlw', hpend, by rw [hs]; exact hcell, ?_, ?_⟩ <;> simp [hw, hs, h1, hk2]
                  · rw [h2] at hget; simp at hget; subst hget
                    have hnz : (sigs c).length ≠ 0 := by omega
                    simp [hnz] at hval; omega
                · have hw : waits midCfg = waits c := by
                    cases ctr with
                    | word p =>
                      have hne : p ≠ empty0 := fun eq => hctr (by rw [eq])
                      cases cmp <;> simpa [emptyWaitVal, hne] using hw_append
                    | phase _ _ | rendezvous _ | delivered _ =>
                      simpa [emptyWaitVal] using hw_append
                  exact ⟨hlw', hpend, by rw [hs]; exact hcell, by rw [hw, hs]; exact hle, by rw [hw]; exact hle2⟩
              | bump _ b old _ =>
                have hw : waits midCfg = waits c := by simpa [emptyWaitVal] using hw_append
                by_cases hctr : b.counter = .word empty0
                · obtain ⟨_, hop⟩ := hshape.2.2.2.2.1 b rfl hctr
                  cases b with
                  | mk ctr op n m =>
                    simp only at hctr hop
                    subst hctr hop
                    have hs : sigs midCfg = sigs c ++ [n] := by simpa [emptySignalVal] using hs_append
                    have hsp := hsigs_pref rmid'
                    rw [hs] at hsp
                    obtain ⟨hlt, hget⟩ := prefix_snoc_getElem hsp
                    have hn_eq : n = (sigs c).length := by
                      have hcases : (sigs c).length = 0 ∨ (sigs c).length = 1 ∨
                          (sigs c).length = 2 ∨ (sigs c).length = 3 := by simp at hlt; omega
                      rcases hcases with h0 | h1 | h2 | h3 <;>
                        (first | rw [h0] at hget | rw [h1] at hget | rw [h2] at hget | rw [h3] at hget) <;>
                        simp at hget <;> omega
                    have hcell' : midCfg.mem.cell empty0 = .of .nat n := by
                      simp [midCfg, bumpMem, SignalOp.apply, l.cells.read_same]
                    refine ⟨hlw', hpend, ?_, ?_, ?_⟩
                    · simp [hs, hcell', hn_eq]
                    · simp [hw, hs]; omega
                    · rw [hw]; exact hle2
                · have hs : sigs midCfg = sigs c := by
                    cases b with
                    | mk ctr op n m =>
                      cases ctr with
                      | word p =>
                        have hne : p ≠ empty0 := fun eq => hctr (by simp [eq])
                        cases op <;> simpa [emptySignalVal, hne] using hs_append
                      | phase _ _ | rendezvous _ | delivered _ =>
                        simpa [emptySignalVal] using hs_append
                  have hcell' : midCfg.mem.cell empty0 = c.mem.cell empty0 := by
                    cases b with
                    | mk ctr op n m =>
                      cases ctr with
                      | word p =>
                        have hne : p ≠ empty0 := fun eq => hctr (by simp [eq])
                        exact l.cells.read_other c.mem p empty0 _ hne.symm
                      | phase _ _ | rendezvous _ | delivered _ => rfl
                  exact ⟨hlw', hpend, by rw [hcell', hs]; exact hcell, by rw [hw, hs]; exact hle, by rw [hw]; exact hle2⟩
              | discardAdd _ p n m old _ =>
                have hne : p ≠ empty0 := by
                  intro eq
                  subst eq
                  have := (hshape.2.2.2.2.1 ⟨.word empty0, .add, n, m⟩ rfl rfl).2
                  cases this
                have hs : sigs midCfg = sigs c := by simpa [emptySignalVal] using hs_append
                have hw : waits midCfg = waits c := by simpa [emptyWaitVal] using hw_append
                have hcell' : midCfg.mem.cell empty0 = c.mem.cell empty0 :=
                  l.cells.read_other c.mem p empty0 _ hne.symm
                exact ⟨hlw', hpend, by rw [hcell', hs]; exact hcell, by rw [hw, hs]; exact hle, by rw [hw]; exact hle2⟩
              | initiate _ t _ =>
                exact absurd hmemEv (noInit_ringBody q a t)
          | deliver outstanding =>
            simp [hpend] at outstanding
        exact hstep
    intro sched f r
    refine go (.nil _) r ⟨?_, rfl, rfl, Nat.zero_le _, Nat.zero_le 2⟩
    intro a h t k hpc
    change (q.body a).map Cursor.ready = some (.waiting h t k) at hpc
    cases hb : q.body a <;> simp [hb] at hpc
  intro sched f r done
  obtain ⟨_, _, _, _, hle2⟩ := hinv sched f r
  have heq : waits f = (f.trace.filter (fun y => decide (y.1 = q.producer))).filterMap
      (emptyWaitVal empty0) :=
    filterMap_eq_filter_of_only _ _ _ fun x hx hne =>
      decide_eq_true ((body_event_shapes stages hpos x.1 x.2 (htrace_mem r x hx)).2.1 hne)
  rw [heq, script_complete (noInit_ringBody q) r done q.producer,
    producer_emptyWaits_eq stages h4] at hle2
  simp at hle2

private theorem stageModulusOf_ge4_not_equiv (stages : Nat) (h4 : 4 ≤ stages) :
    let hpos : 0 < stages := by omega
    let q := stageModulusOf stages hpos
    let l := launch (Examples.exampleEnv Examples.writes) q.body
    let sequential := launch l (sequentialLoop q)
    ¬ DistEquiv l sequential RingQueue.threeStageInitial (ringOutputs q) := by
  intro hpos q l sequential heq
  have hseq := PipelineProof.sequentialLoop_outcome q l RingQueue.threeStageInitial
    (fun c hc => by cases hc; rfl)
    (fun i k => by
      simp [q, stageModulusOf, AccessibleAt, Accessible, Agent.rankOf])
  obtain ⟨sSched, sFinal, sRun, sDone, _⟩ := hseq.2
  have hsOut : CompleteOutput sequential RingQueue.threeStageInitial (ringOutputs q)
      (ringOutputs q sFinal.mem.cell) := ⟨sSched, sFinal, sRun, sDone, rfl⟩
  obtain ⟨sched, f, run, done, _⟩ := (heq _).mpr hsOut
  exact stageModulusOf_ge4_no_complete stages h4 sched f run done

end StageModulusNegative

/-- #243 negative example (generalized): for EVERY positive `stages ≠ 2`,
replacing epoch parity (`e % 2`) by stage modulus (`e % stages`) violates
`UsesEpochBit` and fails `DistEquiv` against `sequentialLoop` (even though
every other premise of `pipeline` holds; see `StageModulusNegative.stageModulusOf_other_premises`).
At `stages = 1` and `stages = 3`, a real complete run corrupts an output cell
before the consumer reads it; for every `stages ≥ 4`, the producer deadlocks
permanently on `empty 0` at epoch 3 while `sequentialLoop` completes. -/
theorem stageModulus_not_equiv (stages : Nat) (hpos : 0 < stages) (hne : stages ≠ 2) :
    let q := stageModulusOf stages hpos
    let l := launch (Examples.exampleEnv Examples.writes) q.body
    let sequential := launch l (sequentialLoop q)
    ¬ q.UsesEpochBit ∧ ¬ DistEquiv l sequential RingQueue.threeStageInitial (ringOutputs q) := by
  refine ⟨StageModulusNegative.stageModulusOf_not_usesEpochBit stages hpos hne, ?_⟩
  by_cases h1 : stages = 1
  · subst h1; exact StageModulusNegative.stageModulusOf_one_not_equiv
  by_cases h3 : stages = 3
  · subst h3; exact StageModulusNegative.stageModulusOf_three_not_equiv
  · exact StageModulusNegative.stageModulusOf_ge4_not_equiv stages (by omega)

#axiomsClean stageModulus_not_equiv

/--
info: Trust assumptions used by VeriTile.Equiv.Optimization.stageModulus_not_equiv:
  none
-/
#guard_msgs in
#print_trust_assumptions VeriTile.Equiv.Optimization.stageModulus_not_equiv

/-! ### TileLang `T.Pipelined` and `T.ws` connections for all `num_stages ≥ 1`

The theorems below combine two separate checks:
(1) syntactic TileLang AST checks (`Program.loops` / `LoopForm.erasePipelining`
on `pipelinedLoopProgram`, and `Program.project` on the two-role example
`wsPipelineProgram`), and (2) `pipeline` instantiated for every positive
`num_stages ≥ 1` on hand-written bounded ring models (`pipelinedRing`,
`wsRing`). The TileLang lowering / `Realizes` relation connecting the quoted
TileLang programs to `pipelinedRing` or `wsRing` is not proved here. -/

namespace TileLangPipeline

open VeriTile.TileLang

/-- Quoted TileLang `T.Pipelined` program keeping `num_stages = k` symbolic. -/
def pipelinedLoopProgram : Program := tilelang {
  @tilelang.jit def pipelined_copy(A, O): {
    A: T.Tensor([16], T.float32);
    O = T.empty([16], T.float32);
    with T.Kernel(1, threads=64) as bx: {
      S = T.alloc_shared([16], T.float32);
      for i in T.Pipelined(n, num_stages=k): {
        S[i] = A[i];
        O[i] = S[i]
      }
    };
    return O
  }
}

private theorem mul_add_inj {b k₁ k₂ r₁ r₂ : Nat} (hr₁ : r₁ < b) (hr₂ : r₂ < b)
    (h : k₁ * b + r₁ = k₂ * b + r₂) : k₁ = k₂ ∧ r₁ = r₂ := by
  have hb : 0 < b := by omega
  have hdiv : (k₁ * b + r₁) / b = (k₂ * b + r₂) / b := congrArg (· / b) h
  have hmod : (k₁ * b + r₁) % b = (k₂ * b + r₂) % b := congrArg (· % b) h
  rw [Nat.mul_comm k₁ b, Nat.mul_add_div hb, Nat.mul_comm k₂ b, Nat.mul_add_div hb,
    Nat.div_eq_of_lt hr₁, Nat.div_eq_of_lt hr₂, Nat.add_zero, Nat.add_zero] at hdiv
  rw [Nat.mul_comm k₁ b, Nat.mul_add_mod, Nat.mul_comm k₂ b, Nat.mul_add_mod,
    Nat.mod_eq_of_lt hr₁, Nat.mod_eq_of_lt hr₂] at hmod
  exact ⟨hdiv, hmod⟩

/-- `pipelinedLoopProgram` is admitted, extracts a single `.pipelined (.ident `k)`
loop form with symbolic stage count `k`, and `LoopForm.erasePipelining` reduces
its schedule to `.serial`. -/
theorem pipelinedLoopProgram_form :
    pipelinedLoopProgram.accepted = true ∧
    ∃ form, pipelinedLoopProgram.loops = .ok [form] ∧
      form.schedule = .pipelined (.ident `k) ∧
      form.erasePipelining.schedule = .serial := by
  have hacc : pipelinedLoopProgram.accepted = true := by decide +kernel
  refine ⟨hacc, ?_⟩
  refine ⟨⟨.pipelined (.ident `k),
    [⟨`i, .integer 0, .ident `n, .integer 1⟩],
    [.assign (.index `S [.atIndex (.ident `i)]) (.index `A [.atIndex (.ident `i)]),
     .assign (.index `O [.atIndex (.ident `i)]) (.index `S [.atIndex (.ident `i)])]⟩, ?_, rfl, rfl⟩
  unfold Program.loops
  rw [hacc]
  simp only [↓reduceIte, pure_bind, pipelinedLoopProgram,
    List.flatMap_cons, List.flatMap_nil, List.append_nil, Statement.loops,
    List.attach_cons, List.attach_nil, List.map_cons, List.map_nil, List.nil_append]
  rfl

/-- Hand-written bounded ring model for the loop form of `pipelinedLoopProgram`,
with arbitrary positive `stages ≥ 1` and arbitrary `items` and `width`, using
epoch parity `e % 2`. Its relation to `pipelinedLoopProgram` (the TileLang
lowering / `Realizes` obligation) is not proved here. -/
def pipelinedRing (stages : Nat) (hpos : 0 < stages) (items width : Nat)
    (value : Fin items → Fin width → MemCell) : RingQueue where
  stages := stages
  stages_pos := hpos
  items := items
  width := width
  producer := .thread ⟨0, [0]⟩ 0 0
  consumer := .thread ⟨0, [0]⟩ 0 1
  different := by decide
  scope := .cta
  covers := by decide
  address
    | .slot j k => ⟨.shared ⟨0, [0]⟩, ⟨"slot"⟩, k.val * stages + j.val⟩
    | .full j => ⟨.shared ⟨0, [0]⟩, ⟨"full"⟩, j.val⟩
    | .empty j => ⟨.shared ⟨0, [0]⟩, ⟨"empty"⟩, j.val⟩
    | .output i k => ⟨.global 0, ⟨"out"⟩, k.val * items + i.val⟩
  disjoint := by
    intro x y h
    cases x <;> cases y <;> simp_all [Fin.ext_iff]
    · rename_i j₁ k₁ j₂ k₂
      have ⟨hk, hj⟩ := mul_add_inj j₁.isLt j₂.isLt h
      exact ⟨hj, hk⟩
    · rename_i i₁ k₁ i₂ k₂
      have ⟨hk, hi⟩ := mul_add_inj i₁.isLt i₂.isLt h
      exact ⟨hi, hk⟩
  value := value
  phase e := e % 2
  waitEmpty i := decide (stages ≤ i.val)

/-- Every sound realization of `pipelinedRing` for any `num_stages ≥ 1` is
`Safe`, `Completes`, and `DistEquiv` to `sequentialLoop`. -/
theorem pipelinedRing_equiv (stages : Nat) (hpos : 0 < stages) (items width : Nat)
    (value : Fin items → Fin width → MemCell)
    (l : Launch P) (s : DistState) (sound : SoundLaunch l)
    (code : Realizes l (pipelinedRing stages hpos items width value).body)
    (init : (pipelinedRing stages hpos items width value).Initialized s) :
    let q := pipelinedRing stages hpos items width value
    let sequential := launch l (sequentialLoop q)
    Safe l s ∧ Completes l s ∧ Safe sequential s ∧ Completes sequential s ∧
      DistEquiv l sequential s (ringOutputs q) := by
  refine pipeline (pipelinedRing stages hpos items width value) l s sound code
    (fun c => by cases c <;> simp [pipelinedRing, AccessibleAt, Accessible, Agent.within,
      Agent.cta?, Agent.rankOf])
    init (fun i hi => by simpa [pipelinedRing] using hi) (fun _ => rfl)

/-- Concrete client instantiation of `pipelinedRing_equiv` for every
`num_stages ≥ 1`, `items`, and `width`. -/
theorem pipelinedRing_client_equiv (stages : Nat) (hpos : 0 < stages) (items width : Nat)
    (value : Fin items → Fin width → MemCell) :
    let q := pipelinedRing stages hpos items width value
    let l := launch (Examples.exampleEnv Examples.writes) q.body
    let sequential := launch l (sequentialLoop q)
    Safe l RingQueue.threeStageInitial ∧ Completes l RingQueue.threeStageInitial ∧
      Safe sequential RingQueue.threeStageInitial ∧ Completes sequential RingQueue.threeStageInitial ∧
      DistEquiv l sequential RingQueue.threeStageInitial (ringOutputs q) := by
  dsimp only
  refine pipelinedRing_equiv stages hpos items width value _ _
    (launch_sound _ _ ?_ (launch_rosters _ _ ?_)) (launch_realizes _ _) (fun _ => ⟨rfl, rfl⟩)
  · intro a c active hc
    simp only [RingQueue.body] at active
    split at active
    · rename_i h; subst a; cases hc; rfl
    · split at active
      · rename_i h; subst a; cases hc; rfl
      · cases active
  · intro a entry active
    simp only [RingQueue.body] at active
    split at active
    · cases active
      exact StageModulusNegative.barrierFree_flatMap _ _ fun i _ =>
        StageModulusNegative.barrierFree_produce _ i
    · split at active
      · cases active
        exact StageModulusNegative.barrierFree_flatMap _ _ fun i _ =>
          StageModulusNegative.barrierFree_consume _ i
      · cases active

/-- Quoted TileLang two-role (`with T.ws(1)` producer, `with T.ws(0)` consumer)
projection example using 32 distinct single-use barriers over `range(4)` (not
a ring and without `num_stages`), used to exercise `Program.project`. -/
def wsPipelineProgram : Program := tilelang {
  @tilelang.jit def ws_ring(A): {
    A: T.Tensor([32], T.float32);
    O = T.empty([32], T.float32);
    with T.Kernel(1, threads=64) as bx: {
      S = T.alloc_shared([32], T.float32);
      B = T.alloc_barrier([32]);
      for i in range(4): {
        with T.ws(1): {
          T.tma_copy(A[i], S[i], barrier=B[i]);
          T.mbarrier_arrive(mbarrier=B[i])
        };
        with T.ws(0): {
          T.mbarrier_wait_parity(mbarrier=B[i], parity=i % 2)
        }
      }
    };
    return O
  }
}

/-- `wsPipelineProgram` is admitted and projects cleanly via `Program.project`
into two distinct warp-specialization roles: producer (`1`) and consumer (`0`). -/
theorem wsPipelineProgram_project :
    wsPipelineProgram.accepted = true ∧
    ∃ proj, wsPipelineProgram.project = .ok proj ∧
      proj.roles.map Prod.fst = [1, 0] := by
  refine ⟨by decide +kernel, ?_⟩
  have hroles : wsPipelineProgram.project.toOption.map (fun p => p.roles.map Prod.fst) = some [1, 0] := by
    decide +kernel
  cases h : wsPipelineProgram.project with
  | error e =>
    simp only [h, Except.toOption, Option.map_none, reduceCtorEq] at hroles
  | ok proj =>
    simp only [h, Except.toOption, Option.map_some, Option.some.injEq] at hroles
    exact ⟨proj, rfl, hroles⟩

/-- Hand-written bounded ring model for a two-warp-group CTA ring with arbitrary
positive `stages ≥ 1` (producer in warp group `1`, consumer in warp group `0`,
synchronizing at `.cta` scope with epoch parity `e % 2`). Its relation to
`wsPipelineProgram` (the TileLang lowering / `Realizes` obligation) is not
proved here. -/
def wsRing (stages : Nat) (hpos : 0 < stages) (items width : Nat)
    (value : Fin items → Fin width → MemCell) : RingQueue where
  stages := stages
  stages_pos := hpos
  items := items
  width := width
  producer := .thread ⟨0, [0]⟩ 1 0
  consumer := .thread ⟨0, [0]⟩ 0 0
  different := by decide
  scope := .cta
  covers := by decide
  address
    | .slot j k => ⟨.shared ⟨0, [0]⟩, ⟨"slot"⟩, k.val * stages + j.val⟩
    | .full j => ⟨.shared ⟨0, [0]⟩, ⟨"full"⟩, j.val⟩
    | .empty j => ⟨.shared ⟨0, [0]⟩, ⟨"empty"⟩, j.val⟩
    | .output i k => ⟨.global 0, ⟨"out"⟩, k.val * items + i.val⟩
  disjoint := by
    intro x y h
    cases x <;> cases y <;> simp_all [Fin.ext_iff]
    · rename_i j₁ k₁ j₂ k₂
      have ⟨hk, hj⟩ := mul_add_inj j₁.isLt j₂.isLt h
      exact ⟨hj, hk⟩
    · rename_i i₁ k₁ i₂ k₂
      have ⟨hk, hi⟩ := mul_add_inj i₁.isLt i₂.isLt h
      exact ⟨hi, hk⟩
  value := value
  phase e := e % 2
  waitEmpty i := decide (stages ≤ i.val)

/-- Every sound realization of `wsRing` for any `num_stages ≥ 1` is `Safe`,
`Completes`, and `DistEquiv` to `sequentialLoop`. -/
theorem wsRing_equiv (stages : Nat) (hpos : 0 < stages) (items width : Nat)
    (value : Fin items → Fin width → MemCell)
    (l : Launch P) (s : DistState) (sound : SoundLaunch l)
    (code : Realizes l (wsRing stages hpos items width value).body)
    (init : (wsRing stages hpos items width value).Initialized s) :
    let q := wsRing stages hpos items width value
    let sequential := launch l (sequentialLoop q)
    Safe l s ∧ Completes l s ∧ Safe sequential s ∧ Completes sequential s ∧
      DistEquiv l sequential s (ringOutputs q) := by
  refine pipeline (wsRing stages hpos items width value) l s sound code
    (fun c => by cases c <;> simp [wsRing, AccessibleAt, Accessible, Agent.within,
      Agent.cta?, Agent.rankOf])
    init (fun i hi => by simpa [wsRing] using hi) (fun _ => rfl)

/-- Concrete client instantiation of `wsRing_equiv` for every `num_stages ≥ 1`,
`items`, and `width`. -/
theorem wsRing_client_equiv (stages : Nat) (hpos : 0 < stages) (items width : Nat)
    (value : Fin items → Fin width → MemCell) :
    let q := wsRing stages hpos items width value
    let l := launch (Examples.exampleEnv Examples.writes) q.body
    let sequential := launch l (sequentialLoop q)
    Safe l RingQueue.threeStageInitial ∧ Completes l RingQueue.threeStageInitial ∧
      Safe sequential RingQueue.threeStageInitial ∧ Completes sequential RingQueue.threeStageInitial ∧
      DistEquiv l sequential RingQueue.threeStageInitial (ringOutputs q) := by
  dsimp only
  refine wsRing_equiv stages hpos items width value _ _
    (launch_sound _ _ ?_ (launch_rosters _ _ ?_)) (launch_realizes _ _) (fun _ => ⟨rfl, rfl⟩)
  · intro a c active hc
    simp only [RingQueue.body] at active
    split at active
    · rename_i h; subst a; cases hc; rfl
    · split at active
      · rename_i h; subst a; cases hc; rfl
      · cases active
  · intro a entry active
    simp only [RingQueue.body] at active
    split at active
    · cases active
      exact StageModulusNegative.barrierFree_flatMap _ _ fun i _ =>
        StageModulusNegative.barrierFree_produce _ i
    · split at active
      · cases active
        exact StageModulusNegative.barrierFree_flatMap _ _ fun i _ =>
          StageModulusNegative.barrierFree_consume _ i
      · cases active

#axiomsClean pipelinedLoopProgram_form
#axiomsClean pipelinedRing_equiv
#axiomsClean pipelinedRing_client_equiv
#axiomsClean wsPipelineProgram_project
#axiomsClean wsRing_equiv
#axiomsClean wsRing_client_equiv

end TileLangPipeline

end VeriTile.Equiv.Optimization
