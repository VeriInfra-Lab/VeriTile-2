import VeriTile.Equiv.RulesSound
import VeriTile.Triton.DSL
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! Signed fusion (#240) and tiling (#241), moved from staging under their
original names. The two results share private block traversal proofs.
The per-block operations below call the same `execR` as `GridEquiv`. Safety
accounts for read/write as well as write/write interference, and totality is
required for every legal block order.

The two-block fusion witness uses separate temporary and output words. Both fused
orders and the two-launch execution yield the corresponding input word plus seven and preserve an adjacent cell. A
shared-read variant (`FusionPair.sharedFusion`) has both consumers read one scale cell
outside every producer write set and applies `fusion`. A two-block alias
changes the output; `AliasFusion` shows that every premise but `apart` holds there and
that no fused order reaches the two-pass output. `Softmax` applies `fusion` to naive
(two-launch) versus fused softmax over two rows and reads back textbook softmax; the
fused launch still stores the intermediate `e`, so keeping it on chip is not covered. Separately, `cannot_drop_read` shows that a physical access cover
(`AccessCover`) must count a discarded load, which then conflicts with another block's
store; no statement here assumes such a cover.
Tiling requires each window index to be written by some block, with no other block
writing it; which block owns a cell is not fixed. Five real output
cells exercise two full width-two CTAs and a partial final tile.
The 3/2 boundary rejects a truncated grid. A floor-divided grid is equivalent when the
block size divides five and changes the output at every other block size; it admits no `Tiling`. -/

namespace VeriTile.Equiv.Optimization
open Triton Dist
noncomputable section

abbrev Memory := RegionName → Nat → MemCell
abbrev CellSet := Set (RegionName × Nat)

/-- Only memory crosses block visits. Program ids, dimensions and local state are fresh. -/
def visit (R : RoundingModel) (k : AlgKernel) (s : BlockState) {g : Grid}
    (i : GridIndex g) (m : Memory) : Option Memory :=
  (execR R k ({ s with mem := m }.withGridIndex i)).map (·.mem)

/-- Includes physical reads even when discarded and stores even when they
overwrite a word with its old value. Memory is arbitrary at block entry. -/
def AccessCover (k : AlgKernel) (s : BlockState) {g : Grid} (i : GridIndex g)
    (reads writes : CellSet) : Prop :=
  ∀ m, let foot := stmtsFoot k.body ({s with mem := m}.withGridIndex i)
       foot.1 ⊆ reads ∧ foot.2 ⊆ writes

/-- A successful local step changes only its write set. The new values there
depend only on its read set, for arbitrary input memories. -/
def LocalEffect (step : Memory → Option Memory) (reads writes : CellSet) : Prop :=
  (∀ m, ∃ f, step m = some f ∧ ∀ c ∉ writes, f c.1 c.2 = m c.1 c.2) ∧
  ∀ m n f t, step m = some f → step n = some t →
    (∀ c ∈ reads, m c.1 c.2 = n c.1 c.2) → ∀ c ∈ writes, f c.1 c.2 = t c.1 c.2

def BlockIndependent {g : Grid} (reads writes : GridIndex g → CellSet) : Prop :=
  ∀ i j, i ≠ j → Disjoint (writes i) (reads j ∪ writes j)

def AllOrders (R : RoundingModel) (k : AlgKernel) (p : Partition) (s : BlockState) : Prop :=
  ∀ order : BlockOrder p, ∃ f, runPartition R k order s = some f

/-- The unfused program launches the producer to completion and then launches
the consumer with fresh local state and the producer's actual final memory. -/
def TwoPassOutput (R : RoundingModel) (producer consumer : AlgKernel) (g : Grid)
    (s : BlockState) (observe : Memory → O) (out : O) : Prop :=
  ∃ first second mid final, runPartition R producer (p := .grid g) first s = some mid ∧
    runPartition R consumer (p := .grid g) second { s with mem := mid.mem } = some final ∧
    observe final.mem = out

namespace FusionProof

/-- Memory `m` has done the blocks in `D`: untouched cells keep `M0`, written cells hold `E`. -/
private def Inv {ι : Type} (w : ι → CellSet) (E : ι → Memory) (M0 : Memory) (D : ι → Prop) (m : Memory) : Prop :=
  (∀ c, (∀ i, D i → c ∉ w i) → m c.1 c.2 = M0 c.1 c.2) ∧
  (∀ i, D i → ∀ c ∈ w i, m c.1 c.2 = E i c.1 c.2)

private theorem foldInv {ι : Type} (step : ι → Memory → Option Memory) (w : ι → CellSet)
    (E : ι → Memory) (M0 : Memory)
    (frame : ∀ i m f, step i m = some f → ∀ c ∉ w i, f c.1 c.2 = m c.1 c.2)
    (total : ∀ i m, ∃ f, step i m = some f)
    (wdisj : ∀ i j, i ≠ j → Disjoint (w i) (w j))
    (good : ∀ (D : ι → Prop) j m, ¬ D j → Inv w E M0 D m → ∀ f, step j m = some f →
      ∀ c ∈ w j, f c.1 c.2 = E j c.1 c.2) :
    ∀ (l : List ι) (D : ι → Prop) m, l.Nodup → (∀ j ∈ l, ¬ D j) → Inv w E M0 D m →
      ∃ f, l.foldlM (fun m i => step i m) m = some f ∧ Inv w E M0 (fun i => D i ∨ i ∈ l) f := by
  intro l
  induction l with
  | nil =>
    intro D m _ _ inv
    exact ⟨m, rfl, by simpa using inv⟩
  | cons j l ih =>
    intro D m nd fresh inv
    obtain ⟨f, hf⟩ := total j m
    have nj : ¬ D j := fresh j (by simp)
    have inv' : Inv w E M0 (fun i => D i ∨ i = j) f := by
      refine ⟨fun c hc => ?_, fun i hi c hc => ?_⟩
      · rw [frame j m f hf c (hc j (Or.inr rfl))]
        exact inv.1 c (fun i hi => hc i (Or.inl hi))
      · rcases hi with hi | rfl
        · have ne : i ≠ j := fun e => nj (e ▸ hi)
          rw [frame j m f hf c (Set.disjoint_left.mp (wdisj i j ne) hc)]
          exact inv.2 i hi c hc
        · exact good D i m nj inv f hf c hc
    have nd' := List.nodup_cons.mp nd
    obtain ⟨g, hg, invg⟩ := ih (fun i => D i ∨ i = j) f nd'.2
      (fun k hk => by
        rintro (hk' | rfl)
        · exact fresh k (by simp [hk]) hk'
        · exact nd'.1 hk) inv'
    refine ⟨g, by simpa [hf] using hg, ?_⟩
    have same : (fun i => (D i ∨ i = j) ∨ i ∈ l) = (fun i => D i ∨ i ∈ j :: l) := by
      funext i; simp [or_assoc]
    exact same ▸ invg

private theorem frameOf {step : Memory → Option Memory} {r w : CellSet}
    (h : LocalEffect step r w) {m f} (hf : step m = some f) : ∀ c ∉ w, f c.1 c.2 = m c.1 c.2 := by
  obtain ⟨f', hf', fr⟩ := h.1 m
  rw [hf] at hf'; cases hf'; exact fr

/-- Two-pass and fused final memories coincide for all block orders. -/
private theorem core {g : Grid} (P C : GridIndex g → Memory → Option Memory) (ra wa rb wb : GridIndex g → CellSet)
    (hP : ∀ i, LocalEffect (P i) (ra i) (wa i)) (hC : ∀ i, LocalEffect (C i) (rb i) (wb i))
    (apart : BlockIndependent (fun i => ra i ∪ rb i) (fun i => wa i ∪ wb i))
    (M0 : Memory) (o1 o2 o3 : List (GridIndex g))
    (n1 : o1.Nodup) (n2 : o2.Nodup) (n3 : o3.Nodup)
    (a1 : ∀ i, i ∈ o1) (a2 : ∀ i, i ∈ o2) (a3 : ∀ i, i ∈ o3) :
    ∃ mid X Y, o1.foldlM (fun m i => P i m) M0 = some mid ∧
      o2.foldlM (fun m i => C i m) mid = some X ∧
      o3.foldlM (fun m i => (P i m).bind (C i)) M0 = some Y ∧ X = Y := by
  -- writes of block i avoid every access of block j ≠ i
  have off : ∀ i j c, i ≠ j → c ∈ (ra j ∪ rb j) ∪ (wa j ∪ wb j) → c ∉ wa i ∪ wb i :=
    fun i j c ne hc => Set.disjoint_right.mp (apart i j ne) hc
  let A : GridIndex g → Memory := fun i => (P i M0).getD M0
  have hA : ∀ i, P i M0 = some (A i) := fun i => by
    obtain ⟨f, hf, _⟩ := (hP i).1 M0; simp [A, hf]
  let B : GridIndex g → Memory := fun i => (C i (A i)).getD M0
  have hB : ∀ i, C i (A i) = some (B i) := fun i => by
    obtain ⟨f, hf, _⟩ := (hC i).1 (A i); simp [B, hf]
  have totP : ∀ i m, ∃ f, P i m = some f := fun i m => let ⟨f, hf, _⟩ := (hP i).1 m; ⟨f, hf⟩
  have totC : ∀ i m, ∃ f, C i m = some f := fun i m => let ⟨f, hf, _⟩ := (hC i).1 m; ⟨f, hf⟩
  -- phase 1: producers from M0
  obtain ⟨mid, hmid, I1⟩ := foldInv P wa A M0 (fun i m f hf => frameOf (hP i) hf) totP
    (fun i j ne => Set.disjoint_of_subset_left (fun c hc => Or.inl hc) (apart i j ne) |>.mono_right
      (fun c hc => Or.inr (Or.inl hc)))
    (fun D j m nj inv f hf c hc => (hP j).2 m M0 f (A j) hf (hA j)
      (fun c' hc' => inv.1 c' (fun i hi => by
        have ne : i ≠ j := fun e => nj (e ▸ hi)
        exact fun h => off i j c' ne (Or.inl (Or.inl hc')) (Or.inl h))) c hc)
    o1 (fun _ => False) M0 n1 (by simp) ⟨fun _ _ => rfl, by simp⟩
  have Mid1 : ∀ c, (∀ i, c ∉ wa i) → mid c.1 c.2 = M0 c.1 c.2 :=
    fun c hc => I1.1 c (fun i _ => hc i)
  have Mid2 : ∀ i, ∀ c ∈ wa i, mid c.1 c.2 = A i c.1 c.2 :=
    fun i => I1.2 i (Or.inr (a1 i))
  -- Consumer reads see the producer tile of their own block: other blocks write none of rb j.
  have midView : ∀ j, ∀ c ∈ rb j, mid c.1 c.2 = A j c.1 c.2 := by
    intro j c hc
    by_cases hw : c ∈ wa j
    · exact Mid2 j c hw
    · rw [Mid1 c (fun i hi => if ne : i = j then hw (ne ▸ hi) else
          off i j c ne (Or.inl (Or.inr hc)) (Or.inl hi)),
        frameOf (hP j) (hA j) c hw]
  -- phase 2: consumers from mid
  obtain ⟨X, hX, I2⟩ := foldInv C wb B mid (fun i m f hf => frameOf (hC i) hf) totC
    (fun i j ne => Set.disjoint_of_subset_left (fun c hc => Or.inr hc) (apart i j ne) |>.mono_right
      (fun c hc => Or.inr (Or.inr hc)))
    (fun D j m nj inv f hf c hc => (hC j).2 m (A j) f (B j) hf (hB j)
      (fun c' hc' => by
        rw [inv.1 c' (fun i hi => by
          have ne : i ≠ j := fun e => nj (e ▸ hi)
          exact fun h => off i j c' ne (Or.inl (Or.inr hc')) (Or.inr h))]
        exact midView j c' hc') c hc)
    o2 (fun _ => False) mid n2 (by simp) ⟨fun _ _ => rfl, by simp⟩
  -- fused from M0
  have frF : ∀ i m f, (P i m).bind (C i) = some f → ∀ c ∉ wa i ∪ wb i, f c.1 c.2 = m c.1 c.2 := by
    intro i m f hf c hc
    obtain ⟨p, hp⟩ := totP i m
    rw [hp] at hf
    simp only [Option.bind_some] at hf
    rw [frameOf (hC i) hf c (fun h => hc (Or.inr h)), frameOf (hP i) hp c (fun h => hc (Or.inl h))]
  obtain ⟨Y, hY, I3⟩ := foldInv (fun i m => (P i m).bind (C i)) (fun i => wa i ∪ wb i) B M0 frF
    (fun i m => let ⟨p, hp⟩ := totP i m; let ⟨q, hq⟩ := totC i p; ⟨q, by simp [hp, hq]⟩)
    (fun i j ne => (apart i j ne).mono_right (fun c hc => Or.inr hc))
    (fun D j m nj inv f hf c hc => by
      have fromM0 : ∀ c' ∈ (ra j ∪ rb j), m c'.1 c'.2 = M0 c'.1 c'.2 := fun c' hc' =>
        inv.1 c' (fun i hi => by
          have ne : i ≠ j := fun e => nj (e ▸ hi)
          exact off i j c' ne (Or.inl hc'))
      obtain ⟨p, hp⟩ := totP j m
      change (P j m).bind (C j) = some f at hf
      rw [hp] at hf
      simp only [Option.bind_some] at hf
      have pA : ∀ c ∈ wa j, p c.1 c.2 = A j c.1 c.2 :=
        (hP j).2 m M0 p (A j) hp (hA j) (fun c' hc' => fromM0 c' (Or.inl hc'))
      have pView : ∀ c ∈ rb j, p c.1 c.2 = A j c.1 c.2 := by
        intro c' hc'
        by_cases hw : c' ∈ wa j
        · exact pA c' hw
        · rw [frameOf (hP j) hp c' hw, frameOf (hP j) (hA j) c' hw, fromM0 c' (Or.inr hc')]
      by_cases hb : c ∈ wb j
      · exact (hC j).2 p (A j) f (B j) hf (hB j) pView c hb
      · have ha : c ∈ wa j := hc.resolve_right hb
        rw [frameOf (hC j) hf c hb, frameOf (hC j) (hB j) c hb, pA c ha])
    o3 (fun _ => False) M0 n3 (by simp) ⟨fun _ _ => rfl, by simp⟩
  refine ⟨mid, X, Y, hmid, hX, hY, ?_⟩
  funext r o
  let c : RegionName × Nat := (r, o)
  show X c.1 c.2 = Y c.1 c.2
  by_cases hw : ∃ i, c ∈ wa i ∪ wb i
  · obtain ⟨i, hi⟩ := hw
    rw [I3.2 i (Or.inr (a3 i)) c hi]
    by_cases hb : c ∈ wb i
    · exact I2.2 i (Or.inr (a2 i)) c hb
    · have ha : c ∈ wa i := hi.resolve_right hb
      rw [I2.1 c (fun j _ hj => if e : j = i then hb (e ▸ hj) else
            off j i c e (Or.inr (Or.inl ha)) (Or.inr hj)),
        Mid2 i c ha, frameOf (hC i) (hB i) c hb]
  · push Not at hw
    rw [I3.1 c (fun i _ => hw i), I2.1 c (fun i _ h => hw i (Or.inr h)),
      Mid1 c (fun i h => hw i (Or.inl h))]

private theorem runMem (R : RoundingModel) (k : AlgKernel) (s : BlockState) {g : Grid}
    (l : List (GridIndex g)) (st : BlockState) :
    (l.foldlM (m := Option) (fun prev i => execR R k ({ s with mem := prev.mem }.withGridIndex i)) st).map
      (·.mem) = l.foldlM (fun m i => visit R k s i m) st.mem := by
  induction l generalizing st with
  | nil => rfl
  | cons j l ih =>
    simp only [List.foldlM_cons, visit]
    cases h : execR R k ({ s with mem := st.mem }.withGridIndex j) with
    | none => rfl
    | some st' => simpa using ih st'

private theorem runGrid (R : RoundingModel) (k : AlgKernel) (s : BlockState) {g : Grid}
    (l : List (GridIndex g)) (nd : l.Nodup) (al : ∀ i, i ∈ l) :
    (runPartition R k (.grid l nd al) s).map (·.mem) = l.foldlM (fun m i => visit R k s i m) s.mem :=
  runMem R k s l s

private theorem foldTotal {ι : Type} (step : ι → Memory → Option Memory) (total : ∀ i m, ∃ f, step i m = some f) :
    ∀ (l : List ι) m, ∃ f, l.foldlM (fun m i => step i m) m = some f := by
  intro l
  induction l with
  | nil => exact fun m => ⟨m, rfl⟩
  | cons j l ih =>
    intro m
    obtain ⟨f, hf⟩ := total j m
    obtain ⟨g, hg⟩ := ih f
    exact ⟨g, by simp [hf, hg]⟩

private theorem someOfMap {x : Option BlockState} {y : Memory} (h : x.map (·.mem) = some y) :
    ∃ st, x = some st ∧ st.mem = y := by
  cases x with
  | none => cases h
  | some st => exact ⟨st, rfl, Option.some.inj h⟩

end FusionProof

/-- #240. Signed 2026-12-12 (#240). Elementwise→reduction is covered when each block's consumer reads only
cells no other block writes: its own producer's tile and, for example, the
original input or a scale shared with other blocks. `apart` supplies this, so a
reduction across producer blocks requires a different partition or a separate
combining pass. `ra`/`wa`/`rb`/`wb` are the semantic footprints given by `LocalEffect`,
which ties them to the rounded run `visit R`; no physical-access cover (`AccessCover`) is
assumed, so `R` is arbitrary. Reading the equivalence backwards gives splitting. -/
theorem fusion (R : RoundingModel) (a b fused : AlgKernel) (g : Grid) (s : BlockState)
    (ra wa rb wb : GridIndex g → CellSet) (observe : Memory → O)
    (producer : ∀ i, LocalEffect (visit R a s i) (ra i) (wa i))
    (consumer : ∀ i, LocalEffect (visit R b s i) (rb i) (wb i))
    (apart : BlockIndependent (fun i => ra i ∪ rb i) (fun i => wa i ∪ wb i))
    (combine : ∀ (i : GridIndex g) m, visit R fused s i m =
      (visit R a s i m).bind (visit R b s i)) :
    AllOrders R a (.grid g) s ∧ (∀ m, AllOrders R b (.grid g) { s with mem := m }) ∧
    AllOrders R fused (.grid g) s ∧
    ∀ out, TwoPassOutput R a b g s observe out ↔ GridOutput R fused (.grid g) s observe out := by
  have totA : ∀ i m, ∃ f, visit R a s i m = some f :=
    fun i m => let ⟨f, hf, _⟩ := (producer i).1 m; ⟨f, hf⟩
  have totB : ∀ i m, ∃ f, visit R b s i m = some f :=
    fun i m => let ⟨f, hf, _⟩ := (consumer i).1 m; ⟨f, hf⟩
  have totF : ∀ i m, ∃ f, visit R fused s i m = some f := fun i m => by
    obtain ⟨p, hp⟩ := totA i m
    obtain ⟨q, hq⟩ := totB i p
    exact ⟨q, by rw [combine, hp]; exact hq⟩
  have fusedFold : ∀ (l : List (GridIndex g)) m, l.foldlM (fun m i => visit R fused s i m) m =
      l.foldlM (fun m i => (visit R a s i m).bind (visit R b s i)) m := by
    intro l m; simp only [combine]
  have bVisit : ∀ m, (fun mm (i : GridIndex g) => visit R b { s with mem := m } i mm) =
      (fun mm i => visit R b s i mm) := fun _ => rfl
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro order; cases order with
    | grid l nd al =>
      obtain ⟨f, hf⟩ := FusionProof.foldTotal _ totA l s.mem
      obtain ⟨st, h, _⟩ := FusionProof.someOfMap ((FusionProof.runGrid R a s l nd al).trans hf)
      exact ⟨st, h⟩
  · intro m order; cases order with
    | grid l nd al =>
      obtain ⟨f, hf⟩ := FusionProof.foldTotal _ totB l m
      have := FusionProof.runGrid R b { s with mem := m } l nd al
      rw [bVisit] at this
      obtain ⟨st, h, _⟩ := FusionProof.someOfMap (this.trans hf)
      exact ⟨st, h⟩
  · intro order; cases order with
    | grid l nd al =>
      obtain ⟨f, hf⟩ := FusionProof.foldTotal _ totF l s.mem
      obtain ⟨st, h, _⟩ := FusionProof.someOfMap ((FusionProof.runGrid R fused s l nd al).trans hf)
      exact ⟨st, h⟩
  · intro out
    constructor
    · rintro ⟨first, second, mid, final, h1, h2, hobs⟩
      cases first with | grid l1 n1 a1 =>
      cases second with | grid l2 n2 a2 =>
      obtain ⟨mid', X, Y, hm, hX, hY, eq⟩ :=
        FusionProof.core (visit R a s) (visit R b s) ra wa rb wb producer consumer apart s.mem l1 l2 l1 n1 n2 n1 a1 a2 a1
      have e1 := FusionProof.runGrid R a s l1 n1 a1
      rw [h1, hm] at e1
      have m1 : mid.mem = mid' := by simpa using e1
      have e2 := FusionProof.runGrid R b { s with mem := mid.mem } l2 n2 a2
      rw [bVisit, h2] at e2
      have m2 : final.mem = X := by
        have e2' : some final.mem = List.foldlM (fun mm i => visit R b s i mm) mid.mem l2 := e2
        rw [m1, hX] at e2'; exact Option.some.inj e2'
      have e3 := FusionProof.runGrid R fused s l1 n1 a1
      rw [fusedFold, hY] at e3
      obtain ⟨st, h, hst⟩ := FusionProof.someOfMap e3
      refine ⟨.grid l1 n1 a1, st, h, ?_⟩
      rw [hst, ← eq, ← m2]; exact hobs
    · rintro ⟨order, final, h, hobs⟩
      cases order with | grid l n al =>
      obtain ⟨mid', X, Y, hm, hX, hY, eq⟩ :=
        FusionProof.core (visit R a s) (visit R b s) ra wa rb wb producer consumer apart s.mem l l l n n n al al al
      have e3 := FusionProof.runGrid R fused s l n al
      rw [fusedFold, hY, h] at e3
      have e1 := FusionProof.runGrid R a s l n al
      rw [hm] at e1
      obtain ⟨midSt, h1, hmid⟩ := FusionProof.someOfMap e1
      have e2 := FusionProof.runGrid R b { s with mem := midSt.mem } l n al
      rw [bVisit] at e2
      have e2' : (runPartition R b (.grid l n al) { s with mem := midSt.mem }).map (·.mem) =
          List.foldlM (fun mm i => visit R b s i mm) midSt.mem l := e2
      subst hmid
      rw [hX] at e2'
      obtain ⟨finSt, h2, hfin⟩ := FusionProof.someOfMap e2'
      refine ⟨.grid l n al, .grid l n al, midSt, finSt, h1, h2, ?_⟩
      rw [hfin, eq, ← Option.some.inj e3]; exact hobs

#axiomsClean fusion

/-- The launch parameters are variables. Positivity is independent of divisibility. -/
structure Config where
  blockSize : Nat
  stages : Nat
  warps : Nat
  block_pos : 0 < blockSize
  stages_pos : 0 < stages
  warps_pos : 0 < warps

/-- Every logical index of the output window is written by some block;
independence makes that block unique. The ownership map is arbitrary:
the block size enters only through `Config` and the instance. The per-block result is
measured on the actual initial memory; local effects and disjointness carry
it to any preceding block order. `reads`/`writes` are the semantic footprints given by
`LocalEffect`, which ties them to the rounded run `visit R`; no physical-access cover
(`AccessCover`) is assumed. -/
structure Tiling (R : RoundingModel) (kernel : Config → AlgKernel)
    (grid : Config → Grid) (s : BlockState) (out : RegionName) (n : Nat)
    (reference : Fin n → MemCell) where
  reads (c : Config) : GridIndex (grid c) → CellSet
  writes (c : Config) : GridIndex (grid c) → CellSet
  effect : ∀ c i, LocalEffect (visit R (kernel c) s i) (reads c i) (writes c i)
  independent : ∀ c, BlockIndependent (reads c) (writes c)
  covers : ∀ c j, ∃ i, (out, j.val) ∈ writes c i ∧
    ∀ f, visit R (kernel c) s i s.mem = some f → f out j.val = reference j

namespace Tiling
variable {R : RoundingModel} {kernel : Config → AlgKernel} {grid : Config → Grid} {s : BlockState}
  {out : RegionName} {n : Nat} {reference : Fin n → MemCell}

/-- Every legal block order of every configuration succeeds. -/
theorem allOrders (tiles : Tiling R kernel grid s out n reference) (c : Config) :
    AllOrders R (kernel c) (.grid (grid c)) s := by
  intro order; cases order with
  | grid l nd al =>
    obtain ⟨f, hf⟩ := FusionProof.foldTotal _
      (fun i m => let ⟨f, hf, _⟩ := (tiles.effect c i).1 m; ⟨f, hf⟩) l s.mem
    obtain ⟨st, h, _⟩ := FusionProof.someOfMap ((FusionProof.runGrid R (kernel c) s l nd al).trans hf)
    exact ⟨st, h⟩

/-- Every successful legal order of every configuration stores `reference` in the window. -/
theorem output (tiles : Tiling R kernel grid s out n reference) (c : Config)
    (order : BlockOrder (.grid (grid c))) {fin : BlockState}
    (run : runPartition R (kernel c) order s = some fin) (j : Fin n) :
    fin.mem out j.val = reference j := by
  cases order with
  | grid l nd al =>
    have tot : ∀ i m, ∃ f, visit R (kernel c) s i m = some f :=
      fun i m => let ⟨f, hf, _⟩ := (tiles.effect c i).1 m; ⟨f, hf⟩
    choose E hE using fun i => tot i s.mem
    -- Earlier blocks write none of block `j`'s reads, so it sees the initial memory there.
    obtain ⟨f, hf, inv⟩ := FusionProof.foldInv (visit R (kernel c) s) (tiles.writes c) E s.mem
      (fun i m f hf => FusionProof.frameOf (tiles.effect c i) hf) tot
      (fun i j ne => (tiles.independent c i j ne).mono_right (fun x hx => Or.inr hx))
      (fun D j m nj inv f hf x hx => (tiles.effect c j).2 m s.mem f (E j) hf (hE j)
        (fun y hy => inv.1 y (fun i hi hw =>
          Set.disjoint_left.mp (tiles.independent c i j (fun e => nj (e ▸ hi))) hw (Or.inl hy))) x hx)
      l (fun _ => False) s.mem nd (by simp) ⟨fun _ _ => rfl, by simp⟩
    have same : fin.mem = f := by
      have := FusionProof.runGrid R (kernel c) s l nd al
      rw [run, hf] at this
      exact Option.some.inj this
    obtain ⟨i, hw, val⟩ := tiles.covers c j
    subst same
    exact (inv.2 i (Or.inr (al i)) (out, j.val) hw).trans (val (E i) (hE i))

end Tiling

/-- #241. Signed 2026-12-13 (V1.5, #241).
The `Tiling` witness supplies block independence for both configurations.
`R` is arbitrary. Both grids must succeed in every order and agree on all active output cells. -/
theorem tiling (R : RoundingModel) (kernel : Config → AlgKernel) (grid : Config → Grid)
    (s : BlockState) (out : RegionName) (n : Nat) (reference : Fin n → MemCell)
    (tiles : Tiling R kernel grid s out n reference) (c d : Config) :
    AllOrders R (kernel c) (.grid (grid c)) s ∧ AllOrders R (kernel d) (.grid (grid d)) s ∧
    GridEquiv R (kernel c) (kernel d) (.grid (grid c)) (.grid (grid d)) s
      (fun m (j : Fin n) => m out j.val) := by
  -- Each configuration's output set is exactly `{reference}`.
  have attains : ∀ e o, GridOutput R (kernel e) (.grid (grid e)) s (fun m (j : Fin n) => m out j.val) o ↔
      o = reference := by
    intro e o
    constructor
    · rintro ⟨order, fin, run, rfl⟩
      exact funext (tiles.output e order run)
    · rintro rfl
      let order : BlockOrder (.grid (grid e)) := .grid (Finset.univ : Finset (GridIndex (grid e))).toList
        (Finset.nodup_toList _) (fun i => Finset.mem_toList.mpr (Finset.mem_univ i))
      obtain ⟨fin, run⟩ := tiles.allOrders e order
      exact ⟨order, fin, run, funext (tiles.output e order run)⟩
  exact ⟨tiles.allOrders c, tiles.allOrders d, fun o => (attains c o).trans (attains d o).symm⟩

#axiomsClean tiling

namespace ExamplesGrid

private def one : Grid := ⟨[]⟩
private def only : GridIndex one := fun i => Fin.elim0 i

private theorem independentOne (r w : GridIndex one → CellSet) : BlockIndependent r w :=
  fun _ _ ne => False.elim (ne (funext fun ix => Fin.elim0 ix))

private def word : RegionName := "intermediate"
private def dest : RegionName := "output"
private def atZero (r : RegionName) : MemAccess .nat [] := .region r (.constNat 0)
private def setWord : Stmt := .store .nat [] (atZero word) (.constNat 7) .none
private def copyWord : Stmt := .store .nat [] (atZero dest) (.load .nat (atZero word) .none) .none
private def producer : AlgKernel := ⟨[], [word], [setWord]⟩
private def consumer : AlgKernel := ⟨[word], [dest], [copyWord]⟩
private def both : AlgKernel := ⟨[], [word,dest], [setWord,copyWord]⟩

private theorem visitProducer (s : BlockState) (i : GridIndex one) (m : Memory) :
    visit .triv producer s i m = some ((({ s with mem := m }.withGridIndex i).writeMemTyped
      .nat word 0 7).mem) := by
  simp [visit, producer, setWord, atZero, execR_triv, exec, stepStmts, stepStmt]

private theorem visitConsumer (s : BlockState) (i : GridIndex one) (m : Memory) :
    ∃ f, visit .triv consumer s i m = some f := by
  simp [visit, consumer, copyWord, atZero, execR_triv, exec, stepStmts, stepStmt]

private theorem unrestricted {step : Memory → Option Memory} (total : ∀ m, ∃ f, step m = some f) :
    LocalEffect step Set.univ Set.univ := by
  refine ⟨fun m => ?_, fun m n f t hf ht h _ _ => ?_⟩
  · obtain ⟨f, hf⟩ := total m
    exact ⟨f, hf, by simp⟩
  · have eq : m = n := funext fun r => funext fun o => h (r,o) (Set.mem_univ _)
    subst n
    have := Option.some.inj (hf.symm.trans ht)
    subst t; rfl

/-- Actual producer-store/consumer-load fusion with an observable payload.
The single-block witness can use conservative universal footprints. -/
theorem fusionPremises (s : BlockState) :
    (∀ i : GridIndex one, LocalEffect (visit .triv producer s i) Set.univ Set.univ) ∧
    (∀ i : GridIndex one, LocalEffect (visit .triv consumer s i) Set.univ Set.univ) ∧
    BlockIndependent (fun _ : GridIndex one => Set.univ ∪ Set.univ)
      (fun _ => Set.univ ∪ Set.univ) ∧
    (∀ (i : GridIndex one) m, visit .triv both s i m =
      (visit .triv producer s i m).bind (visit .triv consumer s i)) ∧
    ((visit .triv both s only s.mem).map fun m => (m dest 0).readAs .nat) = some (some 7) := by
  refine ⟨fun i => unrestricted (fun m => ⟨_, visitProducer s i m⟩),
    fun i => unrestricted (visitConsumer s i), independentOne _ _, ?_, ?_⟩
  · intro i m
    simp [visit, both, producer, consumer, setWord, copyWord, atZero, execR_triv, exec, stepStmts,
      stepStmt, BlockState.withGridIndex, BlockState.withPids, BlockState.withNumPids]
    rfl
  · simp [visit, both, setWord, copyWord, atZero, execR_triv, exec, stepStmts, stepStmt]
    rfl

/-- One logical output, for every positive block size, stage count and warp
count. At block size 3 the lone active cell is 7. The separate 3/2
negative below checks floor division when more than one tile is needed. -/
def oneTile (s : BlockState) : Tiling .triv (fun _ => producer) (fun _ => one) s word 1
    (fun _ => .of .nat 7) where
  reads := fun _ _ => Set.univ
  writes := fun _ _ => Set.univ
  effect := fun _ i => unrestricted (fun m => ⟨_, visitProducer s i m⟩)
  independent := fun _ => independentOne _ _
  covers := by
    intro c j
    have zero : j.val = 0 := Nat.lt_one_iff.mp j.isLt
    refine ⟨only, Set.mem_univ _, ?_⟩
    intro f hf
    rw [visitProducer] at hf
    cases hf
    rw [zero]
    rfl

/-- A floor-divided grid loses the last item at n=3 and block size 2. -/
example : ¬ ∃ i : Fin (3 / 2), i.val = (2 : Nat) / 2 := by decide

end ExamplesGrid

namespace FusionPair

private def grid : Grid := ⟨[2]⟩
private def pid (i : GridIndex grid) := i.toPids 0
private def laneCell (r : RegionName) (i : GridIndex grid) : CellSet := {(r, pid i)}
private def actuallyAt (r : RegionName) : MemAccess .nat [] := .region r (.programId 0)
private def save : Stmt := .store .nat [] (actuallyAt "tmp") (.add .nat .nil (.load .nat (actuallyAt "input") .none) (.constNat 7)) .none
private def copy : Stmt := .store .nat [] (actuallyAt "out") (.load .nat (actuallyAt "tmp") .none) .none
private def producer : AlgKernel := ⟨["input"], ["tmp"], [save]⟩
private def consumer : AlgKernel := ⟨["tmp"], ["out"], [copy]⟩
private def both : AlgKernel := ⟨["input"], ["tmp", "out"], [save, copy]⟩

private theorem pid_injective {i j : GridIndex grid} (eq : pid i = pid j) : i = j := by
  funext a
  have za : a = ⟨0, by decide⟩ := by
    apply Fin.ext
    have lt := a.isLt
    change a.val < 1 at lt
    change a.val = 0
    omega
  subst a
  apply Fin.ext
  simpa [pid, GridIndex.toPids, grid, Grid.rank] using eq

private def store (m : Memory) (r : RegionName) (p v : Nat) : Memory := fun k j =>
  if k = r ∧ j = p then .of .nat v else m k j

private def loaded (m : Memory) (r : RegionName) (p : Nat) : Nat :=
  match (m r p).readAs .nat with
  | some v => v
  | none => BlockState.defaultCarrier .nat

private theorem saveExec (s : BlockState) (i : GridIndex grid) (m : Memory) :
    visit .triv producer s i m = some (store m "tmp" (pid i) (loaded m "input" (pid i) + 7)) := by
  simp [visit, producer, save, actuallyAt, loaded, pid, execR_triv, exec, stepStmts, stepStmt,
    BlockState.withGridIndex, BlockState.writeMemTyped]
  rfl

private theorem copyExec (s : BlockState) (i : GridIndex grid) (m : Memory) :
    visit .triv consumer s i m = some (store m "out" (pid i) (loaded m "tmp" (pid i))) := by
  simp [visit, consumer, copy, actuallyAt, loaded, pid, execR_triv, exec, stepStmts, stepStmt,
    BlockState.withGridIndex, BlockState.writeMemTyped]
  rfl

private theorem combined (s : BlockState) (i : GridIndex grid) (m : Memory) :
    visit .triv both s i m = (visit .triv producer s i m).bind (visit .triv consumer s i) := by
  simp [visit, both, producer, consumer, copy, save, actuallyAt, execR_triv, exec, stepStmts,
    stepStmt, BlockState.withGridIndex, BlockState.withPids, BlockState.withNumPids,
    BlockState.writeMemTyped, BlockState.readMemValue, BlockState.readMemTyped]

private theorem storeEffect (i : GridIndex grid) (r : RegionName) (reads : CellSet)
    (value : Memory → Nat)
    (stable : ∀ m n, (∀ c ∈ reads, m c.1 c.2 = n c.1 c.2) → value m = value n) :
    LocalEffect (fun m => some (store m r (pid i) (value m))) reads (laneCell r i) := by
  constructor
  · intro m
    refine ⟨_, rfl, ?_⟩
    rintro ⟨k,j⟩ off
    have h : ¬ (k = r ∧ j = pid i) := by simpa [laneCell] using off
    simp [store, h]
  · intro m n f t hf ht agree c hc
    cases hf
    cases ht
    obtain rfl : c = (r, pid i) := hc
    simp [store, stable m n agree]

/-- The producer reads its input cell and writes only its own temporary. The consumer
reads that temporary and writes only its own output. -/
theorem premises (s : BlockState) :
    (∀ i, LocalEffect (visit .triv producer s i) (laneCell "input" i) (laneCell "tmp" i)) ∧
    (∀ i, LocalEffect (visit .triv consumer s i) (laneCell "tmp" i) (laneCell "out" i)) ∧
    BlockIndependent (fun i => laneCell "input" i ∪ laneCell "tmp" i) (fun i => laneCell "tmp" i ∪ laneCell "out" i) ∧
    ∀ (i : GridIndex grid) m, visit .triv both s i m = (visit .triv producer s i m).bind (visit .triv consumer s i) := by
  refine ⟨?_, ?_, ?_, combined s⟩
  · intro i
    rw [funext (saveExec s i)]
    apply storeEffect
    intro m n h
    unfold loaded
    rw [h ("input",pid i) rfl]
  · intro i
    rw [funext (copyExec s i)]
    apply storeEffect
    intro m n h
    unfold loaded
    rw [h ("tmp",pid i) rfl]
  · intro i j ne
    have diff : pid i ≠ pid j := fun eq => ne (pid_injective eq)
    apply Set.disjoint_left.mpr
    intro p hp hq
    have left : p.2 = pid i := by
      rcases hp with a | a <;> obtain rfl : p = (_, pid i) := a <;> rfl
    have right : p.2 = pid j := by
      rcases hq with (a | a) | (a | a) <;> obtain rfl : p = (_, pid j) := a <;> rfl
    exact diff (left.symm.trans right)

example (i : GridIndex grid) : ¬ laneCell "tmp" i ⊆ laneCell "out" i := by
  simp [laneCell]

private def idx (n : Fin 2) : GridIndex grid := fun a =>
  ⟨n.val, by
    have z : a.val = 0 := by have := a.isLt; change a.val < 1 at this; omega
    simp [Grid.dim, grid, n.isLt]⟩

private theorem bothExec (s : BlockState) (i : GridIndex grid) (m : Memory) :
    visit .triv both s i m =
      some (store (store m "tmp" (pid i) (loaded m "input" (pid i) + 7)) "out" (pid i) (loaded m "input" (pid i) + 7)) := by
  rw [combined, saveExec]
  simp only [Option.bind_some]
  rw [copyExec]
  simp [loaded, store]

private def outputs (m : Memory) := (m "out" 0, m "out" 1, m "out" 2)

/-- Both fused orders and a producer launch followed by a reverse-order consumer launch
read back the two input values plus seven from actual stores, retaining the adjacent output. -/
theorem readback (s : BlockState) (m : Memory) :
    let expected := some (MemCell.of .nat (loaded m "input" 0 + 7), MemCell.of .nat (loaded m "input" 1 + 7), m "out" 2)
    (((visit .triv both s (idx 0) m).bind (visit .triv both s (idx 1))).map outputs = expected) ∧
    (((visit .triv both s (idx 1) m).bind (visit .triv both s (idx 0))).map outputs = expected) ∧
    (((((visit .triv producer s (idx 0) m).bind (visit .triv producer s (idx 1))).bind
      (visit .triv consumer s (idx 1))).bind (visit .triv consumer s (idx 0))).map outputs = expected) := by
  simp only [bothExec s, saveExec s, copyExec s, Option.bind_some, Option.map_some]
  exact ⟨rfl, rfl, rfl⟩

private theorem indices (i : GridIndex grid) : i = idx 0 ∨ i = idx 1 := by
  have lt : pid i < 2 := (i ⟨0, by decide⟩).isLt
  rcases (show pid i = 0 ∨ pid i = 1 by omega) with eq | eq
  · exact Or.inl (pid_injective eq)
  · exact Or.inr (pid_injective eq)
private theorem distinct : idx 0 ≠ idx 1 := fun eq => (by decide : (0 : Nat) ≠ 1) (congrArg pid eq)
private def forward : BlockOrder (.grid grid) := .grid [idx 0,idx 1]
  (by simp [distinct]) (fun i => by simpa using indices i)
private def backward : BlockOrder (.grid grid) := .grid [idx 1,idx 0]
  (by simp [Ne.symm distinct]) (fun i => by simpa using (indices i).symm)

/-- The public two-launch judgment produces the same three-cell observation as a
legal fused launch on the same initial state, without invoking the fusion theorem. -/
theorem launchReadback (s : BlockState) :
    let expected := (MemCell.of .nat (loaded s.mem "input" 0 + 7), MemCell.of .nat (loaded s.mem "input" 1 + 7), s.mem "out" 2)
    TwoPassOutput .triv producer consumer grid s outputs expected ∧
      GridOutput .triv both (.grid grid) s outputs expected := by
  let mid := (runPartition .triv producer forward s).getD s
  let final := (runPartition .triv consumer backward {s with mem := mid.mem}).getD s
  let fused := (runPartition .triv both backward s).getD s
  refine ⟨⟨forward, backward, mid, final, ?_, ?_, ?_⟩, ⟨backward, fused, ?_, ?_⟩⟩ <;>
    simp [mid, final, fused, forward, backward, runPartition, List.foldlM, execR_triv, both,
      producer, consumer, save, copy, actuallyAt, exec, stepStmts, stepStmt] <;> rfl

/-- Two distinct input words make the producer/consumer handoff observable in the
public launch judgments. A consumer that recomputes `pid + 7` would produce 7 and 8. -/
theorem launchReadbackDistinct (s : BlockState) :
    let seeded := {s with mem := store (store s.mem "input" 0 11) "input" 1 29}
    let expected := (MemCell.of .nat 18, MemCell.of .nat 36, s.mem "out" 2)
    TwoPassOutput .triv producer consumer grid seeded outputs expected ∧
      GridOutput .triv both (.grid grid) seeded outputs expected := by
  exact launchReadback _

#axiomsClean launchReadbackDistinct
#axiomsClean launchReadback

/-- Apply the fusion contract at every initial state and observable output. -/
example (s : BlockState) (out : MemCell × MemCell × MemCell) :
    TwoPassOutput .triv producer consumer grid s outputs out ↔
      GridOutput .triv both (.grid grid) s outputs out := by
  obtain ⟨saveLocal, copyLocal, apart, combine⟩ := premises s
  exact (fusion .triv producer consumer both grid s (laneCell "input") (laneCell "tmp")
    (laneCell "tmp") (laneCell "out") outputs
    saveLocal copyLocal apart combine).2.2.2 out

#axiomsClean premises
#axiomsClean readback

/-! Shared read. Both consumers read `scale[0]` as well as their own temporary, so
the consumer read set is not contained in the producer write set (the premise
dropped by fs-B1 would exclude this instance). -/

private def scaleAt : MemAccess .nat [] := .region "scale" (.constNat 0)
private def addScale : Stmt := .store .nat [] (actuallyAt "out")
  (.add .nat .nil (.load .nat (actuallyAt "tmp") .none) (.load .nat scaleAt .none)) .none
private def scaleConsumer : AlgKernel := ⟨["tmp", "scale"], ["out"], [addScale]⟩
private def scaleBoth : AlgKernel := ⟨["input", "scale"], ["tmp", "out"], [save, addScale]⟩
private def scaleReads (i : GridIndex grid) : CellSet := laneCell "tmp" i ∪ {((("scale" : RegionName), 0))}

private theorem addScaleExec (s : BlockState) (i : GridIndex grid) (m : Memory) :
    visit .triv scaleConsumer s i m =
      some (store m "out" (pid i) (loaded m "tmp" (pid i) + loaded m "scale" 0)) := by
  simp [visit, scaleConsumer, addScale, actuallyAt, scaleAt, loaded, pid, execR_triv, exec,
    stepStmts, stepStmt, BlockState.withGridIndex, BlockState.writeMemTyped]
  rfl

private theorem scaleCombined (s : BlockState) (i : GridIndex grid) (m : Memory) :
    visit .triv scaleBoth s i m =
      (visit .triv producer s i m).bind (visit .triv scaleConsumer s i) := by
  simp [visit, scaleBoth, producer, scaleConsumer, addScale, save, actuallyAt, scaleAt, execR_triv,
    exec, stepStmts, stepStmt, BlockState.withGridIndex, BlockState.withPids,
    BlockState.withNumPids, BlockState.writeMemTyped, BlockState.readMemValue,
    BlockState.readMemTyped]

/-- Every premise of `fusion` for the shared-read pair. The two consumers read the
same `scale[0]`, which no block writes. -/
theorem sharedPremises (s : BlockState) :
    (∀ i, LocalEffect (visit .triv producer s i) (laneCell "input" i) (laneCell "tmp" i)) ∧
    (∀ i, LocalEffect (visit .triv scaleConsumer s i) (scaleReads i) (laneCell "out" i)) ∧
    BlockIndependent (fun i => laneCell "input" i ∪ scaleReads i)
      (fun i => laneCell "tmp" i ∪ laneCell "out" i) ∧
    ∀ (i : GridIndex grid) m, visit .triv scaleBoth s i m =
      (visit .triv producer s i m).bind (visit .triv scaleConsumer s i) := by
  refine ⟨(premises s).1, ?_, ?_, scaleCombined s⟩
  · intro i
    rw [funext (addScaleExec s i)]
    apply storeEffect
    intro m n h
    unfold loaded
    rw [h (("tmp" : RegionName), pid i) (by simp [scaleReads, laneCell]),
      h (("scale" : RegionName), 0) (by simp [scaleReads])]
  · intro i j ne
    have diff : pid i ≠ pid j := fun eq => ne (pid_injective eq)
    apply Set.disjoint_left.mpr
    intro p hp hq
    simp only [scaleReads, laneCell, Set.mem_union, Set.mem_singleton_iff] at hp hq
    rcases hp with rfl | rfl <;> rcases hq with h | h | h <;> simp_all

/-- The removed premise `rb i ⊆ wa i` fails here: `scale[0]` is read but not produced. -/
theorem sharedNotIntermediate (i : GridIndex grid) : ¬ scaleReads i ⊆ laneCell "tmp" i := by
  intro h
  have := h (show (("scale" : RegionName), 0) ∈ scaleReads i by simp [scaleReads])
  simp [laneCell] at this

/-- `fusion` applied to the shared-read pair at every initial state and output. -/
theorem sharedFusion (s : BlockState) (out : MemCell × MemCell × MemCell) :
    TwoPassOutput .triv producer scaleConsumer grid s outputs out ↔
      GridOutput .triv scaleBoth (.grid grid) s outputs out := by
  obtain ⟨saveLocal, scaleLocal, apart, combine⟩ := sharedPremises s
  exact (fusion .triv producer scaleConsumer scaleBoth grid s (laneCell "input") (laneCell "tmp")
    scaleReads (laneCell "out") outputs saveLocal scaleLocal apart combine).2.2.2 out

/-- Inputs 11 and 29 with scale 5: the two-pass launch reads back 23 and 41 and keeps
the adjacent output cell, and the fused launch reaches the same observation through
`sharedFusion`. -/
theorem sharedReadback (s : BlockState) :
    let seeded := {s with mem := store (store (store s.mem "input" 0 11) "input" 1 29) "scale" 0 5}
    let expected := (MemCell.of .nat 23, MemCell.of .nat 41, s.mem "out" 2)
    TwoPassOutput .triv producer scaleConsumer grid seeded outputs expected ∧
      GridOutput .triv scaleBoth (.grid grid) seeded outputs expected := by
  intro seeded expected
  have two : TwoPassOutput .triv producer scaleConsumer grid seeded outputs expected := by
    let mid := (runPartition .triv producer forward seeded).getD seeded
    let final := (runPartition .triv scaleConsumer backward {seeded with mem := mid.mem}).getD seeded
    refine ⟨forward, backward, mid, final, ?_, ?_, ?_⟩ <;>
      simp [seeded, expected, mid, final, forward, backward, runPartition, List.foldlM, execR_triv,
        producer, scaleConsumer, save, addScale, actuallyAt, scaleAt, exec, stepStmts, stepStmt] <;>
      rfl
  exact ⟨two, (sharedFusion seeded expected).mp two⟩

#axiomsClean sharedPremises
#axiomsClean sharedNotIntermediate
#axiomsClean sharedFusion
#axiomsClean sharedReadback

end FusionPair

namespace FiveCellTiling

private def out : RegionName := "out"
private def offset (b j : Nat) : Op .nat [] :=
  .add .nat .nil (.mul .nat .nil (.programId 0) (.constNat b)) (.constNat (j % b))
private def emit (b j : Nat) : Stmt :=
  .store .nat [] (.region out (offset b j))
    (.add .nat .nil (offset b j) (.constNat 7))
    (.mask (.eq .nat .nil (.programId 0) (.constNat (j / b))))
private def cells (b p : Nat) (js : List Nat) : CellSet :=
  {c | c.1 = out ∧ c.2 ∈ js ∧ p = c.2 / b}
private def paint (b p : Nat) (js : List Nat) (m : Memory) : Memory := fun r k =>
  if r = out ∧ k ∈ js ∧ p = k / b then .of .nat (k + 7) else m r k

private theorem location {b p j : Nat} (on : p = j / b) : p*b + j%b = j := by
  rw [on, Nat.mul_comm, Nat.div_add_mod]
private theorem maskEval (s : BlockState) (b j : Nat) :
    evalOp (.eq .nat .nil (.programId 0) (.constNat (j / b))) s =
      some (Tile.scalar (decide (s.pids 0 = j / b))) := by
  rw [evalOp]
  simp
  rfl
private theorem addrEval (s : BlockState) (b j : Nat) :
    evalOp (offset b j) s = some (Tile.scalar (s.pids 0 * b + j % b)) := by
  simp [offset]
  rfl
private theorem oneStep (s : BlockState) (b j : Nat) :
    stepStmt (emit b j) s = some {s with mem := paint b (s.pids 0) [j] s.mem} := by
  by_cases on : s.pids 0 = j / b
  · have atJ : j / b * b + j % b = j := location rfl
    simp [emit, stepStmt, maskEval, addrEval, on, atJ, BlockState.writeMemTyped]
    funext r k
    by_cases hr : r = out <;> by_cases hk : k = j <;> simp [paint, hr, hk]
    rfl
  · have unchanged : paint b (s.pids 0) [j] s.mem = s.mem := by
      funext r k
      by_cases hk : k = j <;> simp [paint, hk, on]
    simp [emit, stepStmt, maskEval, addrEval, on, unchanged]

private theorem paint_cons (b p j : Nat) (js : List Nat) (m : Memory) :
    paint b p js (paint b p [j] m) = paint b p (j :: js) m := by
  funext r k
  by_cases hr : r = out <;> by_cases hk : k = j <;> by_cases hm : k ∈ js <;>
    by_cases own : p = k / b <;> simp [paint, hr, hk, hm, own] <;> tauto

private theorem bodyStep (s : BlockState) (b : Nat) (js : List Nat) :
    stepStmts (js.map (emit b)) s = some {s with mem := paint b (s.pids 0) js s.mem} := by
  induction js generalizing s with
  | nil =>
    have empty : paint b (s.pids 0) [] s.mem = s.mem := by funext r k; simp [paint]
    simp [empty]
  | cons j js ih =>
    simp only [List.map_cons, stepStmts, oneStep, ih, paint_cons]

private def grid1d (n : Nat) : Grid := ⟨[n]⟩
private def count (b : Nat) := 4 / b + 1
private def grid (c : Config) := grid1d (count c.blockSize)
private def idx {n : Nat} (v : Fin n) : GridIndex (grid1d n) := fun ax =>
  ⟨v, by have z : ax.val = 0 := by have := ax.isLt; change ax.val < 1 at this; omega
         simp [Grid.dim, grid1d, v.isLt]⟩
private theorem pid_eq {n} {i j : GridIndex (grid1d n)} (same : i.toPids 0 = j.toPids 0) : i = j := by
  funext a
  have z : a = ⟨0, Nat.zero_lt_succ _⟩ := by
    apply Fin.ext
    have lt := a.isLt
    change a.val < 1 at lt
    change a.val = 0
    omega
  subst a
  exact Fin.ext same

private def kernel (c : Config) : AlgKernel := ⟨[], [out], (List.range 5).map (emit c.blockSize)⟩
private def writes (c : Config) (i : GridIndex (grid c)) :=
  cells c.blockSize (i.toPids 0) (List.range 5)
private def ref (j : Fin 5) := MemCell.of .nat (j.val + 7)

private theorem run (s : BlockState) (c : Config) {g : Grid} (i : GridIndex g) (m : Memory) :
    visit .triv (kernel c) s i m = some (paint c.blockSize (i.toPids 0) (List.range 5) m) := by
  simp [visit, kernel, execR_triv, exec, bodyStep]
  rfl

/-- Each positive tile width uses ceiling division over five cells. Every active
store addresses pid * blockSize + lane, and its mask selects the owning CTA. -/
def tiles (s : BlockState) : Tiling .triv kernel grid s out 5 ref where
  reads := fun _ _ => ∅
  writes := writes
  effect := by
    intro c i
    constructor
    · intro m
      refine ⟨_, run s c i m, ?_⟩
      rintro ⟨r,k⟩ off
      exact if_neg off
    · intro m n f t hf ht _ x hx
      rw [run] at hf ht
      cases hf
      cases ht
      change x.1 = out ∧ x.2 ∈ List.range 5 ∧ i.toPids 0 = x.2 / c.blockSize at hx
      simp only [paint, if_pos hx]
  independent := by
    intro c i j ne
    apply Set.disjoint_left.mpr
    intro x hx h
    rw [Set.empty_union] at h
    exact ne (pid_eq (hx.2.2.trans h.2.2.symm))
  covers := by
    intro c j
    have le : j.val ≤ 4 := by omega
    have lt : j.val / c.blockSize < count c.blockSize :=
      Nat.lt_succ_of_le (Nat.div_le_div_right le)
    let i : GridIndex (grid c) := idx ⟨j.val / c.blockSize, lt⟩
    have owned : (out,j.val) ∈ writes c i :=
      ⟨rfl, List.mem_range.mpr j.isLt, rfl⟩
    refine ⟨i, owned, ?_⟩
    intro f hf
    rw [run] at hf
    cases hf
    exact if_pos owned

private def two : Config := ⟨2, 1, 1, by decide, by decide, by decide⟩
private def outputs (m : Memory) := (m out 0, m out 1, m out 2, m out 3, m out 4, m out 5)

/-- Two full CTAs write cells 0–1 and 2–3. The partial CTA writes 4 and
preserves 5, even when the CTAs execute in reverse order. -/
theorem readback (s : BlockState) (m : Memory) :
    let atCTA (v : Fin 3) := visit .triv (kernel two) s (g := grid two) (idx v)
    (((atCTA 2 m).bind (atCTA 1)).bind (atCTA 0)).map outputs =
      some (.of .nat 7, .of .nat 8, .of .nat 9, .of .nat 10, .of .nat 11, m out 5) := by
  simp only [run, Option.bind_some, Option.map_some]
  rfl

/-- Witness of `tiling`: the five-cell launches at any two configurations are equivalent. -/
theorem tiledEquiv (s : BlockState) (c d : Config) :
    GridEquiv .triv (kernel c) (kernel d) (.grid (grid c)) (.grid (grid d)) s
      (fun m (j : Fin 5) => m out j.val) :=
  (tiling .triv kernel grid s out 5 ref (tiles s) c d).2.2

private def window (m : Memory) (j : Fin 5) := m out j.val

/-- Non-vacuous instance: for every block size, stage count and warp count, the canonical
order succeeds and reads back 7, 8, 9, 10, 11, so the outputs `tiling` compares are attained.
`Tiling.allOrders` and `Tiling.output` give the same for every legal order. -/
theorem attained (s : BlockState) (c : Config) :
    GridOutput .triv (kernel c) (.grid (grid c)) s window (fun j => .of .nat (j.val + 7)) := by
  let order : BlockOrder (.grid (grid c)) := .grid (Finset.univ : Finset (GridIndex (grid c))).toList
    (Finset.nodup_toList _) (fun i => Finset.mem_toList.mpr (Finset.mem_univ i))
  obtain ⟨fin, run⟩ := (tiles s).allOrders c order
  exact ⟨order, fin, run, funext ((tiles s).output c order run)⟩

/-! Negative example: floor division launches `5 / blockSize` CTAs, which is correct only when
the block size divides 5. At any other block size no CTA owns cell 4, which is never written. -/

private def floorGrid (c : Config) := grid1d (5 / c.blockSize)

/-- When the block size divides 5, the floor-divided grid is the tiled grid. -/
private theorem floorGrid_of_dvd (c : Config) (dvd : c.blockSize ∣ 5) : floorGrid c = grid c := by
  obtain ⟨b, _, _, pos, _, _⟩ := c
  change b ∣ 5 at dvd
  have le : b ≤ 5 := Nat.le_of_dvd (by decide) dvd
  suffices h : 5 / b = 4 / b + 1 by simp [floorGrid, grid, count, h]
  interval_cases b <;> omega

/-- With dividing block sizes the floor-divided launches are covered by `tiling`. -/
theorem floor_dividing (s : BlockState) (c d : Config) (hc : c.blockSize ∣ 5) (hd : d.blockSize ∣ 5) :
    GridEquiv .triv (kernel c) (kernel d) (.grid (floorGrid c)) (.grid (floorGrid d)) s window := by
  rw [floorGrid_of_dvd c hc, floorGrid_of_dvd d hd]
  exact (tiling .triv kernel grid s out 5 ref (tiles s) c d).2.2

private theorem pid_lt {n} (i : GridIndex (grid1d n)) : i.toPids 0 < n := by
  simpa [GridIndex.toPids, grid1d, Grid.rank, Grid.dim] using (i ⟨0, Nat.zero_lt_succ _⟩).isLt

/-- Blocks that do not own `cell` leave it as they found it, in any order. -/
private theorem keeps (s : BlockState) (c : Config) {g : Grid} (cell : Nat)
    (away : ∀ i : GridIndex g, i.toPids 0 ≠ cell / c.blockSize) :
    ∀ (l : List (GridIndex g)) m, ∃ f,
      l.foldlM (fun m i => visit .triv (kernel c) s i m) m = some f ∧ f out cell = m out cell
  | [], m => ⟨m, rfl, rfl⟩
  | i :: l, m => by
    obtain ⟨f, hf, eq⟩ := keeps s c cell away l (paint c.blockSize (i.toPids 0) (List.range 5) m)
    refine ⟨f, by simpa [run] using hf, eq.trans ?_⟩
    simp [paint, away i]

private def zeros : BlockState := { (default : BlockState) with mem := fun _ _ => .of .nat 0 }

/-- Floor division loses a CTA exactly when the block size does not divide 5. -/
private theorem floor_eq {b : Nat} (nd : ¬ b ∣ 5) : 5 / b = 4 / b := by
  by_cases big : 5 < b
  · rw [Nat.div_eq_of_lt big, Nat.div_eq_of_lt (by omega)]
  · interval_cases b <;> omega

private theorem floor_cell4 (d : Config) (nd : ¬ d.blockSize ∣ 5) (i : GridIndex (floorGrid d)) :
    i.toPids 0 ≠ 4 / d.blockSize := by
  have lt : i.toPids 0 < 5 / d.blockSize := pid_lt i
  rw [floor_eq nd] at lt
  exact Nat.ne_of_lt lt

private theorem eleven_ne_zero : MemCell.of .nat 11 ≠ MemCell.of .nat 0 := fun h => by
  have := congrArg (MemCell.readAs · .nat) h
  simp at this

/-- No `Tiling` exists for the floor-divided launch: at block size 2 no CTA stores
`ref 4 = 11` into cell 4, which stays 0. -/
theorem floor_not_tiling : ¬ Nonempty (Tiling .triv kernel floorGrid zeros out 5 ref) := by
  rintro ⟨t⟩
  obtain ⟨i, -, val⟩ := t.covers two ⟨4, by decide⟩
  have := val _ (run zeros two i zeros.mem)
  simp only [paint] at this
  split_ifs at this with own
  · exact floor_cell4 two (by decide) i own.2.2
  · exact eleven_ne_zero this.symm

/-- At every block size that does not divide 5, the floor-divided launch is not equivalent
to the tiled launch at any configuration: on zeroed memory it reads back 0 at cell 4, the
tiled launch 11. -/
theorem floor_not_equiv (c d : Config) (nd : ¬ d.blockSize ∣ 5) :
    ¬ GridEquiv .triv (kernel c) (kernel d) (.grid (grid c)) (.grid (floorGrid d)) zeros window := by
  intro equiv
  let l := (Finset.univ : Finset (GridIndex (floorGrid d))).toList
  let order : BlockOrder (.grid (floorGrid d)) :=
    .grid l (Finset.nodup_toList _) (fun i => Finset.mem_toList.mpr (Finset.mem_univ i))
  obtain ⟨f, hf, kept⟩ := keeps zeros d 4 (floor_cell4 d nd) l zeros.mem
  obtain ⟨fin, ran, rfl⟩ := FusionProof.someOfMap
    ((FusionProof.runGrid .triv (kernel d) zeros l (Finset.nodup_toList _)
      (fun i => Finset.mem_toList.mpr (Finset.mem_univ i))).trans hf)
  obtain ⟨order', fin', ran', same⟩ := (equiv _).mpr ⟨order, fin, ran, rfl⟩
  have tiled : fin'.mem out 4 = ref ⟨4, by decide⟩ := (tiles zeros).output c order' ran' ⟨4, by decide⟩
  have : fin'.mem out 4 = fin.mem out 4 := congrFun same ⟨4, by decide⟩
  rw [tiled, kept] at this
  exact eleven_ne_zero this

#axiomsClean tiles
#axiomsClean readback
#axiomsClean attained
#axiomsClean tiledEquiv
#axiomsClean floor_dividing
#axiomsClean floor_not_tiling
#axiomsClean floor_not_equiv
#print_trust_assumptions tiling
#print_trust_assumptions attained

end FiveCellTiling

namespace ReadWriteAlias
private def g : Grid := ⟨[2]⟩
private def idx (n : Fin 2) : GridIndex g := fun a =>
  ⟨n.val, by have z : a.val = 0 := by have := a.isLt; change a.val < 1 at this; omega
             simp [Grid.dim,g,n.isLt]⟩
private def out : RegionName := "out"
private def k : AlgKernel := ⟨[],[out],[
  .store .nat [] (.region out (.programId 0)) (.constNat 7) .none,
  .assign .nat [] "discarded" (.load .nat (.region out (.constNat 1)) .none)]⟩
private def state : BlockState := { (default : BlockState) with mem := fun _ _ => .of .nat 7 }

private theorem wrote :
    (out,1) ∈ (stmtsFoot k.body (state.withGridIndex (idx 1))).2 := by
  simp [k, stmtsFoot, stmtFoot, Foot.seq, accessCells, MaskOpt.Active,
    BlockState.withGridIndex, GridIndex.toPids, g, idx, out, stepStmt]

private theorem readIgnored :
    (out,1) ∈ (stmtsFoot k.body (state.withGridIndex (idx 0))).1 := by
  simp [k, stmtsFoot, stmtFoot, Foot.seq, memReads, opReads, maskReads,
    accessCells, MaskOpt.Active, BlockState.withGridIndex, GridIndex.toPids, g, idx, out, stepStmt]

private theorem writes_only (n : Fin 2) :
    (stmtsFoot k.body (state.withGridIndex (idx n))).2 = {(out,n.val)} := by
  ext c
  simp [k, stmtsFoot, stmtFoot, Foot.seq, accessCells, MaskOpt.Active,
    BlockState.withGridIndex, GridIndex.toPids, g, idx, out, stepStmt]

theorem write_only_check_misses_conflict :
    Disjoint (stmtsFoot k.body (state.withGridIndex (idx 0))).2
      (stmtsFoot k.body (state.withGridIndex (idx 1))).2 := by
  rw [writes_only, writes_only]
  simp

theorem cannot_drop_read (r w : GridIndex g → CellSet)
    (covered : ∀ i, AccessCover k state i (r i) (w i)) : ¬ BlockIndependent r w := by
  intro apart
  have wr := (covered (idx 1) state.mem).2 wrote
  have rd := (covered (idx 0) state.mem).1 readIgnored
  have ne : idx 1 ≠ idx 0 := by
    intro h; have := congrArg (fun i : GridIndex g => (i ⟨0,by decide⟩).val) h; cases this
  exact Set.disjoint_left.mp (apart _ _ ne) wr (Or.inl rd)

private def overwrite : AlgKernel := ⟨[], [out], [
  .store .nat [] (.region out (.constNat 0)) (.constNat 7) .none]⟩
private def increment : AlgKernel := ⟨[out], [out], [
  .store .nat [] (.region out (.constNat 0))
    (.add .nat .nil (.load .nat (.region out (.constNat 0)) .none) (.constNat 1)) .none]⟩

private def runVisits (jobs : List (AlgKernel × GridIndex g)) : Option Memory :=
  jobs.foldlM (fun m ki => visit .triv ki.1 state ki.2 m) state.mem

/-- Both blocks overwrite the same intermediate. Two producer visits then
two consumer visits produce 9; fusing each producer with its consumer gives
8. Every visit executes the actual statements on the preceding memory. -/
theorem aliasChangesOutput :
    ((runVisits [(overwrite,idx 0),(overwrite,idx 1),(increment,idx 0),(increment,idx 1)]).map
      fun m => (m out 0).readAs .nat) = some (some 9) ∧
    ((runVisits [(overwrite,idx 0),(increment,idx 0),(overwrite,idx 1),(increment,idx 1)]).map
      fun m => (m out 0).readAs .nat) = some (some 8) := by
  constructor <;> simp [runVisits, List.foldlM, visit, overwrite, increment, execR_triv, exec,
    stepStmts, stepStmt] <;> rfl

end ReadWriteAlias

/-! #240 negative example: fusion across an aliasing store. Both blocks store 7 to
`out[0]` and then increment it. Every premise of `fusion` except `apart` holds, and
the conclusion fails: the two-pass launch reads back 9, while every fused order
reads back 8. So `apart` cannot be dropped, and through `fusion` it is refuted for
these footprints. -/
namespace AliasFusion

private abbrev grid := FusionPair.grid
private def overwrite := ReadWriteAlias.overwrite
private def increment := ReadWriteAlias.increment
private def fused : AlgKernel := ⟨["out"], ["out"], overwrite.body ++ increment.body⟩
private def cell0 (_ : GridIndex grid) : CellSet := {((("out" : RegionName), 0))}
private def obs (m : Memory) : Option Nat := (m "out" 0).readAs .nat

private theorem overwriteExec (s : BlockState) (i : GridIndex grid) (m : Memory) :
    visit .triv overwrite s i m = some (FusionPair.store m "out" 0 7) := by
  simp [visit, overwrite, ReadWriteAlias.overwrite, ReadWriteAlias.out,
    execR_triv, exec, stepStmts, stepStmt, BlockState.withGridIndex, BlockState.writeMemTyped]
  rfl

private theorem incrementExec (s : BlockState) (i : GridIndex grid) (m : Memory) :
    visit .triv increment s i m =
      some (FusionPair.store m "out" 0 (FusionPair.loaded m "out" 0 + 1)) := by
  simp [visit, increment, ReadWriteAlias.increment, ReadWriteAlias.out,
    FusionPair.loaded, execR_triv, exec, stepStmts, stepStmt, BlockState.withGridIndex,
    BlockState.writeMemTyped]
  rfl

private theorem combined (s : BlockState) (i : GridIndex grid) (m : Memory) :
    visit .triv fused s i m = (visit .triv overwrite s i m).bind (visit .triv increment s i) := by
  simp [visit, fused, overwrite, increment, ReadWriteAlias.overwrite, ReadWriteAlias.increment,
    ReadWriteAlias.out, execR_triv, exec, stepStmts, stepStmt, BlockState.withGridIndex,
    BlockState.withPids, BlockState.withNumPids, BlockState.writeMemTyped,
    BlockState.readMemValue, BlockState.readMemTyped]

private theorem fusedObs (s : BlockState) (i : GridIndex grid) (m : Memory) :
    ∃ f, visit .triv fused s i m = some f ∧ obs f = some 8 := by
  rw [combined, overwriteExec]
  simp only [Option.bind_some]
  rw [incrementExec]
  exact ⟨_, rfl, by simp [obs, FusionPair.store, FusionPair.loaded]⟩

private theorem foldEight (s : BlockState) :
    ∀ (l : List (GridIndex grid)) (m f : Memory), l ≠ [] →
      l.foldlM (fun m i => visit .triv fused s i m) m = some f → obs f = some 8 := by
  intro l
  induction l with
  | nil => intro _ _ ne; exact absurd rfl ne
  | cons i t ih =>
    intro m f _ h
    obtain ⟨m', hm', o⟩ := fusedObs s i m
    rw [List.foldlM_cons, hm'] at h
    change List.foldlM _ m' t = some f at h
    cases t with
    | nil => cases h; exact o
    | cons j t' => exact ih m' f (List.cons_ne_nil _ _) h

private theorem storeCell0 {i : GridIndex grid} (reads : CellSet) (value : Memory → Nat)
    (stable : ∀ m n, (∀ c ∈ reads, m c.1 c.2 = n c.1 c.2) → value m = value n) :
    LocalEffect (fun m => some (FusionPair.store m "out" 0 (value m))) reads (cell0 i) := by
  constructor
  · intro m
    refine ⟨_, rfl, ?_⟩
    rintro ⟨k, j⟩ off
    have h : ¬ (k = "out" ∧ j = 0) := by simpa [cell0] using off
    simp [FusionPair.store, h]
  · intro m n f t hf ht agree c hc
    cases hf
    cases ht
    obtain rfl : c = (("out" : RegionName), 0) := hc
    simp [FusionPair.store, stable m n agree]

/-- All premises of `fusion` but `apart` hold for the aliasing pair, the two-pass
launch reads back 9, and no fused order reads back 9. -/
theorem aliasBreaksFusion (s : BlockState) :
    (∀ i, LocalEffect (visit .triv overwrite s i) ∅ (cell0 i)) ∧
    (∀ i, LocalEffect (visit .triv increment s i) (cell0 i) (cell0 i)) ∧
    (∀ (i : GridIndex grid) m, visit .triv fused s i m =
      (visit .triv overwrite s i m).bind (visit .triv increment s i)) ∧
    TwoPassOutput .triv overwrite increment grid s obs (some 9) ∧
    ¬ GridOutput .triv fused (.grid grid) s obs (some 9) := by
  refine ⟨fun i => ?_, fun i => ?_, combined s, ?_, ?_⟩
  · rw [funext (overwriteExec s i)]
    exact storeCell0 ∅ (fun _ => 7) (fun _ _ _ => rfl)
  · rw [funext (incrementExec s i)]
    apply storeCell0
    intro m n h
    unfold FusionPair.loaded
    rw [h (("out" : RegionName), 0) (by simp [cell0])]
  · let mid := (runPartition .triv overwrite FusionPair.forward s).getD s
    let final := (runPartition .triv increment FusionPair.forward {s with mem := mid.mem}).getD s
    refine ⟨FusionPair.forward, FusionPair.forward, mid, final, ?_, ?_, ?_⟩ <;>
      simp [mid, final, FusionPair.forward, runPartition, List.foldlM, execR_triv, overwrite,
        increment, ReadWriteAlias.overwrite, ReadWriteAlias.increment, ReadWriteAlias.out, obs,
        exec, stepStmts, stepStmt] <;> rfl
  · rintro ⟨order, final, h, hobs⟩
    cases order with
    | grid l nd al =>
      have e := FusionProof.runGrid .triv fused s l nd al
      rw [h] at e
      have ne : l ≠ [] := fun eq => by have := al (FusionPair.idx 0); rw [eq] at this; cases this
      have := foldEight s l s.mem final.mem ne (by simpa using e.symm)
      rw [this] at hobs
      cases hobs

/-- Through `fusion`, block independence fails for these footprints. -/
theorem aliasNotIndependent :
    ¬ BlockIndependent (fun i : GridIndex grid => (∅ : CellSet) ∪ cell0 i)
      (fun i => cell0 i ∪ cell0 i) := by
  intro apart
  obtain ⟨wLocal, iLocal, combine, two, notFused⟩ := aliasBreaksFusion default
  exact notFused ((fusion .triv overwrite increment fused grid default (fun _ => ∅) cell0 cell0
    cell0 obs wLocal iLocal apart combine).2.2.2 (some 9) |>.mp two)

#axiomsClean aliasBreaksFusion
#axiomsClean aliasNotIndependent

end AliasFusion

/-! #240 worked example: naive versus fused softmax over two rows of width two, one
row per block. The naive program is two launches: `numerator` takes the row
maximum and stores `exp (x - max)` to `e` (elementwise after a row maximum), and
`normalize` sums the row of `e` and divides (the following reduction). The fused
launch runs both bodies in one block visit; it still stores `e`, because the
`combine` premise of `fusion` compares whole memories per visit (the conclusion
compares only the observation). The real-valued `.triv` model is used. -/
namespace Softmax

private abbrev grid := FusionPair.grid
private def pid (i : GridIndex grid) := i.toPids 0
private def col (j : Nat) : Op .nat [] :=
  .add .nat .nil (.mul .nat .nil (.programId 0) (.constNat 2)) (.constNat j)
private def ld (r : RegionName) (j : Nat) : Op .real [] := .load .real (.region r (col j)) .none
private def rowMax : Stmt := .assign .real [] "m" (.max2 .nil (ld "x" 0) (ld "x" 1))
private def num (j : Nat) : Stmt :=
  .store .real [] (.region "e" (col j)) (.exp (.sub .real .nil (ld "x" j) (.ref .real [] "m"))) .none
private def rowSum : Stmt := .assign .real [] "s" (.add .real .nil (ld "e" 0) (ld "e" 1))
private def norm (j : Nat) : Stmt :=
  .store .real [] (.region "out" (col j)) (.div .real .nil (ld "e" j) (.ref .real [] "s")) .none
private def numerator : AlgKernel := ⟨["x"], ["e"], [rowMax, num 0, num 1]⟩
private def normalize : AlgKernel := ⟨["e"], ["out"], [rowSum, norm 0, norm 1]⟩
private def fused : AlgKernel := ⟨["x"], ["e", "out"], numerator.body ++ normalize.body⟩

private def put (m : Memory) (r : RegionName) (o : Nat) (v : ℝ) : Memory := fun k j =>
  if k = r ∧ j = o then MemCell.real v else m k j
private def rd (m : Memory) (r : RegionName) (o : Nat) : ℝ :=
  match (m r o).readAs .real with
  | some (some v) => v
  | _ => 0
/-- Stores `f a b` and `g a b` at row `p` of `dst`, where `a`, `b` is row `p` of `src`. -/
private def rowOp (src dst : RegionName) (f g : ℝ → ℝ → ℝ) (m : Memory) (p : Nat) : Memory :=
  let a := rd m src (p*2); let b := rd m src (p*2+1)
  put (put m dst (p*2) (f a b)) dst (p*2+1) (g a b)
private def numMem := rowOp "x" "e" (fun a b => Real.exp (a - max a b)) (fun a b => Real.exp (b - max a b))
private def normMem := rowOp "e" "out" (fun a b => a / (a + b)) (fun a b => b / (a + b))
private def row (r : RegionName) (i : GridIndex grid) : CellSet := {(r, pid i*2), (r, pid i*2+1)}

private theorem numExec (s : BlockState) (i : GridIndex grid) (m : Memory) :
    visit .triv numerator s i m = some (numMem m (pid i)) := by
  simp [visit, numerator, rowMax, num, ld, col, execR_triv, exec, stepStmts, stepStmt,
    BlockState.withGridIndex, BlockState.writeMemTyped]
  rfl

private theorem normExec (s : BlockState) (i : GridIndex grid) (m : Memory) :
    visit .triv normalize s i m = some (normMem m (pid i)) := by
  simp [visit, normalize, rowSum, norm, ld, col, execR_triv, exec, stepStmts, stepStmt,
    BlockState.withGridIndex, BlockState.writeMemTyped]
  rfl

private theorem combined (s : BlockState) (i : GridIndex grid) (m : Memory) :
    visit .triv fused s i m = (visit .triv numerator s i m).bind (visit .triv normalize s i) := by
  simp [visit, fused, numerator, normalize, rowMax, num, rowSum, norm, ld, col, execR_triv, exec,
    stepStmts, stepStmt, BlockState.withGridIndex, BlockState.withPids, BlockState.withNumPids,
    BlockState.writeMemTyped, BlockState.readMemValue,
    BlockState.readMem, BlockState.writeMem, BlockState.setReg]

private theorem rowEffect (i : GridIndex grid) (src dst : RegionName) (f g : ℝ → ℝ → ℝ) :
    LocalEffect (fun m => some (rowOp src dst f g m (pid i))) (row src i) (row dst i) := by
  constructor
  · intro m
    refine ⟨_, rfl, ?_⟩
    rintro ⟨k, j⟩ off
    have h0 : ¬ (k = dst ∧ j = pid i*2) := fun h => off (by rw [h.1, h.2]; exact Or.inl rfl)
    have h1 : ¬ (k = dst ∧ j = pid i*2+1) := fun h => off (by rw [h.1, h.2]; exact Or.inr rfl)
    simp [rowOp, put, h0, h1]
  · intro m n f' t hf ht agree c hc
    cases hf
    cases ht
    have a0 := agree (src, pid i*2) (Or.inl rfl)
    have a1 := agree (src, pid i*2+1) (Or.inr rfl)
    simp only [rowOp, rd, a0, a1]
    rcases hc with rfl | rfl <;> simp [put]

private theorem rowIdx {r : RegionName} {i : GridIndex grid} {c : RegionName × Nat}
    (h : c ∈ row r i) : c.2 / 2 = pid i := by
  rcases (h : c = (r, pid i*2) ∨ c = (r, pid i*2+1)) with rfl | rfl <;> dsimp only <;> omega

/-- Every premise of `fusion` for naive versus fused softmax. -/
theorem premises (s : BlockState) :
    (∀ i, LocalEffect (visit .triv numerator s i) (row "x" i) (row "e" i)) ∧
    (∀ i, LocalEffect (visit .triv normalize s i) (row "e" i) (row "out" i)) ∧
    BlockIndependent (fun i => row "x" i ∪ row "e" i) (fun i => row "e" i ∪ row "out" i) ∧
    ∀ (i : GridIndex grid) m, visit .triv fused s i m =
      (visit .triv numerator s i m).bind (visit .triv normalize s i) := by
  refine ⟨fun i => ?_, fun i => ?_, ?_, combined s⟩
  · rw [funext (numExec s i)]; exact rowEffect i _ _ _ _
  · rw [funext (normExec s i)]; exact rowEffect i _ _ _ _
  · intro i j ne
    have diff : pid i ≠ pid j := fun eq => ne (FusionPair.pid_injective eq)
    apply Set.disjoint_left.mpr
    intro p hp hq
    have l : p.2 / 2 = pid i := by rcases hp with h | h <;> exact rowIdx h
    have r : p.2 / 2 = pid j := by rcases hq with (h | h) | (h | h) <;> exact rowIdx h
    exact diff (l.symm.trans r)

private def outputs (m : Memory) : ℝ × ℝ × ℝ × ℝ :=
  (rd m "out" 0, rd m "out" 1, rd m "out" 2, rd m "out" 3)

/-- `fusion` applied to naive and fused softmax at every initial state and output. -/
theorem softmaxFusion (s : BlockState) (out : ℝ × ℝ × ℝ × ℝ) :
    TwoPassOutput .triv numerator normalize grid s outputs out ↔
      GridOutput .triv fused (.grid grid) s outputs out := by
  obtain ⟨numLocal, normLocal, apart, combine⟩ := premises s
  exact (fusion .triv numerator normalize fused grid s (row "x") (row "e") (row "e") (row "out")
    outputs numLocal normLocal apart combine).2.2.2 out

/-- Subtracting the row maximum does not change softmax. -/
theorem shifted (a b c : ℝ) :
    Real.exp (c - max a b) / (Real.exp (a - max a b) + Real.exp (b - max a b)) =
      Real.exp c / (Real.exp a + Real.exp b) := by
  rw [Real.exp_sub, Real.exp_sub, Real.exp_sub, ← add_div,
    div_div_div_cancel_right₀ (Real.exp_pos _).ne']

/-- The textbook softmax of the two rows of `x` in `m`. -/
def expected (m : Memory) : ℝ × ℝ × ℝ × ℝ :=
  let x := rd m "x"
  (Real.exp (x 0) / (Real.exp (x 0) + Real.exp (x 1)),
   Real.exp (x 1) / (Real.exp (x 0) + Real.exp (x 1)),
   Real.exp (x 2) / (Real.exp (x 2) + Real.exp (x 3)),
   Real.exp (x 3) / (Real.exp (x 2) + Real.exp (x 3)))

/-- The fused launch reads back the textbook softmax of both rows, and so, through
`softmaxFusion`, does the naive two-launch program. -/
theorem softmaxReadback (s : BlockState) :
    GridOutput .triv fused (.grid grid) s outputs (expected s.mem) ∧
      TwoPassOutput .triv numerator normalize grid s outputs (expected s.mem) := by
  have fusedExec : ∀ i m, visit .triv fused s i m = some (normMem (numMem m (pid i)) (pid i)) := by
    intro i m
    rw [combined, numExec, Option.bind_some, normExec]
  have run := FusionProof.runGrid .triv fused s [FusionPair.idx 0, FusionPair.idx 1]
    (by simp [FusionPair.distinct]) (fun i => by simpa using FusionPair.indices i)
  simp only [List.foldlM_cons, List.foldlM_nil, fusedExec] at run
  obtain ⟨final, h, hmem⟩ := FusionProof.someOfMap run
  have grid' : GridOutput .triv fused (.grid grid) s outputs (expected s.mem) := by
    refine ⟨_, final, h, ?_⟩
    rw [hmem]
    simp [outputs, expected, normMem, numMem, rowOp, put, rd, pid, FusionPair.idx,
      GridIndex.toPids, Grid.rank, FusionPair.grid, shifted, MemCell.real]
  exact ⟨grid', (softmaxFusion s _).mpr grid'⟩

#axiomsClean premises
#axiomsClean softmaxFusion
#axiomsClean shifted
#axiomsClean softmaxReadback

end Softmax

end
end VeriTile.Equiv.Optimization
