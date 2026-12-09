import VeriTile.Staging.Equiv.EquivSpec
import VeriTile.Staging.Dist.ProtocolSpec
import VeriTile.Triton.DSL
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions
import VeriTile.Triton.Float.ReportedAdmission

/-! V1.1 optimization contracts (#237). The five statement rows are fusion (#240),
tiling (#241), Reduction.reorder (#242), pipeline (#243) and Chunked.overlap (#244)
in this module. The user signed Reduction.reorder on 2026-12-04 (decision list bx);
the other four remain unsigned candidates for the freeze. Fusion (#240), tiling (#241)
and Chunked.overlap (#244) are proved; the remaining staged proof obligation
belongs to its linked implementation ticket.
The per-block operations below call the same `execR` as `GridEquiv`. Safety
accounts for read/write as well as write/write interference, and totality is
required for every legal block order. Distributed results use both inclusions
of output sets, safety on every reachable prefix and existence of a complete
run on each side. Existential completion allows other schedules to deadlock.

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
Tiling requires a nonempty window with each index covered once. Five real output
cells exercise two full width-two CTAs and a partial final tile.
The 3/2 boundary rejects a truncated grid. A floor-divided grid is equivalent when the
block size divides five and changes the output at every other block size; it admits no `Tiling`.
Reduction requires a nonempty output. The identity schedule uses no rules
and two distinct three-input FP32 kernels use the reported reassociation rule, as
do two kernels whose programs each write two cells at a `pid`-dependent offset.
The ring witness visits ten items over three nonempty stages and rejects
stage modulus in an actual racing execution. In chunk overlap, deleting the
first wait races at its own payload word in three actual scheduler steps. -/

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

/-- #240. Elementwise→reduction is covered when each block's consumer reads only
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

/-- The output window covers every logical index once, including a partial
last tile. No other block may write that cell. The per-block result is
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
    i.toPids 0 = j.val / c.blockSize ∧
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
    obtain ⟨i, hw, -, val⟩ := tiles.covers c j
    subst same
    exact (inv.2 i (Or.inr (al i)) (out, j.val) hw).trans (val (E i) (hE i))

end Tiling

/-- #241. The `Tiling` witness supplies block independence for both configurations.
`R` is arbitrary. Both grids must succeed in every order and agree on all active output cells. -/
theorem tiling (R : RoundingModel) (kernel : Config → AlgKernel) (grid : Config → Grid)
    (s : BlockState) (out : RegionName) (n : Nat) (reference : Fin n → MemCell)
    (nonempty : 0 < n) (tiles : Tiling R kernel grid s out n reference) (c d : Config) :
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
    refine ⟨only, Set.mem_univ _, by simp [GridIndex.toPids, one, Grid.rank], ?_⟩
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
    refine ⟨i, owned, rfl, ?_⟩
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

example (s : BlockState) (c d : Config) :
    GridEquiv .triv (kernel c) (kernel d) (.grid (grid c)) (.grid (grid d)) s
      (fun m (j : Fin 5) => m out j.val) :=
  (tiling .triv kernel grid s out 5 ref (by decide) (tiles s) c d).2.2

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
  exact (tiling .triv kernel grid s out 5 ref (by decide) (tiles s) c d).2.2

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
  obtain ⟨i, -, -, val⟩ := t.covers two ⟨4, by decide⟩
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


namespace Reduction
open FP.Equational

/-- Rebracketing and local exchanges preserve the leaves, including padding.
Only the specific move used needs a derivation in the caller's upstream
compute-statement table. A no-op schedule needs no numerical rule. -/
inductive Moves (rules : Spec.Assumptions ComputeStmt) : ReductionTree n → ReductionTree n → Prop where
  | same (a) : Moves rules a a
  | associate (law : Spec.Derivation rules associateLHS associateRHS) (a b c) :
      Moves rules (.add (.add a b) c) (.add a (.add b c))
  | exchange (law : Spec.Derivation rules commuteLHS commuteRHS) (a b) :
      Moves rules (.add a b) (.add b a)
  | inside : Moves rules a b → Moves rules c d → Moves rules (.add a c) (.add b d)
  | reverse : Moves rules a b → Moves rules b a
  | compose : Moves rules a b → Moves rules b c → Moves rules a c

theorem Moves.terms {a b : ReductionTree n} (moves : Moves rules a b)
    (xs : Fin n → Term α) (zero : Term α) :
    TermEq rules (a.expand xs zero).eval (b.expand xs zero).eval := by
  induction moves with
  | same => exact .refl _
  | associate law _ _ _ => exact .addAssociate law _ _ _
  | exchange law _ _ => exact .addCommute law _ _
  | inside _ _ ih₁ ih₂ => exact TermEq.addCongr ih₁ ih₂
  | reverse _ ih => exact .symm ih
  | compose _ _ ih₁ ih₂ => exact .trans ih₁ ih₂

/-- The two actual executions expose the trees of their floating outputs.
The leaves are shared input terms at each output position; scratch frames and
successful execution hold for every input and every upstream addition schedule. -/
def Exposes (lhs rhs : KernelIO₁) (a b : ReductionPlan n) : Prop :=
  FP.Structural.IO₁PrivateScratch lhs ∧ FP.Structural.IO₁PrivateScratch rhs ∧
  ∀ (α : Type) [Inhabited α] (schedules : Schedules) (s : FP.Structural.State (Term α)),
    ∃ x y, FP.Structural.exec (algebra schedules) lhs.kernel s = some x ∧
      FP.Structural.exec (algebra schedules) rhs.kernel s = some y ∧
      FP.Structural.IO₁Frame lhs s x ∧ FP.Structural.IO₁Frame rhs s y ∧
      ∀ j : Fin lhs.Bout, ∃ (xs : Fin n → Term α) (zero : Term α),
        x.mem lhs.out (lhs.write (s.pids 0) + j.val) = .mk .real (a.tree.expand xs zero).eval ∧
        y.mem rhs.out (rhs.write (s.pids 0) + j.val) = .mk .real (b.tree.expand xs zero).eval

/-- #242. Split-K, Stream-K and sequential/tree schedules select plans and
fill `Exposes` for their own kernels. The conclusion is upstream's
implementation equivalence under exactly the supplied rule table. -/
theorem reorder (lhs rhs : KernelIO₁) (a b : ReductionPlan n)
    (rules : Spec.Assumptions ComputeStmt)
    (_outputNonempty : 0 < lhs.Bout) (signature : FP.Structural.io₁Signature lhs = FP.Structural.io₁Signature rhs)
    (exposes : Exposes lhs rhs a b) (moves : Moves rules a.tree b.tree) :
    Spec.Equiv lhs rhs rules := by
  apply Spec.FloatingPoint.ofNumerical (structural := FP.Structural.IO₁Equiv) rfl signature
  obtain ⟨lp, rp, run⟩ := exposes
  refine ⟨lp, rp, fun α _ schedules s => ?_⟩
  obtain ⟨x, y, hx, hy, fx, fy, observed⟩ := run α schedules s
  refine ⟨x, y, hx, hy, fun j => ?_, fx, fy⟩
  obtain ⟨xs, zero, l, r⟩ := observed j
  exact ⟨.real, _, _, l, r, moves.terms xs zero⟩

#print_fp_assumptions reorder

private def inputName : RegionName := "x"
private def outputName : RegionName := "reduced"

private def copyScalar (src dst : RegionName) : ComputeKernel := triton {
  x := tl.load($(src) + 0, dtype=tl.float32)
  tl.store($(dst) + 0, x)
}

private def scalarIO : KernelIO₁ where
  kernel := copyScalar inputName outputName
  inp := inputName
  out := outputName
  Bin := 1
  Bout := 1
  read := fun _ => 0
  write := fun _ => 0

private def singletonPlan : ReductionPlan 1 where
  tree := .input 0
  padding := 0
  valid := by decide

open FP.Structural in
private theorem scalarRun {α : Type} [Inhabited α] (model : FP.Structural.Algebra α)
    (s : FP.Structural.State α) :
    ∃ f v, FP.Structural.exec model scalarIO.kernel s = some f ∧
      f.mem outputName 0 = .mk .real v ∧ FP.Structural.IO₁Frame scalarIO s f := by
  simp [scalarIO, copyScalar, FP.Structural.exec, FP.Structural.run, FP.Structural.step, FP.Structural.IO₁Frame, evalExpr, evalComputeOp, evalOp_unfold,
    FP.Structural.store, TileShape.allIndices, Region.cast, ComputeDType.eraseDType]
  intro r o hout
  exact (State.write_other _ outputName r 0 o _ hout).trans rfl

/-- The headline's premises are jointly inhabited with a real scalar load
and store, a nonempty output window, one input leaf and the empty rule set. -/
theorem reorderPremises :
    0 < scalarIO.Bout ∧ FP.Structural.io₁Signature scalarIO = FP.Structural.io₁Signature scalarIO ∧
    Exposes scalarIO scalarIO singletonPlan singletonPlan ∧
    Moves [] singletonPlan.tree singletonPlan.tree := by
  refine ⟨by decide, rfl, ⟨by simp [FP.Structural.IO₁PrivateScratch, scalarIO],
    by simp [FP.Structural.IO₁PrivateScratch, scalarIO], ?_⟩, .same _⟩
  intro α _ plans s
  obtain ⟨f, v, hf, hv, frame⟩ := scalarRun (algebra plans) s
  refine ⟨f, f, hf, hf, frame, frame, fun j => ?_⟩
  have hj : j.val = 0 := Nat.lt_one_iff.mp j.isLt
  refine ⟨fun _ => v, v, ?_, ?_⟩ <;> simpa [scalarIO, singletonPlan, ReductionTree.expand,
    SumTree.eval, hj] using hv

/-- The syntax-only ComputeStmt adapter has no strict certificates. An empty
table cannot change these scalar operation trees. This says nothing about
strict rewrites in a different guarded numerical adapter. -/
private theorem emptySyntax {a b : List ComputeStmt} (h : Spec.Derivation [] a b) : a = b := by
  induction h with
  | refl => rfl
  | atom _ member _ => cases member
  | symm _ ih => exact ih.symm
  | trans _ _ a b => exact a.trans b
  | frame _ _ _ ih => rw [ih]
  | strict proof => exact proof.elim

private def leftName {d sh} (e : ComputeExpr d sh) : Option RegName :=
  match e with
  | .compute (.alg _ (.add _ _ (.ref _ _ reg) _)) => some reg
  | _ => none

theorem emptyMoves {a b : ReductionTree n} (path : Moves [] a b) : a = b := by
  induction path with
  | same => rfl
  | associate law _ _ _ => cases emptySyntax law
  | exchange law _ _ =>
    have eq := emptySyntax law
    simp [commuteLHS, commuteRHS, fragment, plus, scalarRef] at eq
    have bad := congrArg leftName eq
    exact False.elim ((by decide : (some "a" : Option RegName) ≠ some "b") bad)
  | inside _ _ hx hy => rw [hx, hy]
  | reverse _ ih => exact ih.symm
  | compose _ _ hx hy => exact hx.trans hy

example : ¬ Moves [] (.add (.input (0 : Fin 2)) (.input 1))
    (.add (.input 1) (.input 0)) := by
  intro h
  cases emptyMoves h


/-- A nontrivial reassociation has exactly the evidence obligation carried by
the upstream reported FP32 rule. No unconditional floating-point law is added. -/
def reportedRule := FP.ReportedAdmission.fp32_add_assoc.bind associateLHS associateRHS

theorem reportedDerivation (evidence : Spec.EvidenceValidated reportedRule.rule reportedRule.evidence) :
    Spec.Derivation [reportedRule] associateLHS associateRHS :=
  .atom reportedRule (by simp) (FP.ReportedAdmission.fp32_add_assoc.admit _ _ evidence)

#print_fp_assumptions reportedDerivation

theorem reportedAssociation (a b c : ReductionTree n)
    (evidence : Spec.EvidenceValidated reportedRule.rule reportedRule.evidence) :
    Moves [reportedRule] (.add (.add a b) c) (.add a (.add b c)) :=
  .associate (reportedDerivation evidence) a b c

namespace ThreeInputs

private def readAt (i : Nat) : Op .real [] := .load .real (.region "x" (.constNat i)) .none
private def grouped (left : Bool) : Op .real [] :=
  if left then plus (plus (readAt 0) (readAt 1)) (readAt 2)
  else plus (readAt 0) (plus (readAt 1) (readAt 2))

private def io (left : Bool) : KernelIO₁ where
  kernel := .mk ["x"] ["y"] [.store .real [] (.region "y" (.constNat 0))
    (.compute (.alg .fp32 (grouped left))) .none]
  inp := "x"
  out := "y"
  Bin := 3
  Bout := 1
  read := fun _ => 0
  write := fun _ => 0

private def plan (left : Bool) : ReductionPlan 3 where
  tree := if left then .add (.add (.input 0) (.input 1)) (.input 2)
    else .add (.input 0) (.add (.input 1) (.input 2))
  padding := 0
  valid := by cases left <;> decide

private def inputs {α : Type} [Inhabited α] (s : FP.Structural.State (Term α))
    (i : Fin 3) : Term α := (s.mem "x" i.val).read .real

private theorem runThree {α : Type} [Inhabited α] (plans : Schedules)
    (s : FP.Structural.State (Term α)) (left : Bool) :
    ∃ f, FP.Structural.exec (algebra plans) (io left).kernel s = some f ∧
      f.mem "y" 0 = .mk .real ((plan left).tree.expand (inputs s) default).eval ∧
      FP.Structural.IO₁Frame (io left) s f := by
  open FP.Structural in
  cases left <;>
    simp [io, grouped, readAt, plus, FP.Structural.exec, run, FP.Structural.step, evalExpr, evalComputeOp, evalOp_unfold,
      numeric, bop, store, TileShape.allIndices, Region.cast, ComputeDType.eraseDType,
      inputs, plan, ReductionTree.expand, SumTree.eval, Term.add, algebra, IO₁Frame]
  all_goals
    intro r o hout
    exact FP.Structural.State.write_other _ _ _ _ _ _ hout

/-- Both kernels expose their distinct addition trees on the same three physical inputs. -/
theorem exposesThree : Exposes (io Bool.true) (io Bool.false) (plan Bool.true) (plan Bool.false) := by
  refine ⟨by simp [FP.Structural.IO₁PrivateScratch, io],
    by simp [FP.Structural.IO₁PrivateScratch, io], ?_⟩
  intro α _ schedules s
  obtain ⟨x, hx, xout, xf⟩ := runThree schedules s Bool.true
  obtain ⟨y, hy, yout, yf⟩ := runThree schedules s Bool.false
  refine ⟨x, y, hx, hy, xf, yf, fun j => ⟨inputs s, default, ?_, ?_⟩⟩
  all_goals
    have hj : j.val = 0 := Nat.lt_one_iff.mp j.isLt
    first | simpa [io, hj] using xout | simpa [io, hj] using yout

/-- Reassociation of the two real FP32 kernels requires validation of the reported rule. -/
theorem threeTermReorder
    (evidence : Spec.EvidenceValidated reportedRule.rule reportedRule.evidence) :
    Spec.Equiv (io Bool.true) (io Bool.false) [reportedRule] :=
  reorder (io Bool.true) (io Bool.false) _ _ [reportedRule] (by decide) rfl exposesThree
    (reportedAssociation (.input 0) (.input 1) (.input 2) evidence)

#axiomsClean exposesThree
#axiomsClean threeTermReorder
#print_fp_assumptions threeTermReorder

end ThreeInputs

/-! Two outputs per program at a `pid`-dependent window: program `pid` reads
`x[6·pid .. 6·pid+5]` and writes `y[2·pid]` and `y[2·pid+1]`, each the sum of its
own three inputs, grouped left in one kernel and right in the other.

Free parameter of the signed `reorder` row: `KernelIO₁.read` (here `pid * 6`). The
statement does not constrain it: neither `reorder` nor `Exposes` nor `IO₁Equiv` ties it
to the kernel's actual loads, which enter only the signature equality (with `pid * 3`
this witness still builds). Binding it is deferred to the fusion/tiling round (owner,
2026-12-05, decision list bx follow-up). -/
namespace TwoOutputs

private def inputAt (k : Nat) : Op .nat [] :=
  .add .nat .nil (.mul .nat .nil (.programId 0) (.constNat 6)) (.constNat k)
private def outputAt (k : Nat) : Op .nat [] :=
  .add .nat .nil (.mul .nat .nil (.programId 0) (.constNat 2)) (.constNat k)
private def readAt (k : Nat) : Op .real [] := .load .real (.region "x" (inputAt k)) .none
private def grouped (left : Bool) (base : Nat) : Op .real [] :=
  if left then plus (plus (readAt base) (readAt (base + 1))) (readAt (base + 2))
  else plus (readAt base) (plus (readAt (base + 1)) (readAt (base + 2)))

private def io (left : Bool) : KernelIO₁ where
  kernel := .mk ["x"] ["y"]
    [.store .real [] (.region "y" (outputAt 0)) (.compute (.alg .fp32 (grouped left 0))) .none,
     .store .real [] (.region "y" (outputAt 1)) (.compute (.alg .fp32 (grouped left 3))) .none]
  inp := "x"
  out := "y"
  Bin := 6
  Bout := 2
  read := fun pid => pid * 6
  write := fun pid => pid * 2

private def plan (left : Bool) : ReductionPlan 3 where
  tree := if left then .add (.add (.input 0) (.input 1)) (.input 2)
    else .add (.input 0) (.add (.input 1) (.input 2))
  padding := 0
  valid := by cases left <;> decide

private def inputs {α : Type} [Inhabited α] (s : FP.Structural.State (Term α)) (base : Nat)
    (i : Fin 3) : Term α := (s.mem "x" (s.pids 0 * 6 + base + i.val)).read .real

private theorem runTwo {α : Type} [Inhabited α] (plans : Schedules)
    (s : FP.Structural.State (Term α)) (left : Bool) :
    ∃ f, FP.Structural.exec (algebra plans) (io left).kernel s = some f ∧
      f.mem "y" (s.pids 0 * 2 + 0) = .mk .real ((plan left).tree.expand (inputs s 0) default).eval ∧
      f.mem "y" (s.pids 0 * 2 + 1) = .mk .real ((plan left).tree.expand (inputs s 3) default).eval ∧
      FP.Structural.IO₁Frame (io left) s f := by
  open FP.Structural in
  cases left <;>
    simp [io, grouped, readAt, inputAt, outputAt, plus, FP.Structural.exec, run, FP.Structural.step,
      evalExpr, evalComputeOp, evalOp_unfold,
      numeric, bop, store, TileShape.allIndices, Region.cast, ComputeDType.eraseDType,
      inputs, plan, ReductionTree.expand, SumTree.eval, Term.add, algebra, IO₁Frame]
  all_goals
    intro r o h
    rw [FP.Structural.State.write_other _ _ _ _ _ _ (h.imp_right fun h => h.2),
      FP.Structural.State.write_other _ _ _ _ _ _ (h.imp_right fun h => h.1)]

/-- Both two-output kernels expose their distinct addition trees at both output
positions; each program reads its own six inputs and writes its own two cells. -/
theorem exposesTwo : Exposes (io Bool.true) (io Bool.false) (plan Bool.true) (plan Bool.false) := by
  refine ⟨by simp [FP.Structural.IO₁PrivateScratch, io],
    by simp [FP.Structural.IO₁PrivateScratch, io], ?_⟩
  intro α _ schedules s
  obtain ⟨x, hx, x0, x1, xf⟩ := runTwo schedules s Bool.true
  obtain ⟨y, hy, y0, y1, yf⟩ := runTwo schedules s Bool.false
  refine ⟨x, y, hx, hy, xf, yf, fun j => ?_⟩
  match j with
  | ⟨0, _⟩ => exact ⟨inputs s 0, default, by simpa [io] using x0, by simpa [io] using y0⟩
  | ⟨1, _⟩ => exact ⟨inputs s 3, default, by simpa [io] using x1, by simpa [io] using y1⟩

/-- Reassociation of the two two-output FP32 kernels requires validation of the reported rule. -/
theorem twoOutputReorder
    (evidence : Spec.EvidenceValidated reportedRule.rule reportedRule.evidence) :
    Spec.Equiv (io Bool.true) (io Bool.false) [reportedRule] :=
  reorder (io Bool.true) (io Bool.false) _ _ [reportedRule] (by decide) rfl exposesTwo
    (reportedAssociation (.input 0) (.input 1) (.input 2) evidence)

#axiomsClean exposesTwo
#axiomsClean twoOutputReorder

end TwoOutputs

end Reduction

open Dist.Protocol

/-- Sequential source loop: finish each item's owned output tile before the
next item. Only public output cells are compared to the pipelined execution. -/
def sequentialLoop (q : RingQueue) (a : Agent) : Option (List Instr) :=
  if a = q.consumer then some ((List.finRange q.items).flatMap fun i =>
    (List.finRange q.width).map fun k => store (q.address (.output i k)) (q.value i k))
  else none

def ringOutputs (q : RingQueue) (m : Addr → MemCell) (i : Fin q.items) (k : Fin q.width) :
    MemCell := m (q.address (.output i k))

/-- #243. Every positive stage count is permitted. The source front end owes
the `Realizes` link to the concrete ring, including both handshakes. Width
and trip count must be positive so the observation contains a real cell. -/
theorem pipeline (q : RingQueue) (l : Launch P) (s : DistState)
    (items : 0 < q.items) (width : 0 < q.width) (sound : SoundLaunch l)
    (code : Realizes l q.body) (accessible : q.AccessibleIn l.symm)
    (init : q.Initialized s) (reuse : q.WaitsOnReuse) (bits : q.UsesEpochBit) :
    let sequential := launch l (sequentialLoop q)
    Safe l s ∧ Completes l s ∧ Safe sequential s ∧ Completes sequential s ∧
      DistEquiv l sequential s (ringOutputs q) := by
  sorry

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

/-- With stage modulus in place of epoch parity there is a reachable race,
even though all three slots are distinct. The witness comes from a real Run. -/
example :
    let l := launch (Examples.exampleEnv Examples.writes) RingQueue.stageModulus.body
    ∃ sched final, Run l (l.initial RingQueue.threeStageInitial) sched final ∧ DataRace l final.history :=
  @RingQueue.ParityRace.stageModulus_races


namespace Chunked

/-- One message, a fresh publication word and a deterministic fragment of
receiver computation. The function sees precisely the published words,
input operands and current accumulators (in the documented order).
Each result has one destination. It may depend on all three input vectors. -/
structure Chunk where
  flag : Addr
  payload : List (Addr × MemCell)
  inputs : List Addr
  outputs : List Addr
  value : List MemCell → List MemCell → List MemCell → Fin outputs.length → MemCell

def Chunk.apply (c : Chunk) (w : CellWrites) (s : DistState) : DistState :=
  let values := c.value (c.payload.map (fun pv => s.cell pv.1)) (c.inputs.map s.cell)
    (c.outputs.map s.cell)
  (List.ofFn fun i : Fin c.outputs.length => (c.outputs[i], values i)).foldl
    (fun t pv => w.put t pv.1 pv.2) s

structure Cut where
  compute : List Chunk
  issue : Option (Event × AccessValue)

def awaitChunk (c : Chunk) (before : List Chunk) : Cut :=
  ⟨before, some (.wait (.word c.flag) .eq 1 (.atomic .sys .acquire), .noValue)⟩

def publish (chunks : List Chunk) : List Cut := chunks.flatMap fun c =>
  c.payload.map (fun pv => ⟨[], some (.access .store pv.1 .plain, .store pv.2)⟩) ++
    [⟨[], some (.bump ⟨.word c.flag, .set, 1, .atomic .sys .release⟩, .noValue)⟩]

/-- The chunk acquired at the previous cut executes before the next wait. -/
def eager (before : List Chunk) : List Chunk → List Cut
  | [] => [⟨before, none⟩]
  | c :: cs => awaitChunk c before :: eager [c] cs

/-- The same fragments execute in source order after every publication arrives. -/
def delayed (cs : List Chunk) : List Cut := cs.map (awaitChunk · []) ++ [⟨cs, none⟩]

structure Layout where
  publisher : Cta
  receiver : Cta
  chunks : List Chunk

def Cut.segment (b : Cut) (w : CellWrites) (a : Agent) : Segment where
  agent := a
  run s := some (b.compute.foldl (fun t c => c.apply w t) s)
  reads _ := {p | ∃ c ∈ b.compute, p ∈ c.payload.map Prod.fst ++ c.inputs ++ c.outputs}
  writes _ := {p | ∃ c ∈ b.compute, p ∈ c.outputs}

def program (xs : List Cut) (w : CellWrites) (a : Agent) : AgentProgram Nat where
  segment i := match xs[i]? with
    | some b => b.segment w a
    | none => idleSegment a
  next i _ := match xs[i]? >>= Cut.issue with
    | some (e,v) => .emitGroup ⟨a,e,v⟩ [] (fun _ => i+1)
    | none => .finish

def Layout.launch (q : Layout) (env : Launch P) (consumer : List Cut) : Launch Nat where
  program a := program (if a = .cta q.publisher then publish q.chunks
    else if a = .cta q.receiver then consumer else []) env.cells a
  start a := if a = .cta q.publisher ∨ a = .cta q.receiver then some 0 else none
  symm := env.symm
  reach := env.reach
  gridRank := env.gridRank
  abstractInitial := env.abstractInitial
  roster := env.roster
  cells := env.cells

/-- All published words are fresh across chunks. Private accumulator words
may recur across fragments, but never alias a published word. -/
structure Layout.Valid (q : Layout) (env : Launch P) (s : DistState) : Prop where
  /-- Segment confinement includes the complete launch state, beyond the
  read/write laws of an abstract event-cell implementation. -/
  canonicalWrites : env.cells.put = DistState.putCell
  different : q.publisher.rank ≠ q.receiver.rank
  dims : q.publisher.pid.length = env.gridRank q.publisher.rank ∧
    q.receiver.pid.length = env.gridRank q.receiver.rank
  fresh : (q.chunks.flatMap (fun c => c.flag :: c.payload.map Prod.fst)).Nodup
  separate : ∀ c ∈ q.chunks, ∀ p ∈ c.outputs ++ c.inputs,
    p ∉ q.chunks.flatMap (fun d => d.flag :: d.payload.map Prod.fst)
  outputVisible : ∀ c ∈ q.chunks, ∀ p ∈ c.outputs, ViewName.Visible (.cta q.receiver) p
  initial : ∀ c ∈ q.chunks, s.cell c.flag = .of .nat 0
  shared : ∀ c ∈ q.chunks, ∀ p ∈ c.flag :: c.payload.map Prod.fst,
    (∃ rank, p.space = .global rank) ∧
    AccessibleAt env.symm (.cta q.publisher) p ∧ AccessibleAt env.symm (.cta q.receiver) p
  localCells : ∀ c ∈ q.chunks, ∀ p ∈ c.inputs ++ c.outputs, AccessibleAt env.symm (.cta q.receiver) p

/-! ### Proof of `overlap` (#244)

Both receivers are instances of `OverlapProof.Consumer`: cut `r` awaits chunk `r`, and
every chunk is computed exactly once, after its wait. The invariant `OverlapProof.Inv`
holds on every reachable configuration of either launch, from the actual initial state.
It gives race freedom (each payload access is ordered by the flag's release/acquire
edge), fault freedom (the publisher never blocks; an unset flag is a well-formed blocked
wait) and a complete schedule (publish everything, then run the receiver). Every complete
configuration holds the published words followed by all chunk computations in source
order, independent of the consumer, which gives both inclusions of `DistEquiv`. -/

namespace OverlapProof

/-! ### Chunk effects on memory -/

private def putAll (ws : List (Addr × MemCell)) (t : DistState) : DistState :=
  ws.foldl (fun t pv => t.putCell pv.1 pv.2) t

private theorem putAll_frame {ws : List (Addr × MemCell)} {p : Addr} (h : p ∉ ws.map Prod.fst)
    (A : DistState) : (putAll ws A).cell p = A.cell p := by
  induction ws generalizing A with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.map_cons, List.mem_cons, not_or] at h
    simp only [putAll, List.foldl_cons] at ih ⊢
    rw [ih h.2]
    exact DistState.cell_putCell_ne _ h.1 _

private theorem putAll_cell (ws : List (Addr × MemCell)) (A B : DistState) (p : Addr) :
    (putAll ws A).cell p = if p ∈ ws.map Prod.fst then (putAll ws B).cell p else A.cell p := by
  induction ws generalizing A B with
  | nil => simp [putAll]
  | cons x xs ih =>
    simp only [putAll, List.foldl_cons] at ih ⊢
    rw [ih (A.putCell x.1 x.2) (B.putCell x.1 x.2)]
    by_cases hx : p ∈ xs.map Prod.fst
    · simp [hx]
    · by_cases e : p = x.1
      · subst e
        have := putAll_frame hx (B.putCell x.1 x.2)
        simp only [putAll] at this
        simp [hx, this]
      · simp [hx, e, DistState.cell_putCell_ne _ e]

private theorem putAll_mem {ws : List (Addr × MemCell)} (nd : (ws.map Prod.fst).Nodup)
    {pv : Addr × MemCell} (h : pv ∈ ws) (A : DistState) : (putAll ws A).cell pv.1 = pv.2 := by
  induction ws generalizing A with
  | nil => cases h
  | cons x xs ih =>
    simp only [List.map_cons, List.nodup_cons] at nd
    rcases List.mem_cons.mp h with rfl | h
    · have := putAll_frame nd.1 (A.putCell pv.1 pv.2)
      simp only [putAll, List.foldl_cons] at this ⊢
      rw [this]; simp
    · have := ih nd.2 h (A.putCell x.1 x.2)
      simpa only [putAll, List.foldl_cons] using this

/-- The memory effect of one chunk, written with `DistState.putCell`. -/
private def applyC (c : Chunk) (t : DistState) : DistState :=
  putAll (List.ofFn fun i : Fin c.outputs.length => (c.outputs[i],
    c.value (c.payload.map (fun pv => t.cell pv.1)) (c.inputs.map t.cell) (c.outputs.map t.cell) i)) t

private theorem apply_canon {w : CellWrites} (hw : w.put = DistState.putCell) (c : Chunk) :
    c.apply w = applyC c := by
  funext t
  simp only [applyC, Chunk.apply, hw]
  rfl

private def foot (c : Chunk) : List Addr := c.payload.map Prod.fst ++ c.inputs ++ c.outputs

private theorem applyC_eq (c : Chunk) (t : DistState) :
    applyC c t = putAll (List.ofFn fun i : Fin c.outputs.length => (c.outputs[i],
      c.value (c.payload.map (fun pv => t.cell pv.1)) (c.inputs.map t.cell)
        (c.outputs.map t.cell) i)) t := rfl

private theorem ofFn_fst (c : Chunk) (f : Fin c.outputs.length → MemCell) :
    (List.ofFn fun i : Fin c.outputs.length => (c.outputs[i], f i)).map Prod.fst = c.outputs := by
  rw [List.map_ofFn]
  exact List.ofFn_getElem

private theorem applyC_frame {c : Chunk} {p : Addr} (h : p ∉ c.outputs) (t : DistState) :
    (applyC c t).cell p = t.cell p := by
  rw [applyC_eq]; exact putAll_frame (by rwa [ofFn_fst]) t

private theorem applyC_agree (c : Chunk) {A B : DistState} (agree : ∀ p ∈ foot c, A.cell p = B.cell p)
    (p : Addr) : (applyC c A).cell p = if p ∈ c.outputs then (applyC c B).cell p else A.cell p := by
  have vals : (c.payload.map (fun pv => A.cell pv.1)) = c.payload.map (fun pv => B.cell pv.1) ∧
      c.inputs.map A.cell = c.inputs.map B.cell ∧ c.outputs.map A.cell = c.outputs.map B.cell := by
    refine ⟨List.map_congr_left fun pv h => agree _ ?_, List.map_congr_left fun x h => agree _ ?_,
      List.map_congr_left fun x h => agree _ ?_⟩
    · simp only [foot, List.mem_append, List.mem_map]; exact .inl (.inl ⟨pv, h, rfl⟩)
    · simp only [foot, List.mem_append]; exact .inl (.inr h)
    · simp only [foot, List.mem_append]; exact .inr h
  rw [applyC_eq, applyC_eq c B, vals.1, vals.2.1, vals.2.2, putAll_cell _ A B, ofFn_fst]

private def applyAll (L : List Chunk) (t : DistState) : DistState := L.foldl (fun t c => applyC c t) t

private theorem applyAll_frame (L : List Chunk) {p : Addr} (h : p ∉ L.flatMap Chunk.outputs)
    (A : DistState) : (applyAll L A).cell p = A.cell p := by
  induction L generalizing A with
  | nil => rfl
  | cons c cs ih =>
    simp only [List.flatMap_cons, List.mem_append, not_or] at h
    simp only [applyAll, List.foldl_cons] at ih ⊢
    rw [ih h.2, applyC_frame h.1]

private theorem applyAll_agree (L : List Chunk) {A B : DistState}
    (agree : ∀ p ∈ L.flatMap foot, A.cell p = B.cell p) (p : Addr) :
    (applyAll L A).cell p = if p ∈ L.flatMap Chunk.outputs then (applyAll L B).cell p else A.cell p := by
  induction L generalizing A B with
  | nil => simp [applyAll]
  | cons c cs ih =>
    have first := applyC_agree c (A := A) (B := B)
      (fun p hp => agree p (List.mem_append_left _ hp))
    have rest := ih (A := applyC c A) (B := applyC c B) (by
      intro x hx
      rw [first x]
      split
      · rfl
      · rename_i hc
        rw [applyC_frame hc]
        exact agree x (List.mem_append_right _ hx))
    simp only [applyAll, List.foldl_cons] at rest ⊢
    rw [rest]
    by_cases ho : p ∈ cs.flatMap Chunk.outputs
    · simp [ho]
    · have fr := applyAll_frame cs ho (applyC c B)
      simp only [applyAll] at fr
      by_cases hc : p ∈ c.outputs
      · simp [ho, hc, first, fr]
      · simp [ho, hc, first, List.flatMap_cons]

/-! ### Address facts from `Layout.Valid` -/

private def words (c : Chunk) : List Addr := c.flag :: c.payload.map Prod.fst

private def Pub (cs : List Chunk) (p : Addr) : Prop := ∃ c ∈ cs, p ∈ words c

private theorem sameChunk {cs : List Chunk} (fresh : (cs.flatMap words).Nodup) {c d : Chunk}
    (hc : c ∈ cs) (hd : d ∈ cs) {p : Addr} (pc : p ∈ words c) (pd : p ∈ words d) : c = d := by
  by_contra ne
  obtain ⟨-, pw⟩ := List.nodup_flatMap.mp fresh
  exact (List.Pairwise.forall (fun _ _ h => h.symm) pw hc hd ne) pc pd

private theorem wordsNodup {cs : List Chunk} (fresh : (cs.flatMap words).Nodup) {c : Chunk}
    (hc : c ∈ cs) : (words c).Nodup := (List.nodup_flatMap.mp fresh).1 c hc

private theorem flag_not_payload {cs : List Chunk} (fresh : (cs.flatMap words).Nodup) {c d : Chunk}
    (hc : c ∈ cs) (hd : d ∈ cs) : c.flag ∉ d.payload.map Prod.fst := by
  intro h
  have := sameChunk fresh hc hd (by simp [words]) (List.mem_cons_of_mem _ h)
  subst this
  exact (List.nodup_cons.mp (wordsNodup fresh hc)).1 h

private theorem payload_value {cs : List Chunk} (fresh : (cs.flatMap words).Nodup) {c d : Chunk}
    (hc : c ∈ cs) (hd : d ∈ cs) {pv pv' : Addr × MemCell} (h : pv ∈ c.payload) (h' : pv' ∈ d.payload)
    (same : pv.1 = pv'.1) : c = d ∧ pv = pv' := by
  have cd := sameChunk fresh hc hd (List.mem_cons_of_mem _ (List.mem_map_of_mem h))
    (same ▸ List.mem_cons_of_mem _ (List.mem_map_of_mem h'))
  subst cd
  exact ⟨rfl, List.inj_on_of_nodup_map (List.nodup_cons.mp (wordsNodup fresh hc)).2 h h' same⟩

/-! ### The publisher's items -/

private abbrev Item := Addr × MemCell × Bool

private def items (c : Chunk) : List Item :=
  c.payload.map (fun pv => (pv.1, pv.2, Bool.false)) ++ [(c.flag, .of .nat 1, Bool.true)]

private def itemCut : Item → Cut
  | (p, v, Bool.false) => ⟨[], some (.access .store p .plain, .store v)⟩
  | (p, _, Bool.true) => ⟨[], some (.bump ⟨.word p, .set, 1, .atomic .sys .release⟩, .noValue)⟩

private def allItems (cs : List Chunk) : List Item := cs.flatMap items

private theorem publish_eq (cs : List Chunk) : publish cs = (allItems cs).map itemCut := by
  simp [publish, allItems, items, List.map_flatMap, itemCut, Function.comp_def]

private theorem items_fst (c : Chunk) :
    List.Perm ((items c).map Prod.fst) (words c) := by
  simp only [items, words, List.map_append, List.map_map, List.map_cons, List.map_nil]
  exact List.perm_append_singleton _ _ |>.trans (by rfl)

private theorem allItems_nodup {cs : List Chunk} (fresh : (cs.flatMap words).Nodup) :
    ((allItems cs).map Prod.fst).Nodup := by
  rw [allItems, List.map_flatMap]
  exact (List.Perm.flatMap_left cs fun c _ => items_fst c).nodup_iff.mpr fresh


private theorem allItems_nodup' {cs : List Chunk} (fresh : (cs.flatMap words).Nodup) :
    (allItems cs).Nodup := List.Nodup.of_map _ (allItems_nodup fresh)

private theorem before_of_append {X Y Z : List Item} (hX : X = Y ++ Z) (nd : X.Nodup) {a b : Item}
    (ha : a ∈ Y) (hb : b ∈ Z) {i j : Nat} {hi : i < X.length} {hj : j < X.length}
    (ei : X[i] = a) (ej : X[j] = b) : i < j := by
  subst hX
  have disj := (List.nodup_append.mp nd).2.2
  have iY : i < Y.length := by
    by_contra ge
    rw [List.getElem_append_right (by omega)] at ei
    exact disj _ ha _ (ei ▸ List.getElem_mem ..) rfl
  have jZ : Y.length ≤ j := by
    by_contra lt
    rw [List.getElem_append_left (by omega)] at ej
    exact disj _ (ej ▸ List.getElem_mem ..) _ hb rfl
  omega

/-- In the publisher's item list, every payload item of a chunk precedes its flag item. -/
private theorem item_order {cs : List Chunk} (fresh : (cs.flatMap words).Nodup) {c : Chunk}
    (hc : c ∈ cs) {pv : Addr × MemCell} (hpv : pv ∈ c.payload) {i j : Nat}
    {hi : i < (allItems cs).length} {hj : j < (allItems cs).length}
    (ei : (allItems cs)[i] = (pv.1, pv.2, Bool.false))
    (ej : (allItems cs)[j] = (c.flag, .of .nat 1, Bool.true)) : i < j := by
  obtain ⟨A, B, eq⟩ := List.append_of_mem hc
  refine before_of_append (Y := A.flatMap items ++ c.payload.map (fun pv => (pv.1, pv.2, Bool.false)))
    (Z := (c.flag, .of .nat 1, Bool.true) :: B.flatMap items) ?_ (allItems_nodup' fresh) ?_ ?_ ei ej
  · simp [allItems, eq, items, List.flatMap_append]
  · exact List.mem_append_right _ (List.mem_map_of_mem hpv)
  · exact List.mem_cons_self ..

private theorem item_cases {cs : List Chunk} {x : Item} (hx : x ∈ allItems cs) :
    (∃ c ∈ cs, ∃ pv ∈ c.payload, x = (pv.1, pv.2, Bool.false)) ∨
      ∃ c ∈ cs, x = (c.flag, .of .nat 1, Bool.true) := by
  obtain ⟨c, hc, hx⟩ := List.mem_flatMap.mp hx
  simp only [items, List.mem_append, List.mem_map, List.mem_singleton] at hx
  rcases hx with ⟨pv, hpv, rfl⟩ | rfl
  · exact .inl ⟨c, hc, pv, hpv, rfl⟩
  · exact .inr ⟨c, hc, rfl⟩

private theorem item_pub {cs : List Chunk} {x : Item} (hx : x ∈ allItems cs) : Pub cs x.1 := by
  rcases item_cases hx with ⟨c, hc, pv, hpv, rfl⟩ | ⟨c, hc, rfl⟩
  · exact ⟨c, hc, List.mem_cons_of_mem _ (List.mem_map_of_mem hpv)⟩
  · exact ⟨c, hc, List.mem_cons_self ..⟩

/-! ### Consumers -/

private def waitIssue (c : Chunk) : Event × AccessValue :=
  (.wait (.word c.flag) .eq 1 (.atomic .sys .acquire), .noValue)

/-- A receiver cut list whose cut `r` awaits chunk `r` (the last cut awaits nothing), which
computes every chunk exactly once in order, and computes a chunk only after awaiting it. -/
private structure Consumer (cs : List Chunk) (C : List Cut) : Prop where
  length : C.length = cs.length + 1
  issue : ∀ r (h : r < C.length), C[r].issue = cs[r]?.map waitIssue
  flat : C.flatMap Cut.compute = cs
  before : ∀ r (h : r < C.length), ∀ c ∈ C[r].compute, ∃ r' < r, cs[r']? = some c

private theorem eager_shape (b cs : List Chunk) :
    (eager b cs).length = cs.length + 1 ∧
    (∀ r (h : r < (eager b cs).length), (eager b cs)[r].issue = cs[r]?.map waitIssue) ∧
    (eager b cs).flatMap Cut.compute = b ++ cs ∧
    ∀ r (h : r < (eager b cs).length),
      (eager b cs)[r].compute = if r = 0 then b else (cs[r-1]?).toList := by
  induction cs generalizing b with
  | nil =>
    refine ⟨rfl, fun r h => ?_, by simp [eager], fun r h => ?_⟩
    · have : r = 0 := by simp [eager] at h; omega
      subst this; rfl
    · have : r = 0 := by simp [eager] at h; omega
      subst this; rfl
  | cons c cs ih =>
    obtain ⟨len, iss, flat, comp⟩ := ih [c]
    refine ⟨by simp [eager, len], fun r h => ?_, by simp [eager, flat, awaitChunk], fun r h => ?_⟩
    · cases r with
      | zero => rfl
      | succ r => simpa [eager] using iss r (by simpa [eager] using h)
    · cases r with
      | zero => rfl
      | succ r =>
        simp only [eager, List.getElem_cons_succ]
        rw [comp r (by simpa [eager] using h)]
        cases r <;> simp

private theorem eager_consumer (cs : List Chunk) : Consumer cs (eager [] cs) := by
  obtain ⟨len, iss, flat, comp⟩ := eager_shape [] cs
  refine ⟨len, iss, by simpa using flat, fun r h c hc => ?_⟩
  rw [comp r h] at hc
  cases r with
  | zero => simp at hc
  | succ r =>
    simp only [Nat.add_one_ne_zero, if_false, Nat.add_sub_cancel, Option.mem_toList] at hc
    exact ⟨r, by omega, hc⟩

private theorem delayed_consumer (cs : List Chunk) : Consumer cs (delayed cs) := by
  refine ⟨by simp [delayed], fun r h => ?_, by simp [delayed, awaitChunk], fun r h c hc => ?_⟩
  · simp only [delayed, List.length_append, List.length_map, List.length_singleton] at h
    by_cases lt : r < cs.length
    · simp only [delayed]
      rw [List.getElem_append_left (by simpa using lt)]
      simp [awaitChunk, waitIssue, List.getElem?_eq_getElem lt]
    · obtain rfl : r = cs.length := by omega
      simp [delayed, List.getElem_append_right]
  · simp only [delayed, List.length_append, List.length_map, List.length_singleton] at h
    by_cases lt : r < cs.length
    · simp only [delayed] at hc
      rw [List.getElem_append_left (by simpa using lt)] at hc
      simp [awaitChunk] at hc
    · obtain rfl : r = cs.length := by omega
      simp [delayed, List.getElem_append_right] at hc
      obtain ⟨r', h', e⟩ := List.mem_iff_getElem.mp hc
      exact ⟨r', h', by simp [h', e]⟩

/-! ### Program counters -/

private def stg (xs : List Cut) (a : Agent) (n : Nat) : Option (Cursor Nat) :=
  if n % 2 = 0 then some (.ready (n / 2))
  else (xs[n / 2]? >>= Cut.issue).map fun ev => .waiting ⟨a, ev.1, ev.2⟩ [] (fun _ => n / 2 + 1)

private theorem next_cursor (xs : List Cut) (w : CellWrites) (a : Agent) (i : Nat) (σ : DistState) :
    ((program xs w a).next i σ).cursor = stg xs a (2 * i + 1) := by
  have h1 : (2 * i + 1) % 2 = 1 := by omega
  have h2 : (2 * i + 1) / 2 = i := by omega
  simp only [stg, h1, h2, one_ne_zero, if_false, program]
  cases h : xs[i]? >>= Cut.issue with
  | none => simp [Next.cursor]
  | some ev => simp [Next.cursor]

private theorem stg_even (xs : List Cut) (a : Agent) (i : Nat) :
    stg xs a (2 * i) = some (.ready i) := by
  simp [stg]

private theorem stg_ready {xs : List Cut} {a : Agent} {n pc : Nat}
    (h : stg xs a n = some (.ready pc)) : n % 2 = 0 ∧ pc = n / 2 := by
  unfold stg at h
  split at h
  · cases h; exact ⟨by assumption, rfl⟩
  · cases e : xs[n / 2]? >>= Cut.issue <;> simp [e] at h

private theorem stg_waiting {xs : List Cut} {a : Agent} {n : Nat} {h : Emission} {t k}
    (e : stg xs a n = some (.waiting h t k)) : n % 2 = 1 ∧ ∃ ev, xs[n / 2]? >>= Cut.issue = some ev ∧
      h = ⟨a, ev.1, ev.2⟩ ∧ t = [] ∧ k = fun _ => n / 2 + 1 := by
  unfold stg at e
  split at e
  · cases e
  · cases i : xs[n / 2]? >>= Cut.issue with
    | none => simp [i] at e
    | some ev =>
      simp only [i, Option.map_some, Option.some.injEq, Cursor.waiting.injEq] at e
      obtain ⟨rfl, rfl, rfl⟩ := e
      exact ⟨by omega, ev, rfl, rfl, rfl, rfl⟩

private theorem stg_none {xs : List Cut} {a : Agent} {n : Nat} (e : stg xs a n = none) :
    n % 2 = 1 ∧ xs[n / 2]? >>= Cut.issue = none := by
  unfold stg at e
  split at e
  · cases e
  · cases i : xs[n / 2]? >>= Cut.issue with
    | none => exact ⟨by omega, rfl⟩
    | some ev => simp [i] at e


/-! ### Occurrences of the chunked launch -/

private def storeOcc (a : Agent) (pv : Addr × MemCell) : Occurrence :=
  .issued a ⟨a, .access .store pv.1 .plain, .store pv.2⟩

private def bumpOcc (a : Agent) (f : Addr) : Occurrence :=
  .issued a ⟨a, .bump ⟨.word f, .set, 1, .atomic .sys .release⟩, .noValue⟩

private def waitOcc (a : Agent) (f : Addr) : Occurrence :=
  .issued a ⟨a, .wait (.word f) .eq 1 (.atomic .sys .acquire), .noValue⟩

private def itemEm (a : Agent) : Item → Emission
  | (p, v, Bool.false) => ⟨a, .access .store p .plain, .store v⟩
  | (p, _, Bool.true) => ⟨a, .bump ⟨.word p, .set, 1, .atomic .sys .release⟩, .noValue⟩

private theorem itemCut_issue (a : Agent) (x : Item) :
    (itemCut x).issue = some ((itemEm a x).event, (itemEm a x).data) := by
  obtain ⟨p, v, b⟩ := x; cases b <;> rfl

private def segOcc (a : Agent) (b : Cut) : Occurrence :=
  .segment a {p | ∃ c ∈ b.compute, p ∈ c.payload.map Prod.fst ++ c.inputs ++ c.outputs}
    {p | ∃ c ∈ b.compute, p ∈ c.outputs}

private theorem publish_compute {cs : List Chunk} {b : Cut} (h : b ∈ publish cs) : b.compute = [] := by
  rw [publish_eq] at h
  obtain ⟨x, -, rfl⟩ := List.mem_map.mp h
  obtain ⟨p, v, bb⟩ := x; cases bb <;> rfl

private def sStar (cs : List Chunk) (s : DistState) : DistState :=
  putAll ((allItems cs).map fun x => (x.1, x.2.1)) s

private def rcvMem (cs : List Chunk) (C : List Cut) (s : DistState) (m : Nat) : DistState :=
  applyAll ((C.take m).flatMap Cut.compute) (sStar cs s)

/-- The publisher's occurrences, then the receiver's. -/
private def Cls (q : Layout) (C : List Cut) (o : Occurrence) : Prop :=
  ((∃ R W, o = .segment (.cta q.publisher) R W ∧ ∀ p, p ∉ R ∧ p ∉ W) ∨
    (∃ c ∈ q.chunks, ∃ pv ∈ c.payload, o = storeOcc (.cta q.publisher) pv) ∨
    (∃ c ∈ q.chunks, o = bumpOcc (.cta q.publisher) c.flag)) ∨
  ((∃ b ∈ C, o = segOcc (.cta q.receiver) b) ∨
    (∃ c ∈ q.chunks, o = waitOcc (.cta q.receiver) c.flag))

/-- The invariant of every reachable configuration: `np` and `nr` count the steps the
publisher and the receiver have taken. -/
private structure Inv (q : Layout) (C : List Cut) (s : DistState) (t : Dist.Config Nat)
    (np nr : Nat) : Prop where
  pcP : t.pc (.cta q.publisher) = stg (publish q.chunks) (.cta q.publisher) np
  pcR : t.pc (.cta q.receiver) = stg C (.cta q.receiver) nr
  pcO : ∀ a, a ≠ .cta q.publisher → a ≠ .cta q.receiver → t.pc a = none
  bP : np ≤ 2 * (allItems q.chunks).length + 1
  bR : nr ≤ 2 * q.chunks.length + 1
  pend : t.pending = []
  cls : ∀ o ∈ t.history, Cls q C o
  firedP : ∀ i (hi : i < (allItems q.chunks).length), i < np / 2 →
    .issued (.cta q.publisher) (itemEm (.cta q.publisher) (allItems q.chunks)[i]) ∈ t.history
  onlyP : ∀ x, .issued (.cta q.publisher) x ∈ t.history → ∃ i, ∃ hi : i < (allItems q.chunks).length,
    i < np / 2 ∧ x = itemEm (.cta q.publisher) (allItems q.chunks)[i]
  firedR : ∀ r c, r < nr / 2 → q.chunks[r]? = some c → waitOcc (.cta q.receiver) c.flag ∈ t.history
  segWait : ∀ (y : Nat) R W, t.history[y]? = some (Occurrence.segment (.cta q.receiver) R W) → ∀ c ∈ q.chunks,
    ∀ p ∈ c.payload.map Prod.fst, p ∈ R →
      ∃ j < y, t.history[j]? = some (waitOcc (.cta q.receiver) c.flag)
  waitBump : ∀ (j : Nat) f, t.history[j]? = some (waitOcc (.cta q.receiver) f) →
    ∃ i < j, t.history[i]? = some (bumpOcc (.cta q.publisher) f)
  storeFirst : ∀ (x i : Nat) c pv, c ∈ q.chunks → pv ∈ c.payload →
    t.history[x]? = some (storeOcc (.cta q.publisher) pv) →
    t.history[i]? = some (bumpOcc (.cta q.publisher) c.flag) → x < i
  bumpOnce : ∀ (i i' : Nat) f, t.history[i]? = some (bumpOcc (.cta q.publisher) f) →
    t.history[i']? = some (bumpOcc (.cta q.publisher) f) → i = i'
  memFlag : ∀ c ∈ q.chunks, (bumpOcc (.cta q.publisher) c.flag ∈ t.history → t.mem.cell c.flag = .of .nat 1) ∧
    (bumpOcc (.cta q.publisher) c.flag ∉ t.history → t.mem.cell c.flag = s.cell c.flag)
  memPay : ∀ c ∈ q.chunks, ∀ pv ∈ c.payload, (storeOcc (.cta q.publisher) pv ∈ t.history → t.mem.cell pv.1 = pv.2) ∧
    (storeOcc (.cta q.publisher) pv ∉ t.history → t.mem.cell pv.1 = s.cell pv.1)
  memRest : ∀ p, ¬ Pub q.chunks p → t.mem.cell p = (rcvMem q.chunks C s ((nr + 1) / 2)).cell p

private theorem sStar_frame {cs : List Chunk} {p : Addr} (h : ¬ Pub cs p) (s : DistState) :
    (sStar cs s).cell p = s.cell p := by
  apply putAll_frame
  simp only [List.map_map, Function.comp_def]
  intro mem
  obtain ⟨x, hx, e⟩ := List.mem_map.mp mem
  exact h (e ▸ item_pub hx)

private theorem sStar_item {cs : List Chunk} (fresh : (cs.flatMap words).Nodup) {x : Item}
    (hx : x ∈ allItems cs) (s : DistState) : (sStar cs s).cell x.1 = x.2.1 := by
  have := putAll_mem (ws := (allItems cs).map fun x => (x.1, x.2.1)) (pv := (x.1, x.2.1))
    (by simpa [List.map_map, Function.comp_def] using allItems_nodup fresh)
    (List.mem_map_of_mem hx) s
  exact this

private theorem initial_inv {P : Type} (q : Layout) (env : Launch P) (C : List Cut) (s : DistState)
    (ne : q.publisher ≠ q.receiver) :
    Inv q C s ((q.launch env C).initial s) 0 0 := by
  have hne : (Agent.cta q.publisher) ≠ .cta q.receiver := fun e => ne (Agent.cta.inj e)
  refine ⟨?_, ?_, ?_, by omega, by omega, rfl, by simp [Launch.initial], fun _ _ h => by omega,
    fun _ h => by simp [Launch.initial] at h, fun _ _ h => by omega,
    fun _ _ _ h => by simp [Launch.initial] at h, fun _ _ h => by simp [Launch.initial] at h,
    fun _ _ _ _ _ _ h => by simp [Launch.initial] at h, fun _ _ _ h => by simp [Launch.initial] at h,
    fun _ _ => ⟨fun h => by simp [Launch.initial] at h, fun _ => rfl⟩,
    fun _ _ _ _ => ⟨fun h => by simp [Launch.initial] at h, fun _ => rfl⟩, fun p hp => ?_⟩
  · simp [Launch.initial, Layout.launch, stg]
  · simp [Launch.initial, Layout.launch, stg]
  · intro a h1 h2; simp [Launch.initial, Layout.launch, h1, h2]
  · simp only [rcvMem, Nat.zero_add, Nat.reduceDiv, List.take_zero, List.flatMap_nil]
    exact (sStar_frame hp s).symm


/-! ### History extension -/

private theorem get_snoc {h : List Occurrence} {o o' : Occurrence} {y : Nat}
    (e : (h ++ [o])[y]? = some o') : (y < h.length ∧ h[y]? = some o') ∨ (y = h.length ∧ o' = o) := by
  rw [List.getElem?_append] at e
  split at e
  · exact .inl ⟨by assumption, e⟩
  · rename_i ge
    rw [List.getElem?_singleton] at e
    split at e
    · cases e; exact .inr ⟨by omega, rfl⟩
    · cases e

private theorem lt_of_get {h : List Occurrence} {o : Occurrence} {y : Nat} (e : h[y]? = some o) :
    y < h.length := (List.getElem?_eq_some_iff.mp e).1

private theorem get_old {h : List Occurrence} {o o' : Occurrence} {y : Nat} (e : h[y]? = some o') :
    (h ++ [o])[y]? = some o' := by
  rw [List.getElem?_append_left (lt_of_get e)]; exact e

private theorem get_new (h : List Occurrence) (o : Occurrence) : (h ++ [o])[h.length]? = some o := by
  simp

private theorem exists_get {h : List Occurrence} {o : Occurrence} (m : o ∈ h) : ∃ i : Nat, h[i]? = some o := by
  obtain ⟨i, hi, e⟩ := List.mem_iff_getElem.mp m
  exact ⟨i, by simp [hi, e]⟩

/-- Facts preserved when a segment occurrence is appended. -/
private theorem seg_issued {h : List Occurrence} {a b : Agent} {R W : Set Addr} {x : Emission} :
    Occurrence.issued a x ∈ h ++ [.segment b R W] ↔ Occurrence.issued a x ∈ h := by
  simp

private theorem seg_waitBump {q : Layout} {h : List Occurrence} {a : Agent} {R W : Set Addr}
    (old : ∀ (j : Nat) f, h[j]? = some (waitOcc (.cta q.receiver) f) →
      ∃ i < j, h[i]? = some (bumpOcc (.cta q.publisher) f)) :
    ∀ (j : Nat) f, (h ++ [.segment a R W])[j]? = some (waitOcc (.cta q.receiver) f) →
      ∃ i < j, (h ++ [.segment a R W])[i]? = some (bumpOcc (.cta q.publisher) f) := by
  intro j f e
  rcases get_snoc e with ⟨_, e⟩ | ⟨_, e⟩
  · obtain ⟨i, lt, e'⟩ := old j f e; exact ⟨i, lt, get_old e'⟩
  · cases e

private theorem seg_storeFirst {q : Layout} {h : List Occurrence} {a : Agent} {R W : Set Addr}
    (old : ∀ (x i : Nat) c pv, c ∈ q.chunks → pv ∈ c.payload →
      h[x]? = some (storeOcc (.cta q.publisher) pv) → h[i]? = some (bumpOcc (.cta q.publisher) c.flag) → x < i) :
    ∀ (x i : Nat) c pv, c ∈ q.chunks → pv ∈ c.payload →
      (h ++ [.segment a R W])[x]? = some (storeOcc (.cta q.publisher) pv) →
      (h ++ [.segment a R W])[i]? = some (bumpOcc (.cta q.publisher) c.flag) → x < i := by
  intro x i c pv hc hpv ex ei
  rcases get_snoc ex with ⟨_, ex⟩ | ⟨_, ex⟩
  · rcases get_snoc ei with ⟨_, ei⟩ | ⟨_, ei⟩
    · exact old x i c pv hc hpv ex ei
    · cases ei
  · cases ex

private theorem seg_bumpOnce {q : Layout} {h : List Occurrence} {a : Agent} {R W : Set Addr}
    (old : ∀ (i i' : Nat) f, h[i]? = some (bumpOcc (.cta q.publisher) f) →
      h[i']? = some (bumpOcc (.cta q.publisher) f) → i = i') :
    ∀ (i i' : Nat) f, (h ++ [.segment a R W])[i]? = some (bumpOcc (.cta q.publisher) f) →
      (h ++ [.segment a R W])[i']? = some (bumpOcc (.cta q.publisher) f) → i = i' := by
  intro i i' f e e'
  rcases get_snoc e with ⟨_, e⟩ | ⟨_, e⟩
  · rcases get_snoc e' with ⟨_, e'⟩ | ⟨_, e'⟩
    · exact old i i' f e e'
    · cases e'
  · cases e

/-- The configuration after one step of agent `a`. -/
private def extend (t : Dist.Config Nat) (m : DistState) (o : Occurrence) (a : Agent)
    (c : Option (Cursor Nat)) : Dist.Config Nat :=
  { t with mem := m, history := t.history ++ [o], pc := Function.update t.pc a c }

@[simp] private theorem extend_mem (t : Dist.Config Nat) m o a c : (extend t m o a c).mem = m := rfl
@[simp] private theorem extend_history (t : Dist.Config Nat) m o a c :
    (extend t m o a c).history = t.history ++ [o] := rfl
@[simp] private theorem extend_pc (t : Dist.Config Nat) m o a c :
    (extend t m o a c).pc = Function.update t.pc a c := rfl
@[simp] private theorem extend_pending (t : Dist.Config Nat) m o a c :
    (extend t m o a c).pending = t.pending := rfl

/-! ### The launch's programs -/

section Launch
variable {P : Type} {q : Layout} {env : Launch P} {C : List Cut} {s : DistState}

private theorem prog_pub : (q.launch env C).program (.cta q.publisher) =
    program (publish q.chunks) env.cells (.cta q.publisher) := by
  simp [Layout.launch]

private theorem prog_rcv (ne : q.publisher ≠ q.receiver) : (q.launch env C).program (.cta q.receiver) =
    program C env.cells (.cta q.receiver) := by
  simp [Layout.launch, Ne.symm ne]

private theorem prog_other {a : Agent} (h1 : a ≠ .cta q.publisher) (h2 : a ≠ .cta q.receiver) :
    (q.launch env C).program a = program [] env.cells a := by
  simp [Layout.launch, h1, h2]

private theorem pub_segment (pc : Nat) (σ : DistState) :
    ((program (publish q.chunks) env.cells (.cta q.publisher)).segment pc).run σ = some σ ∧
    (∀ p, p ∉ ((program (publish q.chunks) env.cells (.cta q.publisher)).segment pc).reads σ ∧
      p ∉ ((program (publish q.chunks) env.cells (.cta q.publisher)).segment pc).writes σ) ∧
    ((program (publish q.chunks) env.cells (.cta q.publisher)).segment pc).agent = .cta q.publisher := by
  simp only [program]
  cases e : (publish q.chunks)[pc]? with
  | none => exact ⟨rfl, fun p => ⟨id, id⟩, rfl⟩
  | some b =>
    have comp := publish_compute (List.mem_of_getElem? e)
    refine ⟨?_, fun p => ⟨?_, ?_⟩, rfl⟩ <;> simp [Cut.segment, comp]

private theorem rcv_segment (hw : env.cells.put = DistState.putCell) {pc : Nat} (lt : pc < C.length)
    (σ : DistState) :
    (program C env.cells (.cta q.receiver)).segment pc = C[pc].segment env.cells (.cta q.receiver) ∧
    (C[pc].segment env.cells (.cta q.receiver)).run σ = some (applyAll C[pc].compute σ) := by
  refine ⟨by simp [program, List.getElem?_eq_getElem lt], ?_⟩
  simp only [Cut.segment, applyAll, apply_canon hw]


private theorem notPub_of_local (hv : q.Valid env s) {c : Chunk} (hc : c ∈ q.chunks) {p : Addr}
    (hp : p ∈ c.outputs ∨ p ∈ c.inputs) : ¬ Pub q.chunks p := by
  rintro ⟨d, hd, hw⟩
  exact hv.separate c hc p (by simp only [List.mem_append]; exact hp) (List.mem_flatMap.mpr ⟨d, hd, hw⟩)

private theorem compute_mem (hc : Consumer q.chunks C) {r : Nat} (hr : r < C.length) {c : Chunk}
    (h : c ∈ C[r].compute) : c ∈ q.chunks := by
  rw [← hc.flat]; exact List.mem_flatMap.mpr ⟨_, List.getElem_mem hr, h⟩

private theorem taken_mem (hc : Consumer q.chunks C) (m : Nat) {c : Chunk}
    (h : c ∈ (C.take m).flatMap Cut.compute) : c ∈ q.chunks := by
  rw [← hc.flat]
  obtain ⟨b, hb, h⟩ := List.mem_flatMap.mp h
  exact List.mem_flatMap.mpr ⟨b, List.mem_of_mem_take hb, h⟩

private theorem pub_not_output (hv : q.Valid env s) {L : List Chunk} (sub : ∀ c ∈ L, c ∈ q.chunks)
    {p : Addr} (hp : Pub q.chunks p) : p ∉ L.flatMap Chunk.outputs := by
  intro m
  obtain ⟨c, hc, ho⟩ := List.mem_flatMap.mp m
  exact notPub_of_local hv (sub c hc) (.inl ho) hp

private theorem rcvMem_pub (hv : q.Valid env s) (hc : Consumer q.chunks C) (m : Nat) {p : Addr}
    (hp : Pub q.chunks p) : (rcvMem q.chunks C s m).cell p = (sStar q.chunks s).cell p :=
  applyAll_frame _ (pub_not_output hv (fun _ h => taken_mem hc m h) hp) _

private theorem rcvMem_succ {m : Nat} (lt : m < C.length) :
    rcvMem q.chunks C s (m + 1) = applyAll C[m].compute (rcvMem q.chunks C s m) := by
  unfold rcvMem applyAll
  rw [List.take_add_one, List.getElem?_eq_getElem lt]
  simp only [Option.toList_some, List.flatMap_append, List.flatMap_cons, List.flatMap_nil,
    List.append_nil, List.foldl_append]

private theorem fresh_of (hv : q.Valid env s) : (q.chunks.flatMap words).Nodup := hv.fresh

private theorem payload_item {c : Chunk} (hc : c ∈ q.chunks) {pv : Addr × MemCell} (h : pv ∈ c.payload) :
    (pv.1, pv.2, Bool.false) ∈ allItems q.chunks :=
  List.mem_flatMap.mpr ⟨c, hc, List.mem_append_left _
    (List.mem_map_of_mem (f := fun pv : Addr × MemCell => (pv.1, pv.2, Bool.false)) h)⟩

private theorem flag_item {c : Chunk} (hc : c ∈ q.chunks) :
    (c.flag, MemCell.of .nat 1, Bool.true) ∈ allItems q.chunks :=
  List.mem_flatMap.mpr ⟨c, hc, List.mem_append_right _ (List.mem_singleton_self _)⟩

/-- An issued bump of the publisher is the flag item with that address. -/
private theorem bump_item {x : Item} (hx : x ∈ allItems q.chunks) {f : Addr}
    (e : itemEm (.cta q.publisher) x = ⟨.cta q.publisher,
      .bump ⟨.word f, .set, 1, .atomic .sys .release⟩, .noValue⟩) :
    x = (f, .of .nat 1, Bool.true) := by
  rcases item_cases hx with ⟨d, hd, pv, hpv, rfl⟩ | ⟨d, hd, rfl⟩
  · simp [itemEm] at e
  · simp [itemEm] at e; rw [e]

private theorem store_item {x : Item} {pv : Addr × MemCell}
    (e : itemEm (.cta q.publisher) x = ⟨.cta q.publisher, .access .store pv.1 .plain, .store pv.2⟩) :
    x = (pv.1, pv.2, Bool.false) := by
  obtain ⟨p, v, b⟩ := x
  cases b <;> simp [itemEm] at e
  obtain ⟨rfl, rfl⟩ := e; rfl

private theorem stores_of_bump (hv : q.Valid env s) {t : Dist.Config Nat} {np nr : Nat}
    (I : Inv q C s t np nr) {c : Chunk} (hc : c ∈ q.chunks)
    (hb : bumpOcc (.cta q.publisher) c.flag ∈ t.history) :
    ∀ pv ∈ c.payload, storeOcc (.cta q.publisher) pv ∈ t.history := by
  intro pv hpv
  obtain ⟨i, hi, lt, e⟩ := I.onlyP _ hb
  have ei := bump_item (List.getElem_mem hi) e.symm
  obtain ⟨k, hk, ek⟩ := List.mem_iff_getElem.mp (payload_item hc hpv)
  have := item_order (fresh_of hv) hc hpv ek ei
  have m := I.firedP k hk (by omega)
  rw [ek] at m
  exact m

private theorem inv_pubSeg {t : Dist.Config Nat} {np nr : Nat} (I : Inv q C s t np nr)
    (ne : q.publisher ≠ q.receiver) (even : np % 2 = 0) {R W : Set Addr} (empty : ∀ p, p ∉ R ∧ p ∉ W) :
    Inv q C s (extend t t.mem (.segment (.cta q.publisher) R W) (.cta q.publisher)
      (stg (publish q.chunks) (.cta q.publisher) (np + 1))) (np + 1) nr := by
  have hne : (Agent.cta q.receiver) ≠ .cta q.publisher := fun e => ne (Agent.cta.inj e).symm
  have half : (np + 1) / 2 = np / 2 := by omega
  refine ⟨by simp, by simp [Function.update_of_ne hne, I.pcR], fun a h1 h2 => by
      simp [Function.update_of_ne h1, I.pcO a h1 h2], by have := I.bP; omega, I.bR, I.pend,
    fun o ho => ?_, fun i hi lt => ?_, fun x hx => ?_, fun r c lt e => ?_, fun y R' W' e => ?_,
    seg_waitBump I.waitBump, seg_storeFirst I.storeFirst, seg_bumpOnce I.bumpOnce,
    fun c hc => ?_, fun c hc pv hpv => ?_, fun p hp => I.memRest p hp⟩
  · rcases List.mem_append.mp ho with ho | ho
    · exact I.cls o ho
    · rw [List.mem_singleton.mp ho]; exact .inl (.inl ⟨R, W, rfl, empty⟩)
  · exact List.mem_append_left _ (I.firedP i hi (half ▸ lt))
  · obtain ⟨i, hi, lt, e⟩ := I.onlyP x (seg_issued.mp hx); exact ⟨i, hi, half ▸ lt, e⟩
  · exact List.mem_append_left _ (I.firedR r c lt e)
  · rcases get_snoc e with ⟨_, e⟩ | ⟨_, e⟩
    · intro c hc p hp hR
      obtain ⟨j, lt, ej⟩ := I.segWait y R' W' e c hc p hp hR
      exact ⟨j, lt, get_old ej⟩
    · simp only [Occurrence.segment.injEq] at e; exact absurd e.1 hne
  · simpa only [bumpOcc, extend_history, extend_mem, seg_issued] using I.memFlag c hc
  · simpa only [storeOcc, extend_history, extend_mem, seg_issued] using I.memPay c hc pv hpv

private theorem inv_rcvSeg (hv : q.Valid env s) (hc : Consumer q.chunks C) {t : Dist.Config Nat}
    {np nr : Nat} (I : Inv q C s t np nr) (even : nr % 2 = 0) (lt : nr / 2 < C.length) :
    Inv q C s (extend t (applyAll C[nr / 2].compute t.mem) (segOcc (.cta q.receiver) C[nr / 2])
      (.cta q.receiver) (stg C (.cta q.receiver) (nr + 1))) np (nr + 1) := by
  have ne : q.publisher ≠ q.receiver := fun e => hv.different (congrArg Cta.rank e)
  have hne : (Agent.cta q.publisher) ≠ .cta q.receiver := fun e => ne (Agent.cta.inj e)
  have half : (nr + 1) / 2 = nr / 2 := by omega
  have half2 : (nr + 1 + 1) / 2 = nr / 2 + 1 := by omega
  have sub : ∀ c ∈ C[nr / 2].compute, c ∈ q.chunks := fun c h => compute_mem hc lt h
  have pubFrame : ∀ p, Pub q.chunks p → (applyAll C[nr / 2].compute t.mem).cell p = t.mem.cell p :=
    fun p hp => applyAll_frame _ (pub_not_output hv sub hp) _
  -- every computed chunk has been awaited, hence published
  have awaited : ∀ c ∈ C[nr / 2].compute, ∃ j < t.history.length,
      t.history[j]? = some (waitOcc (.cta q.receiver) c.flag) := by
    intro c h
    obtain ⟨r', lt', e⟩ := hc.before _ lt c h
    obtain ⟨j, ej⟩ := exists_get (I.firedR r' c lt' e)
    exact ⟨j, lt_of_get ej, ej⟩
  have published : ∀ c ∈ C[nr / 2].compute, ∀ pv ∈ c.payload, t.mem.cell pv.1 = pv.2 := by
    intro c h pv hpv
    obtain ⟨j, -, ej⟩ := awaited c h
    obtain ⟨i, -, ei⟩ := I.waitBump j _ ej
    exact (I.memPay c (sub c h) pv hpv).1
      (stores_of_bump hv I (sub c h) (List.mem_of_getElem? ei) pv hpv)
  refine ⟨by simp [Function.update_of_ne hne, I.pcP], by simp, fun a h1 h2 => by
      simp [Function.update_of_ne h2, I.pcO a h1 h2], I.bP, by have := I.bR; omega, I.pend,
    fun o ho => ?_, fun i hi lt => List.mem_append_left _ (I.firedP i hi lt),
    fun x hx => I.onlyP x (seg_issued.mp hx), fun r c lt e => ?_, fun y R' W' e => ?_,
    seg_waitBump I.waitBump, seg_storeFirst I.storeFirst, seg_bumpOnce I.bumpOnce,
    fun c hc' => ?_, fun c hc' pv hpv => ?_, fun p hp => ?_⟩
  · rcases List.mem_append.mp ho with ho | ho
    · exact I.cls o ho
    · rw [List.mem_singleton.mp ho]; exact .inr (.inl ⟨_, List.getElem_mem lt, rfl⟩)
  · exact List.mem_append_left _ (I.firedR r c (half ▸ lt) e)
  · rcases get_snoc e with ⟨_, e⟩ | ⟨ey, e⟩
    · intro c hc' p hp hR
      obtain ⟨j, lt, ej⟩ := I.segWait y R' W' e c hc' p hp hR
      exact ⟨j, lt, get_old ej⟩
    · intro c hc' p hp hR
      simp only [segOcc, Occurrence.segment.injEq] at e
      obtain ⟨-, rfl, -⟩ := e
      obtain ⟨d, hd, hpd⟩ := hR
      have dpay : p ∈ d.payload.map Prod.fst := by
        simp only [List.mem_append] at hpd
        rcases hpd with (h | h) | h
        · exact h
        · exact absurd ⟨c, hc', List.mem_cons_of_mem _ hp⟩ (notPub_of_local hv (sub d hd) (.inr h))
        · exact absurd ⟨c, hc', List.mem_cons_of_mem _ hp⟩ (notPub_of_local hv (sub d hd) (.inl h))
      have := sameChunk (fresh_of hv) (sub d hd) hc' (List.mem_cons_of_mem _ dpay)
        (List.mem_cons_of_mem _ hp)
      subst this
      obtain ⟨j, lt, ej⟩ := awaited d hd
      exact ⟨j, ey ▸ lt, get_old ej⟩
  · have := I.memFlag c hc'
    simp only [bumpOcc, segOcc, extend_history, extend_mem, seg_issued] at this ⊢
    rw [pubFrame _ ⟨c, hc', List.mem_cons_self ..⟩]
    exact this
  · have := I.memPay c hc' pv hpv
    simp only [storeOcc, segOcc, extend_history, extend_mem, seg_issued] at this ⊢
    rw [pubFrame _ ⟨c, hc', List.mem_cons_of_mem _ (List.mem_map_of_mem hpv)⟩]
    exact this
  · simp only [half2, extend_mem]
    rw [rcvMem_succ lt]
    rw [applyAll_agree _ (A := t.mem) (B := rcvMem q.chunks C s (nr / 2)) ?_ p]
    · split
      · rfl
      · rename_i ho
        rw [applyAll_frame _ ho, ← half]; exact I.memRest p hp
    · intro x hx
      obtain ⟨c, hcc, hx⟩ := List.mem_flatMap.mp hx
      simp only [foot, List.mem_append] at hx
      rcases hx with (hx | hx) | hx
      · obtain ⟨pv, hpv, rfl⟩ := List.mem_map.mp hx
        rw [published c hcc pv hpv, rcvMem_pub hv hc _ ⟨c, sub c hcc,
          List.mem_cons_of_mem _ (List.mem_map_of_mem hpv)⟩]
        exact (sStar_item (fresh_of hv) (payload_item (sub c hcc) hpv) s).symm
      · rw [← half]; exact I.memRest x (notPub_of_local hv (sub c hcc) (.inr hx))
      · rw [← half]; exact I.memRest x (notPub_of_local hv (sub c hcc) (.inl hx))


private theorem issued_other {h : List Occurrence} {a b : Agent} {x y : Emission} (ne : a ≠ b) :
    Occurrence.issued a x ∈ h ++ [.issued b y] ↔ Occurrence.issued a x ∈ h := by
  simp [ne]

private theorem fire_one {l : Launch Nat} {a : Agent} {m : Machine} {x : Emission} {final : Machine}
    {vals : List (Option MemCell)} (g : FireGroup l a m [x] final vals) :
    ∃ mem pend v, Fire l m x mem pend v ∧ final = ⟨mem, m.history ++ [.issued a x], pend⟩ := by
  cases g with
  | cons _ _ _ fire rest => cases rest; exact ⟨_, _, _, fire, rfl⟩

private theorem fire_item (hw : env.cells.put = DistState.putCell) {x : Item}
    (hx : x ∈ allItems q.chunks) {m : Machine} {mem : DistState} {pend : List Outstanding}
    {v : Option MemCell} (f : Fire (q.launch env C) m (itemEm (.cta q.publisher) x) mem pend v) :
    mem = m.mem.putCell x.1 x.2.1 ∧ pend = m.pending := by
  rcases item_cases hx with ⟨c, hc, pv, hpv, rfl⟩ | ⟨c, hc, rfl⟩
  · cases f; exact ⟨by rw [← hw]; rfl, rfl⟩
  · cases f; exact ⟨by rw [← hw]; rfl, rfl⟩

private theorem pub_waiting {t : Dist.Config Nat} {np nr : Nat} (I : Inv q C s t np nr)
    {h : Emission} {tl : List Emission} {k : List (Option MemCell) → Nat}
    (atPC : t.pc (.cta q.publisher) = some (.waiting h tl k)) :
    np % 2 = 1 ∧ ∃ hi : np / 2 < (allItems q.chunks).length,
      h = itemEm (.cta q.publisher) (allItems q.chunks)[np / 2] ∧ tl = [] ∧ k = fun _ => np / 2 + 1 := by
  rw [I.pcP] at atPC
  obtain ⟨odd, ev, e, rfl, rfl, rfl⟩ := stg_waiting atPC
  refine ⟨odd, ?_⟩
  rw [publish_eq, List.getElem?_map] at e
  cases ex : (allItems q.chunks)[np / 2]? with
  | none => simp [ex] at e
  | some x =>
    obtain ⟨hi, rfl⟩ := List.getElem?_eq_some_iff.mp ex
    have e2 : (itemCut (allItems q.chunks)[np / 2]).issue = some ev := by simpa [ex] using e
    rw [itemCut_issue (.cta q.publisher)] at e2
    cases e2
    refine ⟨hi, ?_, rfl, rfl⟩
    obtain ⟨p, v, b⟩ := (allItems q.chunks)[np / 2]
    cases b <;> rfl

private theorem rcv_waiting (hc : Consumer q.chunks C) {t : Dist.Config Nat} {np nr : Nat}
    (I : Inv q C s t np nr) {h : Emission} {tl : List Emission} {k : List (Option MemCell) → Nat}
    (atPC : t.pc (.cta q.receiver) = some (.waiting h tl k)) :
    nr % 2 = 1 ∧ ∃ c, q.chunks[nr / 2]? = some c ∧
      h = ⟨.cta q.receiver, .wait (.word c.flag) .eq 1 (.atomic .sys .acquire), .noValue⟩ ∧ tl = [] ∧
      k = fun _ => nr / 2 + 1 := by
  rw [I.pcR] at atPC
  obtain ⟨odd, ev, e, rfl, rfl, rfl⟩ := stg_waiting atPC
  refine ⟨odd, ?_⟩
  cases ec : C[nr / 2]? with
  | none => simp [ec] at e
  | some b =>
    obtain ⟨hb, rfl⟩ := List.getElem?_eq_some_iff.mp ec
    have e2 : C[nr / 2].issue = some ev := by simpa [ec] using e
    rw [hc.issue _ hb] at e2
    cases e' : q.chunks[nr / 2]? with
    | none => simp [e'] at e2
    | some c =>
      simp only [e', Option.map_some, Option.some.injEq] at e2
      subst e2
      exact ⟨c, rfl, rfl, rfl, rfl⟩

private theorem inv_pubFire (hv : q.Valid env s) {t : Dist.Config Nat} {np nr : Nat}
    (I : Inv q C s t np nr) (odd : np % 2 = 1) (hi : np / 2 < (allItems q.chunks).length) :
    Inv q C s (extend t (t.mem.putCell (allItems q.chunks)[np / 2].1 (allItems q.chunks)[np / 2].2.1)
      (.issued (.cta q.publisher) (itemEm (.cta q.publisher) (allItems q.chunks)[np / 2]))
      (.cta q.publisher) (some (.ready (np / 2 + 1)))) (np + 1) nr := by
  have ne : q.publisher ≠ q.receiver := fun e => hv.different (congrArg Cta.rank e)
  have hne : (Agent.cta q.receiver) ≠ .cta q.publisher := fun e => ne (Agent.cta.inj e).symm
  have fresh := fresh_of hv
  have half : (np + 1) / 2 = np / 2 + 1 := by omega
  set W := allItems q.chunks with hW
  set x := W[np / 2] with hx
  have xmem : x ∈ W := List.getElem_mem hi
  set o : Occurrence := .issued (.cta q.publisher) (itemEm (.cta q.publisher) x) with ho
  have notWait : ∀ f, o ≠ waitOcc (.cta q.receiver) f := by
    intro f e; simp only [ho, waitOcc, Occurrence.issued.injEq] at e; exact hne e.1.symm
  -- the item fired now has not fired before
  have fresh_index : ∀ k (hk : k < W.length), k < np / 2 → W[k] ≠ x := by
    intro k hk lt e
    have := (List.Nodup.getElem_inj_iff (allItems_nodup' fresh)).mp (e.trans hx)
    omega
  have bumpNew : ∀ f, o = bumpOcc (.cta q.publisher) f → x = (f, .of .nat 1, Bool.true) := by
    intro f e; simp only [ho, bumpOcc, Occurrence.issued.injEq] at e; exact bump_item xmem e.2
  have storeNew : ∀ pv, o = storeOcc (.cta q.publisher) pv → x = (pv.1, pv.2, Bool.false) := by
    intro pv e; simp only [ho, storeOcc, Occurrence.issued.injEq] at e; exact store_item e.2
  have oldBump : ∀ f, bumpOcc (.cta q.publisher) f ∈ t.history →
      ∃ k, ∃ hk : k < W.length, k < np / 2 ∧ W[k] = (f, .of .nat 1, Bool.true) := by
    intro f m
    obtain ⟨k, hk, lt, e⟩ := I.onlyP _ m
    exact ⟨k, hk, lt, bump_item (List.getElem_mem hk) e.symm⟩
  refine ⟨by simp [stg, half, show (np + 1) % 2 = 0 by omega],
    by simp [Function.update_of_ne hne, I.pcR], fun a h1 h2 => by
      simp [Function.update_of_ne h1, I.pcO a h1 h2], by have := I.bP; omega, I.bR, I.pend,
    fun o' ho' => ?_, fun i hi' lt => ?_, fun x' hx' => ?_, fun r c lt e => ?_, fun y R W' e => ?_,
    fun j f e => ?_, fun xi i c pv hc hpv ex ei => ?_, fun i i' f e e' => ?_,
    fun c hc => ?_, fun c hc pv hpv => ?_, fun p hp => ?_⟩
  · rcases List.mem_append.mp ho' with ho' | ho'
    · exact I.cls o' ho'
    · rw [List.mem_singleton.mp ho']
      rcases item_cases xmem with ⟨c, hc, pv, hpv, e⟩ | ⟨c, hc, e⟩
      · exact .inl (.inr (.inl ⟨c, hc, pv, hpv, by rw [ho, e]; rfl⟩))
      · exact .inl (.inr (.inr ⟨c, hc, by rw [ho, e]; rfl⟩))
  · simp only [extend_history]
    rcases Nat.lt_or_ge i (np / 2) with lt' | ge
    · exact List.mem_append_left _ (I.firedP i hi' lt')
    · obtain rfl : i = np / 2 := by omega
      exact List.mem_append_right _ (List.mem_singleton_self _)
  · simp only [extend_history, List.mem_append, List.mem_singleton] at hx'
    rcases hx' with hx' | hx'
    · obtain ⟨i, hi', lt, e⟩ := I.onlyP x' hx'; exact ⟨i, hi', by omega, e⟩
    · simp only [ho, Occurrence.issued.injEq] at hx'
      exact ⟨np / 2, hi, by omega, hx'.2⟩
  · exact List.mem_append_left _ (I.firedR r c lt e)
  · rcases get_snoc e with ⟨_, e⟩ | ⟨_, e⟩
    · intro c hc p hp hR
      obtain ⟨j, lt, ej⟩ := I.segWait y R W' e c hc p hp hR
      exact ⟨j, lt, get_old ej⟩
    · simp [ho] at e
  · rcases get_snoc e with ⟨_, e⟩ | ⟨_, e⟩
    · obtain ⟨i, lt, ei⟩ := I.waitBump j f e; exact ⟨i, lt, get_old ei⟩
    · exact absurd e.symm (notWait f)
  · simp only [extend_history] at ex ei
    rcases get_snoc ex with ⟨xlt, ex1⟩ | ⟨xeq, ex1⟩
    · rcases get_snoc ei with ⟨_, ei1⟩ | ⟨ieq, _⟩
      · exact I.storeFirst xi i c pv hc hpv ex1 ei1
      · omega
    · have xe := storeNew pv ex1.symm
      rcases get_snoc ei with ⟨_, ei1⟩ | ⟨_, ei1⟩
      · obtain ⟨k, hk, lt, ek⟩ := oldBump c.flag (List.mem_of_getElem? ei1)
        have := item_order fresh hc hpv (hx.symm.trans xe) ek
        omega
      · rw [← ex1] at ei1; simp [storeOcc, bumpOcc] at ei1
  · simp only [extend_history] at e e'
    rcases get_snoc e with ⟨_, e1⟩ | ⟨ieq, e1⟩
    · rcases get_snoc e' with ⟨_, e2⟩ | ⟨_, e2⟩
      · exact I.bumpOnce i i' f e1 e2
      · obtain ⟨k, hk, lt, ek⟩ := oldBump f (List.mem_of_getElem? e1)
        exact absurd (ek.trans (bumpNew f e2.symm).symm) (fresh_index k hk lt)
    · rcases get_snoc e' with ⟨_, e2⟩ | ⟨ieq', _⟩
      · obtain ⟨k, hk, lt, ek⟩ := oldBump f (List.mem_of_getElem? e2)
        exact absurd (ek.trans (bumpNew f e1.symm).symm) (fresh_index k hk lt)
      · omega
  · simp only [extend_history, extend_mem]
    by_cases hf : x.1 = c.flag
    · have xe : x = (c.flag, .of .nat 1, Bool.true) := by
        rcases item_cases xmem with ⟨d, hd, pv, hpv, e⟩ | ⟨d, hd, e⟩
        · rw [e] at hf
          exact absurd (hf ▸ List.mem_map_of_mem hpv) (flag_not_payload fresh hc hd)
        · rw [e] at hf ⊢; simp only at hf; rw [hf]
      have oe : o = bumpOcc (.cta q.publisher) c.flag := by rw [ho, xe]; rfl
      rw [xe]
      exact ⟨fun _ => by simp, fun h => absurd (List.mem_append_right t.history (List.mem_singleton.mpr oe.symm)) h⟩
    · rw [DistState.cell_putCell_ne _ (Ne.symm hf)]
      have : bumpOcc (.cta q.publisher) c.flag ∈ t.history ++ [o] ↔
          bumpOcc (.cta q.publisher) c.flag ∈ t.history := by
        simp only [List.mem_append, List.mem_singleton, or_iff_left_iff_imp]
        intro e; exact absurd (by rw [bumpNew c.flag e.symm]) hf
      rw [this]; exact I.memFlag c hc
  · simp only [extend_history, extend_mem]
    by_cases hf : x.1 = pv.1
    · have xe : x = (pv.1, pv.2, Bool.false) := by
        rcases item_cases xmem with ⟨d, hd, pv', hpv', e⟩ | ⟨d, hd, e⟩
        · rw [e] at hf ⊢
          obtain ⟨-, rfl⟩ := payload_value fresh hd hc hpv' hpv hf
          rfl
        · rw [e] at hf
          have hf' : d.flag = pv.1 := hf
          exact absurd (by rw [hf']; exact List.mem_map_of_mem hpv) (flag_not_payload fresh hd hc)
      have oe : o = storeOcc (.cta q.publisher) pv := by rw [ho, xe]; rfl
      rw [xe]
      exact ⟨fun _ => by simp, fun h => absurd (List.mem_append_right t.history (List.mem_singleton.mpr oe.symm)) h⟩
    · rw [DistState.cell_putCell_ne _ (Ne.symm hf)]
      have : storeOcc (.cta q.publisher) pv ∈ t.history ++ [o] ↔
          storeOcc (.cta q.publisher) pv ∈ t.history := by
        simp only [List.mem_append, List.mem_singleton, or_iff_left_iff_imp]
        intro e; exact absurd (by rw [storeNew pv e.symm]) hf
      rw [this]; exact I.memPay c hc pv hpv
  · simp only [extend_mem]
    rw [DistState.cell_putCell_ne _ (fun e => hp (by rw [e]; exact item_pub xmem))]
    exact I.memRest p hp

private theorem inv_rcvFire (hv : q.Valid env s) {t : Dist.Config Nat} {np nr : Nat}
    (I : Inv q C s t np nr) (odd : nr % 2 = 1) {c : Chunk} (ec : q.chunks[nr / 2]? = some c)
    (bumped : bumpOcc (.cta q.publisher) c.flag ∈ t.history) :
    Inv q C s (extend t t.mem (waitOcc (.cta q.receiver) c.flag) (.cta q.receiver)
      (some (.ready (nr / 2 + 1)))) np (nr + 1) := by
  have ne : q.publisher ≠ q.receiver := fun e => hv.different (congrArg Cta.rank e)
  have hne : (Agent.cta q.publisher) ≠ .cta q.receiver := fun e => ne (Agent.cta.inj e)
  have half : (nr + 1) / 2 = nr / 2 + 1 := by omega
  have half2 : (nr + 1 + 1) / 2 = (nr + 1) / 2 := by omega
  have hc : c ∈ q.chunks := List.mem_of_getElem? ec
  have lt : nr / 2 < q.chunks.length := (List.getElem?_eq_some_iff.mp ec).1
  refine ⟨by simp [Function.update_of_ne hne, I.pcP], by simp [stg, half, show (nr + 1) % 2 = 0 by omega],
    fun a h1 h2 => by simp [Function.update_of_ne h2, I.pcO a h1 h2], I.bP, by omega, I.pend,
    fun o' ho' => ?_, fun i hi lt => List.mem_append_left _ (I.firedP i hi lt),
    fun x hx => I.onlyP x ((issued_other hne).mp hx), fun r c' lt e => ?_, fun y R W e => ?_,
    fun j f e => ?_, fun xi i c' pv hc' hpv ex ei => ?_, fun i i' f e e' => ?_,
    fun c' hc' => ?_, fun c' hc' pv hpv => ?_, fun p hp => ?_⟩
  · rcases List.mem_append.mp ho' with ho' | ho'
    · exact I.cls o' ho'
    · rw [List.mem_singleton.mp ho']; exact .inr (.inr ⟨c, hc, rfl⟩)
  · simp only [extend_history]
    rcases Nat.lt_or_ge r (nr / 2) with lt' | ge
    · exact List.mem_append_left _ (I.firedR r c' lt' e)
    · obtain rfl : r = nr / 2 := by omega
      rw [ec] at e; cases e
      exact List.mem_append_right _ (List.mem_singleton_self _)
  · rcases get_snoc e with ⟨_, e⟩ | ⟨_, e⟩
    · intro c hc p hp hR
      obtain ⟨j, lt, ej⟩ := I.segWait y R W e c hc p hp hR
      exact ⟨j, lt, get_old ej⟩
    · simp [waitOcc] at e
  · simp only [extend_history] at e
    rcases get_snoc e with ⟨_, e1⟩ | ⟨jeq, e1⟩
    · obtain ⟨i, lt, ei⟩ := I.waitBump j f e1; exact ⟨i, lt, get_old ei⟩
    · simp only [waitOcc, Occurrence.issued.injEq, Emission.mk.injEq, Event.wait.injEq,
        Counter.word.injEq] at e1
      obtain ⟨i, ei⟩ := exists_get bumped
      refine ⟨i, jeq ▸ lt_of_get ei, ?_⟩
      have : f = c.flag := by tauto
      rw [this]; exact get_old ei
  · rcases get_snoc ex with ⟨_, ex⟩ | ⟨_, ex⟩
    · rcases get_snoc ei with ⟨_, ei⟩ | ⟨_, ei⟩
      · exact I.storeFirst xi i c' pv hc' hpv ex ei
      · simp [waitOcc, bumpOcc] at ei
    · simp [waitOcc, storeOcc] at ex
  · rcases get_snoc e with ⟨_, e⟩ | ⟨_, e⟩
    · rcases get_snoc e' with ⟨_, e'⟩ | ⟨_, e'⟩
      · exact I.bumpOnce i i' f e e'
      · simp [waitOcc, bumpOcc] at e'
    · simp [waitOcc, bumpOcc] at e
  · simp only [extend_history, extend_mem, bumpOcc, waitOcc, issued_other hne]
    exact I.memFlag c' hc'
  · simp only [extend_history, extend_mem, storeOcc, waitOcc, issued_other hne]
    exact I.memPay c' hc' pv hpv
  · simp only [extend_mem, half2]; exact I.memRest p hp


private theorem inv_step (hv : q.Valid env s) (hc : Consumer q.chunks C) {t t' : Dist.Config Nat}
    {np nr : Nat} (I : Inv q C s t np nr) {ch : Choice} (st : step (q.launch env C) t ch t') :
    ∃ np' nr', Inv q C s t' np' nr' ∧ np' + nr' = np + nr + 1 := by
  have ne : q.publisher ≠ q.receiver := fun e => hv.different (congrArg Cta.rank e)
  have hw := hv.canonicalWrites
  cases st with
  | @segment a pc seg mem atPC code owner access success =>
    subst code
    by_cases ha : a = .cta q.publisher
    · subst ha
      rw [I.pcP] at atPC
      obtain ⟨even, rfl⟩ := stg_ready atPC
      rw [prog_pub] at success ⊢
      obtain ⟨run, empty, -⟩ := pub_segment (q := q) (env := env) (np / 2) t.mem
      rw [run] at success; cases success
      refine ⟨np + 1, nr, ?_, by omega⟩
      show Inv q C s (extend t t.mem _ _ _) _ _
      rw [next_cursor, show 2 * (np / 2) + 1 = np + 1 by omega]
      exact inv_pubSeg I ne even empty
    · by_cases hb : a = .cta q.receiver
      · subst hb
        rw [I.pcR] at atPC
        obtain ⟨even, rfl⟩ := stg_ready atPC
        have lt : nr / 2 < C.length := by have := I.bR; have := hc.length; omega
        rw [prog_rcv ne] at success ⊢
        obtain ⟨segEq, run⟩ := rcv_segment (q := q) hw lt t.mem
        rw [segEq, run] at success; cases success
        refine ⟨np, nr + 1, ?_, by omega⟩
        show Inv q C s (extend t _ _ _ _) _ _
        rw [next_cursor, show 2 * (nr / 2) + 1 = nr + 1 by omega, segEq]
        exact inv_rcvSeg hv hc I even lt
      · rw [I.pcO a ha hb] at atPC; cases atPC
  | @fire a hd tl k final values atPC owned events =>
    by_cases ha : a = .cta q.publisher
    · subst ha
      obtain ⟨odd, hi, rfl, rfl, rfl⟩ := pub_waiting I atPC
      obtain ⟨mem, pend, v, fire, rfl⟩ := fire_one events
      obtain ⟨rfl, rfl⟩ := fire_item hw (List.getElem_mem hi) fire
      exact ⟨np + 1, nr, inv_pubFire hv I odd hi, by omega⟩
    · by_cases hb : a = .cta q.receiver
      · subst hb
        obtain ⟨odd, c, ec, rfl, rfl, rfl⟩ := rcv_waiting hc I atPC
        obtain ⟨mem, pend, v, fire, rfl⟩ := fire_one events
        cases fire with
        | wait _ _ _ _ _ old read enabled =>
          have hcm : c ∈ q.chunks := List.mem_of_getElem? ec
          have bumped : bumpOcc (.cta q.publisher) c.flag ∈ t.history := by
            by_contra nb
            change (t.mem.cell c.flag).readAs .nat = some old at read
            rw [(I.memFlag c hcm).2 nb, hv.initial c hcm, MemCell.readAs_of_same] at read
            cases read
            exact absurd (show (0 : Nat) = 1 from enabled) (by decide)
          exact ⟨np, nr + 1, inv_rcvFire hv I odd ec bumped, by omega⟩
      · rw [I.pcO a ha hb] at atPC; cases atPC
  | deliver outstanding =>
    rw [I.pend] at outstanding
    simp at outstanding

private theorem run_inv (hv : q.Valid env s) (hc : Consumer q.chunks C) {t f : Dist.Config Nat}
    {sched : Schedule} (run : Run (q.launch env C) t sched f) {np nr : Nat} (I : Inv q C s t np nr) :
    ∃ np' nr', Inv q C s f np' nr' := by
  induction run generalizing np nr with
  | nil => exact ⟨np, nr, I⟩
  | cons st _ ih =>
    obtain ⟨np', nr', I', -⟩ := inv_step hv hc I st
    exact ih I'


/-! ### Race freedom -/

private theorem seg_access {a : Agent} {R W : Set Addr} {p : Addr} {k : AccessKind} {m : Mode}
    (h : (Occurrence.segment a R W).access p k m) :
    (k = .load ∧ m = .plain ∧ p ∈ R) ∨ (k = .store ∧ m = .plain ∧ p ∈ W) := by
  cases k <;> cases m <;> simp_all [Occurrence.access]

private theorem atomicSys {A B : Agent} {m1 m2 : Mode} (h1 : ∃ o, m1 = .atomic .sys o)
    (h2 : ∃ o, m2 = .atomic .sys o) : Mode.AtomicFor A B m1 m2 := by
  obtain ⟨o, rfl⟩ := h1; obtain ⟨o', rfl⟩ := h2
  exact ⟨trivial, trivial⟩

private theorem poHB {l : Launch P} {h : History} {p : Addr} {i j : Nat} {x y : Occurrence} {a : Agent}
    (hx : h[i]? = some x) (hy : h[j]? = some y) (lt : i < j) (px : x.program? = some a)
    (py : y.program? = some a) : HB l h p i j :=
  .single ⟨x, y, hx, hy, lt, .inl ⟨a, px, py⟩⟩

private theorem cls_side {o : Occurrence} (h : Cls q C o) :
    (o.program? = some (.cta q.publisher) ∧ ((∃ R W, o = .segment (.cta q.publisher) R W ∧ ∀ p, p ∉ R ∧ p ∉ W) ∨
      (∃ c ∈ q.chunks, ∃ pv ∈ c.payload, o = storeOcc (.cta q.publisher) pv) ∨
      (∃ c ∈ q.chunks, o = bumpOcc (.cta q.publisher) c.flag))) ∨
    (o.program? = some (.cta q.receiver) ∧ ((∃ b ∈ C, o = segOcc (.cta q.receiver) b) ∨
      (∃ c ∈ q.chunks, o = waitOcc (.cta q.receiver) c.flag))) := by
  rcases h with (⟨R, W, rfl, e⟩ | ⟨c, hc, pv, hpv, rfl⟩ | ⟨c, hc, rfl⟩) | (⟨b, hb, rfl⟩ | ⟨c, hc, rfl⟩)
  · exact .inl ⟨rfl, .inl ⟨R, W, rfl, e⟩⟩
  · exact .inl ⟨rfl, .inr (.inl ⟨c, hc, pv, hpv, rfl⟩)⟩
  · exact .inl ⟨rfl, .inr (.inr ⟨c, hc, rfl⟩)⟩
  · exact .inr ⟨rfl, .inl ⟨b, hb, rfl⟩⟩
  · exact .inr ⟨rfl, .inr ⟨c, hc, rfl⟩⟩

private theorem readsFrom_flag (hv : q.Valid env s) (hc : Consumer q.chunks C) {t : Dist.Config Nat}
    {np nr : Nat} (I : Inv q C s t np nr) {c : Chunk} (hcm : c ∈ q.chunks) {i j : Nat} (lt : i < j)
    (hi : t.history[i]? = some (bumpOcc (.cta q.publisher) c.flag)) :
    ReadsFrom t.history i j (.word c.flag) := by
  refine ⟨lt, fun k x ik kj hk => ?_, by simp [Counter.IsBarrier]⟩
  intro kind m acc w
  have fpub : Pub q.chunks c.flag := ⟨c, hcm, List.mem_cons_self ..⟩
  rcases I.cls x (List.mem_of_getElem? hk) with (⟨R, W, rfl, e⟩ | ⟨d, hd, pv, hpv, rfl⟩ |
      ⟨d, hd, rfl⟩) | (⟨b, hb, rfl⟩ | ⟨d, hd, rfl⟩)
  · rcases seg_access acc with ⟨-, -, h⟩ | ⟨-, -, h⟩
    · exact absurd h (e _).1
    · exact absurd h (e _).2
  · simp only [storeOcc, Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at acc
    exact absurd (acc.2.1 ▸ List.mem_map_of_mem hpv) (flag_not_payload (fresh_of hv) hcm hd)
  · simp only [bumpOcc, Occurrence.access, Event.accesses, Bump.accesses, List.mem_singleton,
      Prod.mk.injEq] at acc
    have := I.bumpOnce i k c.flag hi (by rw [hk, acc.2.1])
    omega
  · rcases seg_access acc with ⟨rfl, -, -⟩ | ⟨-, -, h⟩
    · cases w
    · obtain ⟨d, hd, ho⟩ := h
      obtain ⟨r, hr, rfl⟩ := List.mem_iff_getElem.mp hb
      exact absurd fpub (notPub_of_local hv (compute_mem hc hr hd) (.inl ho))
  · simp only [waitOcc, Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at acc
    rw [acc.1] at w; cases w

private theorem syncHB (hv : q.Valid env s) (hc : Consumer q.chunks C) {t : Dist.Config Nat}
    {np nr : Nat} (I : Inv q C s t np nr) {c : Chunk} (hcm : c ∈ q.chunks) {i j : Nat} (lt : i < j)
    (hi : t.history[i]? = some (bumpOcc (.cta q.publisher) c.flag))
    (hj : t.history[j]? = some (waitOcc (.cta q.receiver) c.flag)) (p : Addr) :
    HB (q.launch env C) t.history p i j :=
  .single ⟨_, _, hi, hj, lt, .inr (.inr (.inr (.inl ⟨_, _, .word c.flag, .atomic .sys .release, rfl, rfl,
    rfl, readsFrom_flag hv hc I hcm lt hi, .word c.flag, _, _, rfl, rfl, rfl, rfl, trivial, trivial⟩)))⟩

/-- A conflicting pair of a publisher occurrence and a receiver occurrence is ordered, publisher first. -/
private theorem cross (hv : q.Valid env s) (hc : Consumer q.chunks C) {t : Dist.Config Nat}
    {np nr : Nat} (I : Inv q C s t np nr) {a b : Nat} {xo yo : Occurrence} {p : Addr}
    {k k' : AccessKind} {m m' : Mode} (hx : t.history[a]? = some xo) (hy : t.history[b]? = some yo)
    (px : xo.program? = some (.cta q.publisher)) (py : yo.program? = some (.cta q.receiver))
    (ax : xo.access p k m) (ay : yo.access p k' m')
    (nat : ¬ ((∃ o, m = .atomic .sys o) ∧ ∃ o, m' = .atomic .sys o)) :
    a < b ∧ HB (q.launch env C) t.history p a b := by
  have fresh := fresh_of hv
  have hxo := ((cls_side (I.cls xo (List.mem_of_getElem? hx))).resolve_right fun h =>
    hv.different (congrArg Cta.rank (Agent.cta.inj (Option.some.inj (px.symm.trans h.1))))).2
  have hyo := ((cls_side (I.cls yo (List.mem_of_getElem? hy))).resolve_left fun h =>
    hv.different (congrArg Cta.rank (Agent.cta.inj (Option.some.inj (h.1.symm.trans py))))).2
  rcases hxo with ⟨R, W, rfl, e⟩ | ⟨c, hcm, pv, hpv, rfl⟩ | ⟨c, hcm, rfl⟩
  · rcases seg_access ax with ⟨-, -, h⟩ | ⟨-, -, h⟩
    · exact absurd h (e _).1
    · exact absurd h (e _).2
  · simp only [storeOcc, Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at ax
    obtain ⟨-, rfl, -⟩ := ax
    have ppub : Pub q.chunks pv.1 := ⟨c, hcm, List.mem_cons_of_mem _ (List.mem_map_of_mem hpv)⟩
    rcases hyo with ⟨bc, hb, rfl⟩ | ⟨d, hd, rfl⟩
    · obtain ⟨r, hr, rfl⟩ := List.mem_iff_getElem.mp hb
      rcases seg_access ay with ⟨-, -, hR⟩ | ⟨-, -, hW⟩
      · obtain ⟨j', j'b, ej'⟩ := I.segWait b _ _ hy c hcm pv.1 (List.mem_map_of_mem hpv) hR
        obtain ⟨i', i'j', ei'⟩ := I.waitBump j' _ ej'
        have ai' := I.storeFirst a i' c pv hcm hpv hx ei'
        refine ⟨by omega, .trans (.trans (poHB hx ei' ai' rfl rfl) (syncHB hv hc I hcm i'j' ei' ej' _))
          (poHB ej' hy j'b rfl rfl)⟩
      · obtain ⟨d, hd, ho⟩ := hW
        exact absurd ppub (notPub_of_local hv (compute_mem hc hr hd) (.inl ho))
    · simp only [waitOcc, Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at ay
      obtain ⟨-, e, -⟩ := ay
      exact absurd (e ▸ List.mem_map_of_mem hpv) (flag_not_payload fresh hd hcm)
  · simp only [bumpOcc, Occurrence.access, Event.accesses, Bump.accesses, List.mem_singleton,
      Prod.mk.injEq] at ax
    obtain ⟨-, rfl, rfl⟩ := ax
    have fpub : Pub q.chunks c.flag := ⟨c, hcm, List.mem_cons_self ..⟩
    rcases hyo with ⟨bc, hb, rfl⟩ | ⟨d, hd, rfl⟩
    · obtain ⟨r, hr, rfl⟩ := List.mem_iff_getElem.mp hb
      rcases seg_access ay with ⟨-, -, ⟨d, hd, hR⟩⟩ | ⟨-, -, ⟨d, hd, hW⟩⟩
      · have hdm := compute_mem hc hr hd
        simp only [List.mem_append] at hR
        rcases hR with (h | h) | h
        · exact absurd h (flag_not_payload fresh hcm hdm)
        · exact absurd fpub (notPub_of_local hv hdm (.inr h))
        · exact absurd fpub (notPub_of_local hv hdm (.inl h))
      · exact absurd fpub (notPub_of_local hv (compute_mem hc hr hd) (.inl hW))
    · simp only [waitOcc, Occurrence.access, Event.accesses, List.mem_singleton, Prod.mk.injEq] at ay
      obtain ⟨-, -, rfl⟩ := ay
      exact absurd ⟨⟨_, rfl⟩, ⟨_, rfl⟩⟩ nat

private theorem noRace (hv : q.Valid env s) (hc : Consumer q.chunks C) {t : Dist.Config Nat}
    {np nr : Nat} (I : Inv q C s t np nr) : ¬ DataRace (q.launch env C) t.history := by
  rintro ⟨i, j, x, y, p, k, k', m, m', lt, hx, hy, ax, ay, -, nat, nhb⟩
  have notSys : ∀ {m1 m2 : Mode}, ¬ Mode.AtomicFor x.owner y.owner m m' →
      (m1 = m ∧ m2 = m' ∨ m1 = m' ∧ m2 = m) → ¬ ((∃ o, m1 = .atomic .sys o) ∧ ∃ o, m2 = .atomic .sys o) := by
    rintro m1 m2 nat (⟨rfl, rfl⟩ | ⟨rfl, rfl⟩) ⟨h1, h2⟩
    · exact nat (atomicSys h1 h2)
    · exact nat (atomicSys h2 h1)
  have sideOf : ∀ {o}, o ∈ t.history → o.program? = some (.cta q.publisher) ∨
      o.program? = some (.cta q.receiver) := fun h =>
    (cls_side (I.cls _ h)).elim (fun h => .inl h.1) (fun h => .inr h.1)
  rcases sideOf (List.mem_of_getElem? hx) with px | px <;>
    rcases sideOf (List.mem_of_getElem? hy) with py | py
  · exact nhb (poHB hx hy lt px py)
  · exact nhb (cross hv hc I hx hy px py ax ay (notSys nat (.inl ⟨rfl, rfl⟩))).2
  · have := (cross hv hc I hy hx py px ay ax (notSys nat (.inr ⟨rfl, rfl⟩))).1
    omega
  · exact nhb (poHB hx hy lt px py)

/-! ### Footprint soundness and `SoundLaunch` -/

private theorem view_meta {σ τ : DistState} (n : τ.numRanks = σ.numRanks) (x : τ.context = σ.context)
    (a : Agent) : τ.view a = { σ.view a with mem := (τ.view a).mem } := by
  cases σ; cases τ; cases n; cases x; cases a <;> rfl

private theorem sameLocal_meta {σ τ : DistState} (n : τ.numRanks = σ.numRanks)
    (x : τ.context = σ.context) (a : Agent) : DistState.SameLocal a σ τ :=
  (view_meta n x a).symm

private theorem sameLocal_congr {a : Agent} {σ₁ σ₂ τ₁ τ₂ : DistState}
    (h : DistState.SameLocal a σ₁ σ₂) (n₁ : τ₁.numRanks = σ₁.numRanks) (x₁ : τ₁.context = σ₁.context)
    (n₂ : τ₂.numRanks = σ₂.numRanks) (x₂ : τ₂.context = σ₂.context) :
    DistState.SameLocal a τ₁ τ₂ := by
  unfold DistState.SameLocal at h ⊢
  rw [view_meta n₁ x₁, view_meta n₂ x₂]
  exact congrArg (fun b => { b with mem := (τ₂.view a).mem }) h

private theorem stateExt {σ τ : DistState} (n : σ.numRanks = τ.numRanks) (c : σ.cell = τ.cell)
    (x : σ.context = τ.context) : σ = τ := by
  cases σ; cases τ; cases n; cases c; cases x; rfl

/-- A state that differs from `σ` only in cells visible to CTA `c` is a write-back of `c`'s view. -/
private theorem setView_meta {σ τ : DistState} (n : τ.numRanks = σ.numRanks)
    (x : τ.context = σ.context) (c : Cta)
    (outside : ∀ p, ¬ ViewName.Visible (.cta c) p → τ.cell p = σ.cell p) :
    τ = σ.setView (.cta c) (τ.view (.cta c)) := by
  have self := τ.setView_view (.cta c)
  have cells : (σ.setView (.cta c) (τ.view (.cta c))).cell =
      (τ.setView (.cta c) (τ.view (.cta c))).cell := by
    funext p
    rw [DistState.setView_eq_setSubView, DistState.setView_eq_setSubView]
    by_cases hp : ViewName.Visible (.cta c) p
    · rw [DistState.cell_setSubView_of_visible _ rfl _ _ hp,
        DistState.cell_setSubView_of_visible _ rfl _ _ hp]
    · rw [DistState.cell_setSubView_of_not_visible _ _ _ _ hp,
        DistState.cell_setSubView_of_not_visible _ _ _ _ hp]
      exact (outside p hp).symm
  conv => lhs; rw [← self]
  revert cells
  cases σ; cases τ; cases n; cases x
  intro cells
  generalize DistState.view _ _ = b at cells ⊢
  exact stateExt rfl cells.symm rfl

private theorem putAll_meta (ws : List (Addr × MemCell)) (t : DistState) :
    (putAll ws t).numRanks = t.numRanks ∧ (putAll ws t).context = t.context := by
  induction ws generalizing t with
  | nil => exact ⟨rfl, rfl⟩
  | cons x xs ih => exact ih (t.putCell x.1 x.2)

private theorem applyAll_meta (L : List Chunk) (t : DistState) :
    (applyAll L t).numRanks = t.numRanks ∧ (applyAll L t).context = t.context := by
  induction L generalizing t with
  | nil => exact ⟨rfl, rfl⟩
  | cons c cs ih =>
    have one : (applyC c t).numRanks = t.numRanks ∧ (applyC c t).context = t.context := by
      rw [applyC_eq]; exact putAll_meta _ _
    exact ⟨(ih (applyC c t)).1.trans one.1, (ih (applyC c t)).2.trans one.2⟩

private theorem cut_sound {w : CellWrites} (hw : w.put = DistState.putCell) (b : Cut) (c : Cta)
    (vis : ∀ d ∈ b.compute, ∀ p ∈ d.outputs, ViewName.Visible (.cta c) p) :
    (b.segment w (.cta c)).FootprintSound := by
  have run : ∀ σ, (b.segment w (.cta c)).run σ = some (applyAll b.compute σ) := by
    intro σ; simp only [Cut.segment, applyAll, apply_canon hw]
  constructor
  · intro σ σ' h p hp
    rw [run] at h; cases h
    exact applyAll_frame _ (fun m => hp (List.mem_flatMap.mp m)) σ
  · intro σ σ' h
    rw [run] at h; cases h
    obtain ⟨n, x⟩ := applyAll_meta b.compute σ
    refine ⟨⟨_, setView_meta n x c fun p np => applyAll_frame _ (fun m => ?_) σ⟩,
      fun a _ _ => sameLocal_meta n x a⟩
    obtain ⟨d, hd, ho⟩ := List.mem_flatMap.mp m
    exact np (vis d hd p ho)
  · intro σ₁ σ₂ agree loc
    refine ⟨rfl, rfl, fun σ₁' h => ?_⟩
    rw [run] at h; cases h
    obtain ⟨n₁, x₁⟩ := applyAll_meta b.compute σ₁
    obtain ⟨n₂, x₂⟩ := applyAll_meta b.compute σ₂
    refine ⟨_, run σ₂, fun p hp => ?_, sameLocal_congr loc n₁ x₁ n₂ x₂⟩
    have ag := applyAll_agree b.compute (A := σ₁) (B := σ₂) (fun p hp => agree p (by
      obtain ⟨d, hd, hf⟩ := List.mem_flatMap.mp hp; exact ⟨d, hd, hf⟩)) p
    rw [ag, if_pos (List.mem_flatMap.mpr hp)]

private theorem idle_sound' (a : Agent) : (idleSegment a).FootprintSound := by
  constructor
  · intro s s' h p _
    cases h
    rfl
  · intro s s' h
    cases h
    exact ⟨⟨s.view a, (s.setView_view a).symm⟩, fun _ _ _ => rfl⟩
  · intro s t _ localEq
    refine ⟨rfl, rfl, ?_⟩
    intro u h
    cases h
    exact ⟨t, rfl, fun _ hp => False.elim hp, localEq⟩

private theorem program_sound {w : CellWrites} (hw : w.put = DistState.putCell) (xs : List Cut) (c : Cta)
    (vis : ∀ b ∈ xs, ∀ d ∈ b.compute, ∀ p ∈ d.outputs, ViewName.Visible (.cta c) p) (i : Nat) :
    ((program xs w (.cta c)).segment i).FootprintSound := by
  simp only [program]
  split
  · rename_i b e
    exact cut_sound hw b c (vis b (List.mem_of_getElem? e))
  · exact idle_sound' _

private theorem withinSelf' (a : Agent) : a.within a := by
  cases a <;> simp [Agent.within, Agent.cta?, Agent.rankOf]

private theorem next_emit {xs : List Cut} {w : CellWrites} {a : Agent} {pc : Nat} {σ : DistState}
    {h : Emission} {tl : List Emission} {k : List (Option MemCell) → Nat}
    (hn : (program xs w a).next pc σ = .emitGroup h tl k) :
    ∃ ev, xs[pc]? >>= Cut.issue = some ev ∧ h = ⟨a, ev.1, ev.2⟩ ∧ tl = [] := by
  simp only [program] at hn
  split at hn
  · rename_i e v he; cases hn; exact ⟨(e, v), he, rfl, rfl⟩
  · cases hn

/-- The event shapes the launch can issue: plain payload stores, flag sets and flag waits. -/
private theorem issue_shape (hc : Consumer q.chunks C) {xs : List Cut}
    (hxs : xs = publish q.chunks ∨ xs = C ∨ xs = []) {pc : Nat} {ev : Event × AccessValue}
    (h : xs[pc]? >>= Cut.issue = some ev) :
    (∃ p v, ev = (.access .store p .plain, .store v)) ∨
      ∃ f m, ev = (.bump ⟨.word f, .set, 1, m⟩, .noValue) ∨ ∃ cmp n, ev = (.wait (.word f) cmp n m, .noValue) := by
  rcases hxs with rfl | hC | rfl
  · rw [publish_eq] at h
    cases e : ((allItems q.chunks).map itemCut)[pc]? with
    | none => rw [e] at h; cases h
    | some b =>
      rw [e] at h
      obtain ⟨x, -, rfl⟩ := List.mem_map.mp (List.mem_of_getElem? e)
      obtain ⟨p, v, bb⟩ := x
      cases bb <;> cases h
      · exact .inl ⟨p, v, rfl⟩
      · exact .inr ⟨p, _, .inl rfl⟩
  · rw [hC] at h
    cases e : C[pc]? with
    | none => rw [e] at h; cases h
    | some b =>
      rw [e] at h
      obtain ⟨lt, eb⟩ := List.getElem?_eq_some_iff.mp e
      have := hc.issue pc lt
      rw [eb] at this
      change b.issue = some ev at h
      rw [this] at h
      cases ec : q.chunks[pc]? with
      | none => rw [ec] at h; cases h
      | some c =>
        rw [ec] at h; cases h
        exact .inr ⟨c.flag, _, .inr ⟨_, _, rfl⟩⟩
  · simp at h

private theorem launch_xs (a : Agent) : (q.launch env C).program a =
    program (if a = .cta q.publisher then publish q.chunks else if a = .cta q.receiver then C else [])
      env.cells a := rfl

private theorem xs_cases (a : Agent) :
    let xs := if a = .cta q.publisher then publish q.chunks else if a = .cta q.receiver then C else []
    xs = publish q.chunks ∨ xs = C ∨ xs = [] := by
  intro xs
  by_cases h1 : a = .cta q.publisher
  · exact .inl (if_pos h1)
  · by_cases h2 : a = .cta q.receiver
    · exact .inr (.inl (by simp only [xs, if_neg h1, if_pos h2]))
    · exact .inr (.inr (by simp only [xs, if_neg h1, if_neg h2]))

/-- Programs of the launch keep every occurrence on its owner's path. -/
private def Loc (t : Dist.Config Nat) : Prop :=
  (∀ a h tl k, t.pc a = some (.waiting h tl k) → h.actor = a ∧ tl = []) ∧
    ∀ x ∈ t.history, ∀ a, x.program? = some a → x.owner = a

private theorem loc_step {t t' : Dist.Config Nat} {ch : Choice} (L : Loc t)
    (st : step (q.launch env C) t ch t') : Loc t' := by
  obtain ⟨pcs, hist⟩ := L
  cases st with
  | @segment a pc seg mem atPC code owner access success =>
    constructor
    · intro b h tl k cur
      by_cases e : b = a
      · subst e
        simp only [Function.update_self] at cur
        rw [launch_xs, next_cursor] at cur
        obtain ⟨-, ev, -, rfl, rfl, -⟩ := stg_waiting cur
        exact ⟨rfl, rfl⟩
      · exact pcs b h tl k (by simpa [Function.update_of_ne e] using cur)
    · intro x hx b hb
      simp only [List.mem_append, List.mem_singleton] at hx
      rcases hx with hx | rfl
      · exact hist x hx b hb
      · exact Option.some.inj hb
  | @fire a h tl k final values atPC owned events =>
    obtain ⟨actor, rfl⟩ := pcs _ _ _ _ atPC
    obtain ⟨mem, pend, v, -, rfl⟩ := fire_one events
    constructor
    · intro b h' tl' k' cur
      by_cases e : b = a
      · subst e; simp at cur
      · exact pcs b h' tl' k' (by simpa [Function.update_of_ne e] using cur)
    · intro x hx b hb
      simp only [List.mem_append, List.mem_singleton] at hx
      rcases hx with hx | rfl
      · exact hist x hx b hb
      · exact actor.trans (Option.some.inj hb)
  | deliver =>
    refine ⟨pcs, fun x hx b hb => ?_⟩
    simp only [List.mem_append, List.mem_singleton] at hx
    rcases hx with hx | rfl
    · exact hist x hx b hb
    · cases hb

private theorem loc_run {s' : DistState} {sched : Schedule} {f : Dist.Config Nat}
    (run : Run (q.launch env C) ((q.launch env C).initial s') sched f) : Loc f := by
  have go : ∀ {u v : Dist.Config Nat} {cs}, Run (q.launch env C) u cs v → Loc u → Loc v := by
    intro u v cs r
    induction r with
    | nil => exact id
    | cons first _ ih => exact fun L => ih (loc_step L first)
  refine go run ⟨fun a h tl k e => ?_, fun _ hx => by cases hx⟩
  change ((q.launch env C).start a).map Cursor.ready = some _ at e
  cases hs : (q.launch env C).start a <;> simp [hs] at e

private theorem sound (hv : q.Valid env s) (hc : Consumer q.chunks C) : SoundLaunch (q.launch env C) := by
  have ne : q.publisher ≠ q.receiver := fun e => hv.different (congrArg Cta.rank e)
  have hw := hv.canonicalWrites
  constructor
  · exact fun _ _ _ _ _ _ => rfl
  · intro a pc
    by_cases h1 : a = .cta q.publisher
    · subst h1; rw [prog_pub]
      exact program_sound hw _ _ (fun b hb d hd => by rw [publish_compute hb] at hd; cases hd) pc
    · by_cases h2 : a = .cta q.receiver
      · subst h2; rw [prog_rcv ne]
        refine program_sound hw _ _ (fun b hb d hd p hp => hv.outputVisible d ?_ p hp) pc
        rw [← hc.flat]; exact List.mem_flatMap.mpr ⟨b, hb, hd⟩
      · rw [prog_other h1 h2]; simp only [program, List.getElem?_nil]; exact idle_sound' a
  · intro a c st hca
    change (if a = .cta q.publisher ∨ a = .cta q.receiver then some 0 else none).isSome = Bool.true at st
    split at st
    · rename_i h
      rcases h with rfl | rfl <;> cases hca
      · exact hv.dims.1
      · exact hv.dims.2
    · cases st
  · intro a pc σ h tl k hn
    rw [launch_xs] at hn
    obtain ⟨ev, -, rfl, rfl⟩ := next_emit hn
    refine ⟨.inl rfl, fun x hx => ?_⟩
    rw [List.mem_singleton.mp hx]; exact withinSelf' a
  · intro s' sched f run x hx y hy a px py
    have hist := (loc_run run).2
    rw [hist x hx a px, hist y hy a py]
    exact .inl (withinSelf' a)
  · intro s' sched f run x hx y hy c g t tx ty a b px py
    have hist := (loc_run run).2
    exact (hist x hx a px).symm.trans (tx.trans (ty.symm.trans (hist y hy b py)))
  · refine Launch.BarrierFree.rosters fun x ⟨a, pc, σ, h, tl, k, hn, hx⟩ => ?_
    rw [launch_xs] at hn
    obtain ⟨ev, he, rfl, rfl⟩ := next_emit hn
    rw [List.mem_singleton.mp hx]
    rcases issue_shape hc (xs_cases a) he with ⟨p, v, rfl⟩ | ⟨f, m, rfl | ⟨cmp, n, rfl⟩⟩ <;>
      refine ⟨fun b hb => ?_, fun c cmp n m hw => ?_, fun t b ht => ?_⟩ <;>
      first
        | (simp only [Event.bump?, reduceCtorEq] at hb; done)
        | (simp only [Event.bump?, Option.some.injEq] at hb; subst hb; exact id)
        | (simp only [reduceCtorEq] at hw; done)
        | (simp only [Event.wait.injEq] at hw; obtain ⟨rfl, -⟩ := hw; exact fun h => h.elim)
        | (simp only [reduceCtorEq] at ht)

/-! ### Enabled steps and fault freedom -/

private theorem trace_quiet {t : Dist.Config Nat} {np nr : Nat} (I : Inv q C s t np nr) (p : Addr) :
    ¬ InFlight t.trace p := by
  rintro ⟨tr, pos, -⟩
  have zero : t.trace.countP (fun x => x.2 = .initiate tr) = 0 := by
    rw [List.countP_eq_zero]
    intro x hx e
    obtain ⟨o, ho, ex⟩ := List.mem_filterMap.mp hx
    simp only [decide_eq_true_eq] at e
    rcases I.cls o ho with (⟨R, W, rfl, -⟩ | ⟨c, -, pv, -, rfl⟩ | ⟨c, -, rfl⟩) | (⟨b, -, rfl⟩ | ⟨c, -, rfl⟩) <;>
      simp only [Occurrence.event?, storeOcc, bumpOcc, waitOcc, segOcc, reduceCtorEq,
        Option.some.injEq] at ex <;> subst ex <;> cases e
  unfold Transfer.pending at pos
  omega

private theorem noFence {t : Dist.Config Nat} {np nr : Nat} (I : Inv q C s t np nr) (x : Emission) :
    ¬ PendingFence t.toMachine x := by
  rintro (⟨old, ho, -⟩ | ⟨-, old, ho, -⟩) <;>
    · change old ∈ t.pending at ho
      rw [I.pend] at ho; cases ho

private theorem fire_step {t : Dist.Config Nat} {np nr : Nat} (I : Inv q C s t np nr) {a : Agent}
    {x : Emission} {k : List (Option MemCell) → Nat} (hpc : t.pc a = some (.waiting x [] k))
    (actor : x.actor = a) (acc : x.event.AccessibleBy (q.launch env C).symm x.actor)
    {mem : DistState} {pend : List Outstanding} {v : Option MemCell}
    (fire : Fire (q.launch env C) t.toMachine x mem pend v) :
    ∃ t', step (q.launch env C) t (.agent a) t' :=
  ⟨_, .fire hpc (fun y hy => by rw [List.mem_singleton.mp hy, actor]; exact withinSelf' a)
    (.cons acc (fun _ p _ _ => trace_quiet I p) (noFence I x) fire (.nil _))⟩

private theorem pub_step (hv : q.Valid env s) {t : Dist.Config Nat} {np nr : Nat}
    (I : Inv q C s t np nr) {cur : Cursor Nat} (hpc : t.pc (.cta q.publisher) = some cur) :
    ∃ t', step (q.launch env C) t (.agent (.cta q.publisher)) t' := by
  cases cur with
  | ready pc =>
    obtain ⟨run, empty, agent⟩ := pub_segment (q := q) (env := env) pc t.mem
    refine ⟨_, .segment hpc rfl (by rw [prog_pub]; exact agent) (fun p hp => ?_)
      (by rw [prog_pub]; exact run)⟩
    rw [prog_pub] at hp
    rcases (Set.mem_union _ _ _).mp hp with h | h
    · exact absurd h (empty p).1
    · exact absurd h (empty p).2
  | waiting h tl k =>
    obtain ⟨-, hi, rfl, rfl, rfl⟩ := pub_waiting I hpc
    have hx := List.getElem_mem hi
    rcases item_cases hx with ⟨c, hc, pv, hpv, ex⟩ | ⟨c, hc, ex⟩
    · rw [ex] at hpc
      refine fire_step I hpc rfl (fun kind p mode hm => ?_) (.store _ _ _ _)
      simp only [itemEm, Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
      obtain ⟨-, rfl, -⟩ := hm
      exact (hv.shared c hc pv.1 (List.mem_cons_of_mem _ (List.mem_map_of_mem hpv))).2.1
    · rw [ex] at hpc
      refine fire_step I hpc rfl (fun kind p mode hm => ?_) (.bump _ _ 0 (fun h => by cases h))
      simp only [itemEm, Event.accesses, Bump.accesses, List.mem_singleton, Prod.mk.injEq] at hm
      obtain ⟨-, rfl, -⟩ := hm
      exact (hv.shared c hc c.flag (List.mem_cons_self ..)).2.1

private theorem rcv_ready (hv : q.Valid env s) (hc : Consumer q.chunks C) {t : Dist.Config Nat}
    {np nr : Nat} (I : Inv q C s t np nr) {pc : Nat} (hpc : t.pc (.cta q.receiver) = some (.ready pc)) :
    ∃ t', step (q.launch env C) t (.agent (.cta q.receiver)) t' := by
  have ne : q.publisher ≠ q.receiver := fun e => hv.different (congrArg Cta.rank e)
  have h2 := hpc
  rw [I.pcR] at h2
  obtain ⟨even, rfl⟩ := stg_ready h2
  have lt : nr / 2 < C.length := by have := I.bR; have := hc.length; omega
  obtain ⟨segEq, run⟩ := rcv_segment (q := q) hv.canonicalWrites lt t.mem
  refine ⟨_, .segment hpc rfl (by rw [prog_rcv ne, segEq]; rfl) (fun p hp => ?_)
    (by rw [prog_rcv ne, segEq]; exact run)⟩
  rw [prog_rcv ne, segEq] at hp
  refine ⟨?_, trace_quiet I p⟩
  rcases (Set.mem_union _ _ _).mp hp with ⟨d, hd, hf⟩ | ⟨d, hd, ho⟩
  · have dm := compute_mem hc lt hd
    simp only [List.mem_append, List.mem_map] at hf
    rcases hf with (⟨pv, hpv, rfl⟩ | hi) | ho
    · exact (hv.shared d dm pv.1 (List.mem_cons_of_mem _ (List.mem_map_of_mem hpv))).2.2
    · exact hv.localCells d dm p (List.mem_append_left _ hi)
    · exact hv.localCells d dm p (List.mem_append_right _ ho)
  · exact hv.localCells d (compute_mem hc lt hd) p (List.mem_append_right _ ho)

/-- A waiting receiver either fires or is a well-formed blocked wait on an unset flag. -/
private theorem rcv_wait (hv : q.Valid env s) (hc : Consumer q.chunks C) {t : Dist.Config Nat}
    {np nr : Nat} (I : Inv q C s t np nr) {h : Emission} {tl : List Emission}
    {k : List (Option MemCell) → Nat} (hpc : t.pc (.cta q.receiver) = some (.waiting h tl k)) :
    ((∃ c ∈ q.chunks, h.event = .wait (.word c.flag) .eq 1 (.atomic .sys .acquire) ∧
        bumpOcc (.cta q.publisher) c.flag ∈ t.history) →
      ∃ t', step (q.launch env C) t (.agent (.cta q.receiver)) t') ∧
    ((∀ c ∈ q.chunks, h.event = .wait (.word c.flag) .eq 1 (.atomic .sys .acquire) →
        bumpOcc (.cta q.publisher) c.flag ∉ t.history) →
      (∀ x ∈ h :: tl, x.actor.within (.cta q.receiver)) ∧
        BlockedGroup (q.launch env C) (.cta q.receiver) t.toMachine (h :: tl)) := by
  obtain ⟨-, c, ec, rfl, rfl, rfl⟩ := rcv_waiting hc I hpc
  have hcm := List.mem_of_getElem? ec
  have acc : Event.AccessibleBy (q.launch env C).symm (.cta q.receiver)
      (.wait (.word c.flag) .eq 1 (.atomic .sys .acquire)) := by
    intro kind p mode hm
    simp only [Event.accesses, List.mem_singleton, Prod.mk.injEq] at hm
    obtain ⟨-, rfl, -⟩ := hm
    exact (hv.shared c hcm c.flag (List.mem_cons_self ..)).2.2
  refine ⟨fun ⟨d, hdm, he, bumped⟩ => ?_, fun nb => ?_⟩
  · simp only [Event.wait.injEq, Counter.word.injEq] at he
    rw [← he.1] at bumped
    refine fire_step I hpc rfl acc (.wait _ _ _ _ _ 1 ?_ rfl)
    change (t.mem.cell c.flag).readAs .nat = some 1
    rw [(I.memFlag c hcm).1 bumped, MemCell.readAs_of_same]
  · have unset := nb c hcm rfl
    refine ⟨fun x hx => by rw [List.mem_singleton.mp hx]; exact withinSelf' _,
      [], _, [], t.toMachine, [], rfl, .nil _, acc, fun _ p _ _ => trace_quiet I p,
      .inr ⟨_, _, _, _, 0, rfl, rfl, ?_, ?_⟩⟩
    · change (t.mem.cell c.flag).readAs .nat = some 0
      rw [(I.memFlag c hcm).2 unset, hv.initial c hcm, MemCell.readAs_of_same]
    · show ¬ ((0 : Nat) = 1)
      decide

private theorem noFault (hv : q.Valid env s) (hc : Consumer q.chunks C) {t : Dist.Config Nat}
    {np nr : Nat} (I : Inv q C s t np nr) : ¬ Fault (q.launch env C) t := by
  rintro (⟨a, cur, hpc, stuck, m⟩ | ⟨o, ho, -⟩)
  · by_cases h1 : a = .cta q.publisher
    · subst h1; exact stuck (pub_step hv I hpc)
    · by_cases h2 : a = .cta q.receiver
      · subst h2
        cases cur with
        | ready pc => exact stuck (rcv_ready hv hc I hpc)
        | waiting h tl k =>
          by_cases bumped : ∃ c ∈ q.chunks, h.event = .wait (.word c.flag) .eq 1 (.atomic .sys .acquire) ∧
              bumpOcc (.cta q.publisher) c.flag ∈ t.history
          · exact stuck ((rcv_wait hv hc I hpc).1 bumped)
          · exact m ((rcv_wait hv hc I hpc).2 fun c hcm he hb => bumped ⟨c, hcm, he, hb⟩)
      · rw [I.pcO a h1 h2] at hpc; cases hpc
  · rw [I.pend] at ho; cases ho

/-! ### Progress, completion and the final memory -/

private theorem pub_issue {i : Nat} (hi : i < (allItems q.chunks).length) :
    ∃ ev, (publish q.chunks)[i]? >>= Cut.issue = some ev := by
  rw [publish_eq, List.getElem?_map, List.getElem?_eq_getElem hi]
  obtain ⟨p, v, b⟩ := (allItems q.chunks)[i]
  cases b
  · exact ⟨_, rfl⟩
  · exact ⟨_, rfl⟩

private theorem done_counts (hc : Consumer q.chunks C) {t : Dist.Config Nat} {np nr : Nat}
    (I : Inv q C s t np nr) (done : Complete t) :
    np = 2 * (allItems q.chunks).length + 1 ∧ nr = 2 * q.chunks.length + 1 := by
  have p := done.1 (.cta q.publisher)
  have r := done.1 (.cta q.receiver)
  rw [I.pcP] at p
  rw [I.pcR] at r
  obtain ⟨op, ip⟩ := stg_none p
  obtain ⟨orr, ir⟩ := stg_none r
  have bp := I.bP
  have br := I.bR
  constructor
  · by_contra ne
    obtain ⟨ev, e⟩ := pub_issue (q := q) (i := np / 2) (by omega)
    rw [e] at ip; cases ip
  · by_contra ne
    have lt : nr / 2 < C.length := by have := hc.length; omega
    have hi := hc.issue (nr / 2) lt
    rw [List.getElem?_eq_getElem lt] at ir
    change C[nr / 2].issue = none at ir
    rw [hi, List.getElem?_eq_getElem (by have := hc.length; omega)] at ir
    cases ir

/-- Every flag is set once the publisher has issued all its items. -/
private theorem all_bumped {t : Dist.Config Nat} {nr : Nat}
    (I : Inv q C s t (2 * (allItems q.chunks).length + 1) nr) {c : Chunk} (hc : c ∈ q.chunks) :
    bumpOcc (.cta q.publisher) c.flag ∈ t.history := by
  obtain ⟨i, hi, e⟩ := List.mem_iff_getElem.mp (flag_item hc)
  have := I.firedP i hi (by omega)
  rw [e] at this
  exact this

private theorem all_stored (hv : q.Valid env s) {t : Dist.Config Nat} {nr : Nat}
    (I : Inv q C s t (2 * (allItems q.chunks).length + 1) nr) {c : Chunk} (hc : c ∈ q.chunks)
    {pv : Addr × MemCell} (hpv : pv ∈ c.payload) : storeOcc (.cta q.publisher) pv ∈ t.history :=
  stores_of_bump hv I hc (all_bumped I hc) pv hpv

private theorem progress (hv : q.Valid env s) (hc : Consumer q.chunks C) {t : Dist.Config Nat}
    {np nr : Nat} (I : Inv q C s t np nr)
    (more : np + nr < 2 * (allItems q.chunks).length + 1 + (2 * q.chunks.length + 1)) :
    ∃ ch t', step (q.launch env C) t ch t' := by
  by_cases hp : np < 2 * (allItems q.chunks).length + 1
  · have some : ∃ cur, t.pc (.cta q.publisher) = some cur := by
      rw [I.pcP]
      by_cases ev : np % 2 = 0
      · exact ⟨_, by rw [stg, if_pos ev]⟩
      · obtain ⟨e, he⟩ := pub_issue (q := q) (i := np / 2) (by omega)
        exact ⟨_, by rw [stg, if_neg ev, he]; rfl⟩
    obtain ⟨cur, hpc⟩ := some
    exact ⟨_, pub_step hv I hpc⟩
  · have np_eq : np = 2 * (allItems q.chunks).length + 1 := by have := I.bP; omega
    subst np_eq
    have hr : nr < 2 * q.chunks.length + 1 := by omega
    by_cases ev : nr % 2 = 0
    · exact ⟨_, rcv_ready hv hc I (pc := nr / 2) (by rw [I.pcR, stg, if_pos ev])⟩
    · have lt : nr / 2 < C.length := by have := hc.length; omega
      have lt' : nr / 2 < q.chunks.length := by omega
      have hpc : t.pc (.cta q.receiver) = some (.waiting ⟨.cta q.receiver,
          (waitIssue q.chunks[nr / 2]).1, (waitIssue q.chunks[nr / 2]).2⟩ [] fun _ => nr / 2 + 1) := by
        rw [I.pcR]
        simp only [stg, ev, if_false, List.getElem?_eq_getElem lt]
        rw [show (some C[nr / 2] >>= Cut.issue) = C[nr / 2].issue from rfl, hc.issue _ lt,
          List.getElem?_eq_getElem lt']
        rfl
      exact ⟨_, (rcv_wait hv hc I hpc).1 ⟨_, List.getElem_mem lt', rfl,
        all_bumped I (List.getElem_mem lt')⟩⟩

private theorem complete_of (hc : Consumer q.chunks C) {t : Dist.Config Nat} {np nr : Nat}
    (I : Inv q C s t np nr)
    (all : np + nr = 2 * (allItems q.chunks).length + 1 + (2 * q.chunks.length + 1)) : Complete t := by
  have np_eq : np = 2 * (allItems q.chunks).length + 1 := by have := I.bP; have := I.bR; omega
  have nr_eq : nr = 2 * q.chunks.length + 1 := by have := I.bP; have := I.bR; omega
  refine ⟨fun a => ?_, fun o ho => by rw [I.pend] at ho; cases ho⟩
  by_cases h1 : a = .cta q.publisher
  · subst h1; rw [I.pcP, np_eq]
    have : (2 * (allItems q.chunks).length + 1) / 2 = (allItems q.chunks).length := by omega
    simp [stg, this, publish_eq]
  · by_cases h2 : a = .cta q.receiver
    · subst h2; rw [I.pcR, nr_eq]
      have e : (2 * q.chunks.length + 1) / 2 = q.chunks.length := by omega
      have lt : q.chunks.length < C.length := by have := hc.length; omega
      simp only [stg, e, show (2 * q.chunks.length + 1) % 2 = 1 by omega, one_ne_zero, if_false,
        List.getElem?_eq_getElem lt]
      rw [show (some C[q.chunks.length] >>= Cut.issue) = C[q.chunks.length].issue from rfl, hc.issue _ lt,
        List.getElem?_eq_none_iff.mpr (le_refl _)]
      rfl
    · exact I.pcO a h1 h2

private theorem complete_from (hv : q.Valid env s) (hc : Consumer q.chunks C) :
    ∀ n {t : Dist.Config Nat} {np nr : Nat}, Inv q C s t np nr →
      2 * (allItems q.chunks).length + 1 + (2 * q.chunks.length + 1) = np + nr + n →
      ∃ sched f, Run (q.launch env C) t sched f ∧ Complete f ∧ ∃ np' nr', Inv q C s f np' nr' := by
  intro n
  induction n with
  | zero => exact fun I e => ⟨[], _, .nil _, complete_of hc I (by omega), _, _, I⟩
  | succ n ih =>
    intro t np nr I e
    obtain ⟨ch, t', st⟩ := progress hv hc I (by omega)
    obtain ⟨np', nr', I', sum⟩ := inv_step hv hc I st
    obtain ⟨sched, f, run, done, rest⟩ := ih I' (by omega)
    exact ⟨ch :: sched, f, .cons st run, done, rest⟩

/-- The memory of a complete configuration: every chunk published and computed once. -/
private theorem final_cells (hv : q.Valid env s) (hc : Consumer q.chunks C) {t : Dist.Config Nat}
    {np nr : Nat} (I : Inv q C s t np nr) (done : Complete t) :
    t.mem.cell = (applyAll q.chunks (sStar q.chunks s)).cell := by
  obtain ⟨rfl, rfl⟩ := done_counts hc I done
  funext p
  by_cases hp : Pub q.chunks p
  · rw [applyAll_frame _ (pub_not_output hv (fun _ h => h) hp)]
    obtain ⟨c, hcm, hw⟩ := hp
    rcases List.mem_cons.mp hw with rfl | hpay
    · rw [(I.memFlag c hcm).1 (all_bumped I hcm)]
      exact (sStar_item (fresh_of hv) (flag_item hcm) s).symm
    · obtain ⟨pv, hpv, rfl⟩ := List.mem_map.mp hpay
      rw [(I.memPay c hcm pv hpv).1 (all_stored hv I hcm hpv)]
      exact (sStar_item (fresh_of hv) (payload_item hcm hpv) s).symm
  · rw [I.memRest p hp, rcvMem, show (2 * q.chunks.length + 1 + 1) / 2 = C.length by
      have := hc.length; omega, List.take_length, hc.flat]

/-- The common result for any consumer: safe, completes, and every complete run ends
with the same memory. -/
private theorem consumer_correct (hv : q.Valid env s) (hc : Consumer q.chunks C) :
    Safe (q.launch env C) s ∧ Completes (q.launch env C) s ∧
      ∀ sched f, Run (q.launch env C) ((q.launch env C).initial s) sched f → Complete f →
        f.mem.cell = (applyAll q.chunks (sStar q.chunks s)).cell := by
  have ne : q.publisher ≠ q.receiver := fun e => hv.different (congrArg Cta.rank e)
  have I0 := initial_inv q env C s ne
  have reach : ∀ sched f, Run (q.launch env C) ((q.launch env C).initial s) sched f →
      ∃ np nr, Inv q C s f np nr := fun _ _ run => run_inv hv hc run I0
  refine ⟨⟨sound hv hc, fun sched f run => ?_, fun sched f run => ?_⟩, ?_, fun sched f run done => ?_⟩
  · obtain ⟨np, nr, I⟩ := reach sched f run; exact noRace hv hc I
  · obtain ⟨np, nr, I⟩ := reach sched f run; exact noFault hv hc I
  · obtain ⟨sched, f, run, done, np, nr, I⟩ := complete_from hv hc (2 * (allItems q.chunks).length + 1 + (2 * q.chunks.length + 1)) I0
      (by omega)
    exact ⟨sched, f, run, done, noRace hv hc I⟩
  · obtain ⟨np, nr, I⟩ := reach sched f run; exact final_cells hv hc I done

end Launch

end OverlapProof

/-- #244. Moving the same deterministic chunk computations before future
acquires preserves all complete outputs in both directions. The finite launch
uses the actual release/acquire word events and the receiver reads the fired
payloads from memory. Tutorial 07/08 clients must link their front ends and
the concrete numerical fragment to this launch. Known limitation: `Completes` is
existential; it gives one complete race-free schedule per launch and does not
exclude deadlock on other schedules (#236, condition 4). Proved (#244). -/
theorem overlap (q : Layout) (env : Launch P) (s : DistState) (h : q.Valid env s)
    (observe : (Addr → MemCell) → O) :
    let x := q.launch env (eager [] q.chunks)
    let y := q.launch env (delayed q.chunks)
    Safe x s ∧ Completes x s ∧ Safe y s ∧ Completes y s ∧ DistEquiv x y s observe := by
  intro x y
  obtain ⟨sx, cx, fx⟩ := OverlapProof.consumer_correct h (OverlapProof.eager_consumer q.chunks)
  obtain ⟨sy, cy, fy⟩ := OverlapProof.consumer_correct h (OverlapProof.delayed_consumer q.chunks)
  refine ⟨sx, cx, sy, cy, fun out => ⟨fun ⟨_, f, run, done, e⟩ => ?_, fun ⟨_, f, run, done, e⟩ => ?_⟩⟩
  · obtain ⟨sched, g, rg, dg, -⟩ := cy
    exact ⟨sched, g, rg, dg, by rw [fy _ _ rg dg, ← fx _ _ run done, e]⟩
  · obtain ⟨sched, g, rg, dg, -⟩ := cx
    exact ⟨sched, g, rg, dg, by rw [fx _ _ rg dg, ← fy _ _ run done, e]⟩

#axiomsClean overlap

namespace Example
def cells (i : Nat) : Addr := ⟨.global 1, "chunked", i⟩

private def natHead (vs : List MemCell) : Nat := ((vs.head? >>= (·.readAs .nat))).getD 0

def chunk (i v : Nat) : Chunk where
  flag := cells i
  payload := [(cells (i+2), .of .nat v)]
  inputs := []
  outputs := [cells 4]
  value := fun payload _ old _ => .of .nat (natHead payload + natHead old)

def layout : Layout := ⟨⟨0,[0]⟩, ⟨1,[0]⟩, [chunk 0 7, chunk 1 11]⟩
def environment := Examples.exampleEnv Examples.writes

theorem valid : layout.Valid environment Examples.exampleState := by
  constructor
  · rfl
  · decide
  · decide
  · decide
  · intro c hc p hp
    simp only [layout, List.mem_cons, List.not_mem_nil, or_false] at hc
    rcases hc with rfl | rfl <;> simp [chunk] at hp <;> subst p <;> decide
  · intro c hc p hp
    simp only [layout, List.mem_cons, List.not_mem_nil, or_false] at hc
    rcases hc with rfl | rfl <;> simp [chunk] at hp <;> subst p <;> decide
  · intro c hc
    rfl
  · intro c hc p hp
    simp only [layout, List.mem_cons, List.not_mem_nil, or_false] at hc
    rcases hc with rfl | rfl <;> simp [chunk] at hp <;>
      rcases hp with rfl | rfl <;> exact ⟨⟨1,rfl⟩, by decide, by decide⟩
  · intro c hc p hp
    simp only [layout, List.mem_cons, List.not_mem_nil, or_false] at hc
    rcases hc with rfl | rfl <;> simp [chunk] at hp <;> subst p <;> decide

/-- One receiver on rank 1 accumulates both actual transmitted words. On
publication memory 7/11 the eager intermediate is 7 and the final is 18.
The delayed variant has no compute segment between its two acquires. -/
theorem overlapPremises :
    layout.Valid environment Examples.exampleState ∧
    let initialized := (Examples.exampleState.putCell (cells 2) (.of .nat 7)).putCell (cells 3) (.of .nat 11)
    let a := Agent.cta layout.receiver
    let x := layout.launch environment (eager [] layout.chunks)
    let y := layout.launch environment (delayed layout.chunks)
    (((x.program a).segment 1).run initialized).map (fun s => (s.cell (cells 4)).readAs .nat) =
      some (some 7) ∧
    (((y.program a).segment 1).run initialized).map (fun s => (s.cell (cells 4)).readAs .nat) =
      some (some 0) ∧
    (((y.program a).segment 2).run initialized).map (fun s => (s.cell (cells 4)).readAs .nat) =
      some (some 18) := ⟨valid, rfl, rfl, rfl⟩

/-- #244 non-vacuity. `overlap` applies to this layout: both launches are safe and
complete, and both attain the accumulator value 18 = 7 + 11 at the end of a real
complete schedule. The delayed launch's output is obtained through `DistEquiv`. -/
theorem overlapWitness :
    let x := layout.launch environment (eager [] layout.chunks)
    let y := layout.launch environment (delayed layout.chunks)
    let read := fun m : Addr → MemCell => (m (cells 4)).readAs .nat
    Safe x Examples.exampleState ∧ Completes x Examples.exampleState ∧
      Safe y Examples.exampleState ∧ Completes y Examples.exampleState ∧
      CompleteOutput x Examples.exampleState read (some 18) ∧
      CompleteOutput y Examples.exampleState read (some 18) := by
  intro x y read
  obtain ⟨sx, cx, sy, cy, eq⟩ := overlap layout environment Examples.exampleState valid read
  obtain ⟨-, -, final⟩ := OverlapProof.consumer_correct valid (OverlapProof.eager_consumer layout.chunks)
  obtain ⟨sched, f, run, done, quiet⟩ := cx
  have out : CompleteOutput x Examples.exampleState read (some 18) :=
    ⟨sched, f, run, done, by simp only [read]; rw [final _ _ run done]; rfl⟩
  exact ⟨sx, ⟨sched, f, run, done, quiet⟩, sy, cy, out, (eq _).mp out⟩

#axiomsClean overlapWitness

end Example

/- With a first receiver segment no foreign program can already have an HB
edge into it. This argument follows the Tutorial05Stream no-wait client. -/
namespace OverlapRegression

private theorem intoSegment {l : Launch P} {h : History} {p : Addr} {i j : Nat}
    (target : h[j]? = some (.segment a reads writes)) (edge : DirectHB l h p i j) :
    ∃ x, h[i]? = some x ∧ x.program? = some a := by
  obtain ⟨x,y,hx,hy,lt,po|round|transfer|rel|count|m6|quiet⟩ := edge
  all_goals rw [target] at hy; cases hy
  · obtain ⟨agent,px,py⟩ := po; cases py; exact ⟨x,hx,px⟩
  · obtain ⟨_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,atEnd,_⟩ := round
    simp [target,Occurrence.event?] at atEnd
  · obtain ⟨_,_,_,bad⟩ := transfer; cases bad
  · obtain ⟨_,_,_,_,_,bad,_⟩ := rel; cases bad
  · obtain ⟨_,_,_,_,_,_,_,_,_,_,_,_,bad,_⟩ := count
    simp [target,Occurrence.event?] at bad
  · obtain ⟨_,edge⟩ := m6.round
    obtain ⟨_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,atEnd,_⟩ := edge
    simp [target,Occurrence.event?] at atEnd
  · obtain ⟨_, _, _, _, atEnd, -, -⟩ := quiet.target
    simp [target,Occurrence.event?] at atEnd

private theorem firstTileNoHB {l : Launch P} {h : History} {p : Addr} {i j : Nat}
    (target : h[j]? = some (.segment a reads writes))
    (fresh : ∀ k < j, ∀ x, h[k]? = some x → x.program? ≠ some a) :
    ¬ HB l h p i j := by
  intro hb
  have reject {k} (e : DirectHB l h p k j) : False := by
    obtain ⟨x,hx,owner⟩ := intoSegment target e
    obtain ⟨_,_,_,_,lt,_⟩ := e
    exact fresh k lt x hx owner
  cases hb with
  | single e => exact reject e
  | tail _ e => exact reject e

private abbrev cell := Example.cells
private abbrev chunk := Example.chunk
private abbrev q := Example.layout
private def w := Examples.writes
private def s := Examples.exampleState
private def a := Agent.cta q.publisher
private def b := Agent.cta q.receiver
private def l := q.launch (Examples.exampleEnv w) ((eager [] q.chunks).drop 1)
private def send : Emission := ⟨a,.access .store (cell 2) .plain,.store (.of .nat 7)⟩
private def cut0 := ((l.program a).segment 0)
private def cutB := ((l.program b).segment 0)
private def s' := w.put s (cell 2) (.of .nat 7)
private def occA := Occurrence.segment a (cut0.reads s) (cut0.writes s)
private def occB := Occurrence.segment b (cutB.reads s') (cutB.writes s')
private def afterA : Machine := ⟨s',[occA,.issued a send],[]⟩
private theorem noPending (t : Transfer) : t.pending [] = 0 := by simp [Transfer.pending]

private def cA : VeriTile.Dist.Config Nat := { (l.initial s) with
  history := [occA], pc := Function.update (l.initial s).pc a (((l.program a).next 0 s).cursor) }
private def cF : VeriTile.Dist.Config Nat := { afterA with
  pc := Function.update cA.pc a (some (.ready 1)) }
private def cB : VeriTile.Dist.Config Nat := { cF with
  mem := (chunk 0 7).apply w s', history := [occA,.issued a send,occB],
  pc := Function.update cF.pc b (((l.program b).next 0 s').cursor) }

theorem first_wait_removed :
    ∃ final, Run l (l.initial s) [.agent a,.agent a,.agent b] final ∧ DataRace l final.history := by
  refine ⟨cB, .cons (t := cA) ?_ (.cons (t := cF) ?_ (.cons (t := cB) ?_ (.nil _))), ?_⟩
  · apply step.segment (seg := cut0) (pc := 0) (mem := s) (by rfl) rfl rfl _ (by rfl)
    intro p h
    change (∃ c ∈ ([] : List Chunk), _) ∨ (∃ c ∈ ([] : List Chunk), _) at h
    simp at h
  · apply step.fire (h := send) (t := []) (k := fun _ => 1) (final := afterA) (values := [none])
    · simp [cA,Function.update]
      rfl
    · intro e he
      simp only [List.mem_singleton] at he
      subst e
      decide
    · apply FireGroup.cons (mem := s') (pending := []) (v := none)
      · intro k p m hp
        simp [send, Event.accesses] at hp
        rcases hp with ⟨rfl,rfl,rfl⟩
        exact ⟨trivial,Or.inr rfl⟩
      · intro k p m _ h
        obtain ⟨t,ht,_⟩ := h
        change 0 < t.pending [] at ht
        simp [noPending] at ht
      · rintro (⟨old,mem,_⟩ | ⟨_,old,mem,_⟩) <;> exact List.not_mem_nil mem
      · exact .store _ _ _ _
      · exact .nil _
  · apply step.segment (seg := cutB) (pc := 0) (mem := (chunk 0 7).apply w s') _ rfl rfl _ (by rfl)
    · simp [cF,cA,Function.update, show b ≠ a by decide]
      rfl
    · intro p hp
      change (∃ c ∈ [chunk 0 7], p ∈ c.payload.map Prod.fst ++ c.inputs ++ c.outputs) ∨
          (∃ c ∈ [chunk 0 7], p ∈ c.outputs) at hp
      simp [chunk, Example.chunk] at hp
      have key : p = cell 2 ∨ p = cell 4 := by tauto
      refine ⟨?_,?_⟩
      · rcases key with rfl|rfl <;> exact ⟨trivial,Or.inr rfl⟩
      · rintro ⟨t,ht,_⟩
        change 0 < t.pending [(a,.access .store (cell 2) .plain)] at ht
        simp [Transfer.pending] at ht
  · change DataRace l [occA,.issued a send,occB]
    refine ⟨1,2,_,_,cell 2,.store,.load,.plain,.plain,by decide,rfl,rfl,?_,?_,Or.inl rfl,?_,?_⟩
    · simp [Occurrence.access, send, Event.accesses]
    · change ∃ c ∈ [chunk 0 7], cell 2 ∈ c.payload.map Prod.fst ++ c.inputs ++ c.outputs
      exact ⟨chunk 0 7,by simp,by simp [chunk, Example.chunk]⟩
    · simp [Mode.AtomicFor]
    · apply firstTileNoHB (a := b) (reads := cutB.reads s') (writes := cutB.writes s') rfl
      intro i lt x h
      interval_cases i <;> cases h <;> decide

/-- #244 negative example. Removing the first chunk's wait from the overlapped
receiver leaves every premise of `overlap` in place (`Example.valid`) and fails
through an actual race, so the launch is not `Safe`. -/
theorem first_wait_unsafe : Example.layout.Valid (Examples.exampleEnv w) s ∧ ¬ Safe l s := by
  refine ⟨Example.valid, fun ⟨_, drf, _⟩ => ?_⟩
  obtain ⟨final, run, race⟩ := first_wait_removed
  exact drf _ _ run race

#axiomsClean first_wait_unsafe

end OverlapRegression

end Chunked


end
end VeriTile.Equiv.Optimization
