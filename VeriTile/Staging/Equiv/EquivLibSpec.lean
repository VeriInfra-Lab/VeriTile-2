import VeriTile.Staging.Equiv.EquivSpec
import VeriTile.Staging.Dist.ProtocolSpec
import VeriTile.Triton.DSL
import VeriTile.Meta.StatementAudit
import VeriTile.Triton.Float.ReportedAdmission

/-! V1.1 optimization contracts (#237). The five statement rows are fusion (#240),
tiling (#241), Reduction.reorder (#242), pipeline (#243) and Chunked.overlap (#244)
in this module. The user signed Reduction.reorder on 2026-12-04 (decision list bx);
the other four remain unsigned candidates for the freeze. Fusion is proved (#240);
the three remaining staged proof obligations belong to the linked implementation tickets.
The per-block operations below call the same `execR` as `GridEquiv`. Safety
accounts for read/write as well as write/write interference, and totality is
required for every legal block order. Distributed results use both inclusions
of output sets, safety on every reachable prefix and existence of a complete
run on each side. Existential completion allows other schedules to deadlock.

The two-block fusion witness uses separate temporary and output words. Both fused
orders and the two-launch execution yield the corresponding input word plus seven and preserve an adjacent cell. A two-block alias
changes the output, and a discarded load still participates in a conflict.
Tiling requires a nonempty window with each index covered once. Five real output
cells exercise two full width-two CTAs and a partial final tile.
The 3/2 boundary rejects a truncated grid.
Reduction requires a nonempty output. The identity schedule uses no rules
and two distinct three-input FP32 kernels use the reported reassociation rule, as
do two kernels whose programs each write two cells at a `pid`-dependent offset.
The ring witness visits ten items over three nonempty stages and rejects
stage modulus in an actual racing execution. Chunk overlap requires at least two
nonempty packets on distinct ranks, and deleting the first wait races at its
own payload word in three actual scheduler steps. -/

namespace VeriTile.Equiv.Optimization
open Triton Dist
noncomputable section

abbrev Memory := RegionName → Nat → MemCell
abbrev CellSet := Set (RegionName × Nat)

/-- Only memory crosses block visits. Program ids, dimensions and local state are fresh. -/
def visit (R : RoundingModel) (k : AlgKernel) (s : BlockState) {g : Grid}
    (i : GridIndex g) (m : Memory) : Option Memory :=
  (execR R k ({ s with mem := m }.withGridIndex i)).map (·.mem)

/-- The statement-footprint evaluator follows the base expression and statement
semantics, including data-dependent addresses and branches. The unsigned fusion and
tiling statements select `.triv` explicitly. -/
def FootprintModel (R : RoundingModel) : Prop :=
  (∀ {ty sh} (e : Op ty sh) t, evalOpR R e t = evalOp e t) ∧
    ∀ st t, stepStmtR R st t = stepStmt st t

theorem FootprintModel.trivial : FootprintModel .triv :=
  ⟨fun e t => evalOpR_triv e t, fun st t => stepStmtR_triv st t⟩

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
combining pass. The evaluator for memory footprints uses trivial rounding. Reading the equivalence backwards gives splitting. -/
theorem fusion (R : RoundingModel) (a b fused : AlgKernel) (g : Grid) (s : BlockState)
    (ra wa rb wb : GridIndex g → CellSet) (observe : Memory → O)
    (trivialRounding : R = .triv)
    (producerAccess : ∀ i, AccessCover a s i (ra i) (wa i))
    (consumerAccess : ∀ i, AccessCover b s i (rb i) (wb i))
    (fusedAccess : ∀ i, AccessCover fused s i (ra i ∪ rb i) (wa i ∪ wb i))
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
it to any preceding block order. -/
structure Tiling (R : RoundingModel) (kernel : Config → AlgKernel)
    (grid : Config → Grid) (s : BlockState) (out : RegionName) (n : Nat)
    (reference : Fin n → MemCell) where
  reads (c : Config) : GridIndex (grid c) → CellSet
  writes (c : Config) : GridIndex (grid c) → CellSet
  accesses : ∀ c i, AccessCover (kernel c) s i (reads c i) (writes c i)
  effect : ∀ c i, LocalEffect (visit R (kernel c) s i) (reads c i) (writes c i)
  independent : ∀ c, BlockIndependent (reads c) (writes c)
  covers : ∀ c j, ∃ i, (out, j.val) ∈ writes c i ∧
    i.toPids 0 = j.val / c.blockSize ∧
    ∀ f, visit R (kernel c) s i s.mem = some f → f out j.val = reference j

/-- #241. The `Tiling` witness supplies block independence for both configurations.
The statement-footprint evaluator uses trivial rounding. Both grids must succeed in every order and agree on all active output cells. -/
theorem tiling (R : RoundingModel) (kernel : Config → AlgKernel) (grid : Config → Grid)
    (s : BlockState) (out : RegionName) (n : Nat) (reference : Fin n → MemCell)
    (trivialRounding : R = .triv) (nonempty : 0 < n) (tiles : Tiling R kernel grid s out n reference) (c d : Config) :
    AllOrders R (kernel c) (.grid (grid c)) s ∧ AllOrders R (kernel d) (.grid (grid d)) s ∧
    GridEquiv R (kernel c) (kernel d) (.grid (grid c)) (.grid (grid d)) s
      (fun m (j : Fin n) => m out j.val) := by
  sorry

-- An importing client may supply exactly the advertised trivial-rounding premise for an arbitrary R.
example (R : RoundingModel) (a b fused : AlgKernel) (g : Grid) (s : BlockState)
    (ra wa rb wb : GridIndex g → CellSet) (observe : Memory → Nat) :=
  (show (R = .triv) → _ from fusion R a b fused g s ra wa rb wb observe)
example (R : RoundingModel) (kernel : Config → AlgKernel) (grid : Config → Grid)
    (s : BlockState) (out : RegionName) (n : Nat) (reference : Fin n → MemCell) :=
  (show (R = .triv) → _ from tiling R kernel grid s out n reference)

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
    FootprintModel .triv ∧
    (∀ i : GridIndex one, AccessCover producer s i Set.univ Set.univ) ∧
    (∀ i : GridIndex one, AccessCover consumer s i Set.univ Set.univ) ∧
    (∀ i : GridIndex one, AccessCover both s i (Set.univ ∪ Set.univ) (Set.univ ∪ Set.univ)) ∧
    (∀ i : GridIndex one, LocalEffect (visit .triv producer s i) Set.univ Set.univ) ∧
    (∀ i : GridIndex one, LocalEffect (visit .triv consumer s i) Set.univ Set.univ) ∧
    BlockIndependent (fun _ : GridIndex one => Set.univ ∪ Set.univ)
      (fun _ => Set.univ ∪ Set.univ) ∧
    (∀ (i : GridIndex one) m, visit .triv both s i m =
      (visit .triv producer s i m).bind (visit .triv consumer s i)) ∧
    ((visit .triv both s only s.mem).map fun m => (m dest 0).readAs .nat) = some (some 7) := by
  refine ⟨FootprintModel.trivial, fun _ _ => ⟨Set.subset_univ _, Set.subset_univ _⟩,
    fun _ _ => ⟨Set.subset_univ _, Set.subset_univ _⟩, fun _ _ => by simp,
    fun i => unrestricted (fun m => ⟨_, visitProducer s i m⟩),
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
  accesses := fun _ _ _ => ⟨Set.subset_univ _, Set.subset_univ _⟩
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

private theorem producerFoot (s : BlockState) (i : GridIndex grid) :
    AccessCover producer s i (laneCell "input" i) (laneCell "tmp" i) := by
  intro m
  simp [producer, save, actuallyAt, laneCell, pid, stmtFoot,
    memReads, opReads, maskReads, accessCells, MaskOpt.Active, BlockState.withGridIndex]

private theorem consumerFoot (s : BlockState) (i : GridIndex grid) :
    AccessCover consumer s i (laneCell "tmp" i) (laneCell "out" i) := by
  intro m
  simp [consumer, copy, actuallyAt, laneCell, pid, stmtFoot,
    memReads, opReads, maskReads, accessCells, MaskOpt.Active, BlockState.withGridIndex]

private theorem bothFoot (s : BlockState) (i : GridIndex grid) :
    AccessCover both s i (laneCell "input" i ∪ laneCell "tmp" i) (laneCell "tmp" i ∪ laneCell "out" i) := by
  intro m
  simp [both, save, copy, actuallyAt, laneCell, pid, stmtsFoot, stmtFoot, Foot.seq,
    memReads, opReads, maskReads, accessCells, MaskOpt.Active, stepStmt, BlockState.withGridIndex]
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
    (.triv : RoundingModel) = .triv ∧
    (∀ i, AccessCover producer s i (laneCell "input" i) (laneCell "tmp" i)) ∧
    (∀ i, AccessCover consumer s i (laneCell "tmp" i) (laneCell "out" i)) ∧
    (∀ i, AccessCover both s i (laneCell "input" i ∪ laneCell "tmp" i) (laneCell "tmp" i ∪ laneCell "out" i)) ∧
    (∀ i, LocalEffect (visit .triv producer s i) (laneCell "input" i) (laneCell "tmp" i)) ∧
    (∀ i, LocalEffect (visit .triv consumer s i) (laneCell "tmp" i) (laneCell "out" i)) ∧
    BlockIndependent (fun i => laneCell "input" i ∪ laneCell "tmp" i) (fun i => laneCell "tmp" i ∪ laneCell "out" i) ∧
    ∀ (i : GridIndex grid) m, visit .triv both s i m = (visit .triv producer s i m).bind (visit .triv consumer s i) := by
  refine ⟨rfl, producerFoot s, consumerFoot s, ?_, ?_, ?_, ?_, combined s⟩
  · simpa using bothFoot s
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
  obtain ⟨model, saveAccess, copyAccess, bothAccess, saveLocal, copyLocal, apart, combine⟩ :=
    premises s
  exact (fusion .triv producer consumer both grid s (laneCell "input") (laneCell "tmp")
    (laneCell "tmp") (laneCell "out") outputs
    model saveAccess copyAccess bothAccess saveLocal copyLocal apart combine).2.2.2 out

#axiomsClean premises
#axiomsClean readback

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
private theorem oneFoot (s : BlockState) (b j : Nat) :
    stmtFoot (emit b j) s = (∅, cells b (s.pids 0) [j]) := by
  apply Prod.ext
  · simp [emit, offset, stmtFoot, memReads, opReads, maskReads]
  · ext ⟨r,k⟩
    by_cases on : s.pids 0 = j / b
    · have loc : j / b * b + j % b = j := location rfl
      simp [emit, stmtFoot, cells, accessCells, MaskOpt.Active, maskEval, addrEval, loc, on]
      aesop
    · simp [emit, stmtFoot, cells, accessCells, MaskOpt.Active, maskEval, addrEval, on]
      rintro rfl rfl h
      exact on h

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

private theorem bodyFoot (s : BlockState) (b : Nat) (js : List Nat) :
    stmtsFoot (js.map (emit b)) s = (∅, cells b (s.pids 0) js) := by
  induction js generalizing s with
  | nil => simp [stmtsFoot, cells]
  | cons j js ih =>
    simp only [List.map_cons, stmtsFoot, oneFoot, oneStep, ih, Foot.seq, Set.empty_union]
    congr 1
    ext c
    simp [cells]
    tauto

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

private theorem run (s : BlockState) (c : Config) (i : GridIndex (grid c)) (m : Memory) :
    visit .triv (kernel c) s i m = some (paint c.blockSize (i.toPids 0) (List.range 5) m) := by
  simp [visit, kernel, execR_triv, exec, bodyStep]
  rfl

/-- Each positive tile width uses ceiling division over five cells. Every active
store addresses pid * blockSize + lane, and its mask selects the owning CTA. -/
def tiles (s : BlockState) : Tiling .triv kernel grid s out 5 ref where
  reads := fun _ _ => ∅
  writes := writes
  accesses := by
    intro c i m
    simp [kernel, bodyFoot, writes, BlockState.withGridIndex]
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
  (tiling .triv kernel grid s out 5 ref rfl (by decide) (tiles s) c d).2.2

#axiomsClean tiles
#axiomsClean readback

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
immutable operands and current accumulators (in the documented order).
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
may recur across fragments, but never alias an immutable or published word. -/
structure Layout.Valid (q : Layout) (env : Launch P) (s : DistState) : Prop where
  /-- Segment confinement includes the complete launch state, beyond the
  read/write laws of an abstract event-cell implementation. -/
  canonicalWrites : env.cells.put = DistState.putCell
  different : q.publisher.rank ≠ q.receiver.rank
  ranks : q.publisher.rank < s.numRanks ∧ q.receiver.rank < s.numRanks
  dims : q.publisher.pid.length = env.gridRank q.publisher.rank ∧
    q.receiver.pid.length = env.gridRank q.receiver.rank
  multiple : 2 ≤ q.chunks.length
  blocks : ∀ c ∈ q.chunks, c.payload ≠ [] ∧ c.outputs ≠ [] ∧ c.outputs.Nodup
  fresh : (q.chunks.flatMap (fun c => c.flag :: c.payload.map Prod.fst)).Nodup
  separate : ∀ c ∈ q.chunks, ∀ p ∈ c.outputs ++ c.inputs,
    p ∉ q.chunks.flatMap (fun d => d.flag :: d.payload.map Prod.fst)
  immutable : ∀ c ∈ q.chunks, ∀ d ∈ q.chunks, ∀ p ∈ c.outputs, p ∉ d.inputs
  outputVisible : ∀ c ∈ q.chunks, ∀ p ∈ c.outputs, ViewName.Visible (.cta q.receiver) p
  initial : ∀ c ∈ q.chunks, s.cell c.flag = .of .nat 0
  shared : ∀ c ∈ q.chunks, ∀ p ∈ c.flag :: c.payload.map Prod.fst,
    (∃ rank, p.space = .global rank) ∧
    AccessibleAt env.symm (.cta q.publisher) p ∧ AccessibleAt env.symm (.cta q.receiver) p
  localCells : ∀ c ∈ q.chunks, ∀ p ∈ c.inputs ++ c.outputs, AccessibleAt env.symm (.cta q.receiver) p

/-- #244. Moving the same deterministic chunk computations before future
acquires preserves all complete outputs in both directions. The finite launch
uses the actual release/acquire word events and the receiver reads the fired
payloads from memory. Tutorial 07/08 clients must link their front ends and
the concrete numerical fragment to this launch. -/
theorem overlap (q : Layout) (env : Launch P) (s : DistState) (h : q.Valid env s)
    (observe : (Addr → MemCell) → O) :
    let x := q.launch env (eager [] q.chunks)
    let y := q.launch env (delayed q.chunks)
    Safe x s ∧ Completes x s ∧ Safe y s ∧ Completes y s ∧ DistEquiv x y s observe := by
  sorry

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
  · decide
  · intro c hc
    simp only [layout, List.mem_cons, List.not_mem_nil, or_false] at hc
    rcases hc with rfl | rfl <;> simp [chunk]
  · decide
  · intro c hc p hp
    simp only [layout, List.mem_cons, List.not_mem_nil, or_false] at hc
    rcases hc with rfl | rfl <;> simp [chunk] at hp <;> subst p <;> decide
  · intro c hc d hd p hp
    simp only [layout, List.mem_cons, List.not_mem_nil, or_false] at hd
    rcases hd with rfl | rfl <;> simp [chunk]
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

end OverlapRegression

end Chunked


end
end VeriTile.Equiv.Optimization
