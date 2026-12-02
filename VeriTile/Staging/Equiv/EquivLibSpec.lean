import VeriTile.Staging.Equiv.EquivSpec
import VeriTile.Staging.Dist.ProtocolSpec
import VeriTile.Triton.DSL
import VeriTile.Meta.StatementAudit
import VeriTile.Triton.Float.ReportedAdmission

/-! Unsigned V1.1 candidates (#237). The user selects the statements for the freeze.
The five statement rows are fusion (#240), tiling (#241), Reduction.reorder
(#242), pipeline (#243) and Chunked.overlap (#244) in this module. The four
staged proof obligations belong to the linked implementation tickets.
The per-block operations below call the same `execR` as `GridEquiv`. Safety
accounts for read/write as well as write/write interference, and totality is
required for every legal block order. Distributed results use both inclusions
of output sets, safety on every reachable prefix and existence of a complete
run on each side. Existential completion allows other schedules to deadlock.

The two-block fusion witness checks disjoint column footprints, a real producer/consumer
handoff in both legal orders, and preservation of an adjacent cell. A two-block alias
changes the output, and a discarded load still participates in a conflict.
Tiling requires a nonempty window with each index covered once. Two real output
cells exercise changes in the number of CTAs and partial final tiles.
The 3/2 boundary rejects a truncated grid.
Reduction requires a nonempty output. The identity schedule uses no rules
and two distinct three-input FP32 kernels use the reported reassociation rule.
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
semantics. A different rounding model may reuse it only with this evidence,
including data-dependent addressing and branches. -/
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

/-- #240. Elementwise→reduction is covered when all reduction operands come
from the producer tile owned by this block. A reduction across producer blocks
requires a different partition or a separate combining pass. Cross-block
independence is supplied by `apart`. Reading the equivalence backwards gives splitting. -/
theorem fusion (R : RoundingModel) (a b fused : AlgKernel) (g : Grid) (s : BlockState)
    (ra wa rb wb : GridIndex g → CellSet) (observe : Memory → O)
    (model : FootprintModel R)
    (producerAccess : ∀ i, AccessCover a s i (ra i) (wa i))
    (consumerAccess : ∀ i, AccessCover b s i (rb i) (wb i))
    (fusedAccess : ∀ i, AccessCover fused s i (ra i ∪ rb i) (wa i ∪ wb i))
    (producer : ∀ i, LocalEffect (visit R a s i) (ra i) (wa i))
    (consumer : ∀ i, LocalEffect (visit R b s i) (rb i) (wb i))
    (onlyIntermediate : ∀ i, rb i ⊆ wa i)
    (apart : BlockIndependent (fun i => ra i ∪ rb i) (fun i => wa i ∪ wb i))
    (combine : ∀ (i : GridIndex g) m, visit R fused s i m =
      (visit R a s i m).bind (visit R b s i)) :
    AllOrders R a (.grid g) s ∧ (∀ m, AllOrders R b (.grid g) { s with mem := m }) ∧
    AllOrders R fused (.grid g) s ∧
    ∀ out, TwoPassOutput R a b g s observe out ↔ GridOutput R fused (.grid g) s observe out := by
  sorry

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
  model : FootprintModel R
  accesses : ∀ c i, AccessCover (kernel c) s i (reads c i) (writes c i)
  effect : ∀ c i, LocalEffect (visit R (kernel c) s i) (reads c i) (writes c i)
  independent : ∀ c, BlockIndependent (reads c) (writes c)
  covers : ∀ c j, ∃ i, (out, j.val) ∈ writes c i ∧
    i.toPids 0 = j.val / c.blockSize ∧
    ∀ f, visit R (kernel c) s i s.mem = some f → f out j.val = reference j

/-- #241. The `Tiling` witness supplies block independence for both configurations.
Both grids must succeed in every order and agree on all active output cells. -/
theorem tiling (R : RoundingModel) (kernel : Config → AlgKernel) (grid : Config → Grid)
    (s : BlockState) (out : RegionName) (n : Nat) (reference : Fin n → MemCell)
    (nonempty : 0 < n) (tiles : Tiling R kernel grid s out n reference) (c d : Config) :
    AllOrders R (kernel c) (.grid (grid c)) s ∧ AllOrders R (kernel d) (.grid (grid d)) s ∧
    GridEquiv R (kernel c) (kernel d) (.grid (grid c)) (.grid (grid d)) s
      (fun m (j : Fin n) => m out j.val) := by
  sorry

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
    (∀ _ : GridIndex one, (Set.univ : CellSet) ⊆ Set.univ) ∧
    BlockIndependent (fun _ : GridIndex one => Set.univ ∪ Set.univ)
      (fun _ => Set.univ ∪ Set.univ) ∧
    (∀ (i : GridIndex one) m, visit .triv both s i m =
      (visit .triv producer s i m).bind (visit .triv consumer s i)) ∧
    ((visit .triv both s only s.mem).map fun m => (m dest 0).readAs .nat) = some (some 7) := by
  refine ⟨FootprintModel.trivial, fun _ _ => ⟨Set.subset_univ _, Set.subset_univ _⟩,
    fun _ _ => ⟨Set.subset_univ _, Set.subset_univ _⟩, fun _ _ => by simp,
    fun i => unrestricted (fun m => ⟨_, visitProducer s i m⟩),
    fun i => unrestricted (visitConsumer s i), fun _ => Set.Subset.rfl, independentOne _ _, ?_, ?_⟩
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
  model := FootprintModel.trivial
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
private def column (i : GridIndex grid) : CellSet := {c | c.2 = pid i}
private def actuallyAt (r : RegionName) : MemAccess .nat [] := .region r (.programId 0)
private def save : Stmt := .store .nat [] (actuallyAt "tmp") (.programId 0) .none
private def copy : Stmt := .store .nat [] (actuallyAt "out") (.load .nat (actuallyAt "tmp") .none) .none
private def producer : AlgKernel := ⟨[], ["tmp"], [save]⟩
private def consumer : AlgKernel := ⟨["tmp"], ["out"], [copy]⟩
private def both : AlgKernel := ⟨[], ["tmp", "out"], [save, copy]⟩

private theorem disjointColumns : BlockIndependent column column := by
  intro i j ne
  apply Set.disjoint_left.mpr
  intro p pi pj
  have eq : pid i = pid j := pi.symm.trans (pj.elim id id)
  apply ne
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
    AccessCover producer s i (column i) (column i) := by
  intro m
  simp [producer, save, actuallyAt, column, pid, stmtFoot,
    memReads, opReads, maskReads, accessCells, MaskOpt.Active, BlockState.withGridIndex]

private theorem consumerFoot (s : BlockState) (i : GridIndex grid) :
    AccessCover consumer s i (column i) (column i) := by
  intro m
  simp [consumer, copy, actuallyAt, column, pid, stmtFoot,
    memReads, opReads, maskReads, accessCells, MaskOpt.Active, BlockState.withGridIndex]

private theorem bothFoot (s : BlockState) (i : GridIndex grid) :
    AccessCover both s i (column i) (column i) := by
  intro m
  simp [both, save, copy, actuallyAt, column, pid, stmtsFoot, stmtFoot, Foot.seq,
    memReads, opReads, maskReads, accessCells, MaskOpt.Active, stepStmt, BlockState.withGridIndex]
  intro z hz
  simp only [Set.mem_insert_iff, Set.mem_singleton_iff] at hz
  rcases hz with rfl | rfl <;> rfl

private def store (m : Memory) (r : RegionName) (p v : Nat) : Memory := fun k j =>
  if k = r ∧ j = p then .of .nat v else m k j

private theorem saveExec (s : BlockState) (i : GridIndex grid) (m : Memory) :
    visit .triv producer s i m = some (store m "tmp" (pid i) (pid i)) := by
  simp [visit, producer, save, actuallyAt, pid, execR_triv, exec, stepStmts, stepStmt,
    BlockState.withGridIndex, BlockState.writeMemTyped]
  rfl

private def loaded (m : Memory) (p : Nat) : Nat :=
  match (m "tmp" p).readAs .nat with
  | some v => v
  | none => BlockState.defaultCarrier .nat

private theorem copyExec (s : BlockState) (i : GridIndex grid) (m : Memory) :
    visit .triv consumer s i m = some (store m "out" (pid i) (loaded m (pid i))) := by
  simp [visit, consumer, copy, actuallyAt, loaded, pid, execR_triv, exec, stepStmts, stepStmt,
    BlockState.withGridIndex, BlockState.writeMemTyped]
  rfl

private theorem combined (s : BlockState) (i : GridIndex grid) (m : Memory) :
    visit .triv both s i m = (visit .triv producer s i m).bind (visit .triv consumer s i) := by
  simp [visit, both, producer, consumer, copy, save, actuallyAt, execR_triv, exec, stepStmts,
    stepStmt, BlockState.withGridIndex, BlockState.withPids, BlockState.withNumPids,
    BlockState.writeMemTyped, BlockState.readMemValue, BlockState.readMemTyped]

private theorem storeEffect (i : GridIndex grid) (r : RegionName) (value : Memory → Nat)
    (stable : ∀ m n, (∀ c ∈ column i, m c.1 c.2 = n c.1 c.2) → value m = value n) :
    LocalEffect (fun m => some (store m r (pid i) (value m))) (column i) (column i) := by
  constructor
  · intro m
    refine ⟨_,rfl,?_⟩
    intro c outside
    have off : c.2 ≠ pid i := outside
    simp [store, off]
  · intro m n f t hf ht agree c hc
    cases hf
    cases ht
    simp only [store, stable m n agree]
    split
    · rfl
    · exact agree c hc

/-- The two CTAs have disjoint physical columns and each consumer reads
the intermediate written by its own producer. All premises hold together
for any initial memory, including the two local effect and frame laws. -/
theorem premises (s : BlockState) :
    FootprintModel .triv ∧
    (∀ i, AccessCover producer s i (column i) (column i)) ∧
    (∀ i, AccessCover consumer s i (column i) (column i)) ∧
    (∀ i, AccessCover both s i (column i ∪ column i) (column i ∪ column i)) ∧
    (∀ i, LocalEffect (visit .triv producer s i) (column i) (column i)) ∧
    (∀ i, LocalEffect (visit .triv consumer s i) (column i) (column i)) ∧
    (∀ i, column i ⊆ column i) ∧
    BlockIndependent (fun i => column i ∪ column i) (fun i => column i ∪ column i) ∧
    ∀ (i : GridIndex grid) m, visit .triv both s i m = (visit .triv producer s i m).bind (visit .triv consumer s i) := by
  refine ⟨FootprintModel.trivial, producerFoot s, consumerFoot s, ?_, ?_, ?_,
    fun _ => Set.Subset.rfl, ?_, combined s⟩
  · simpa using bothFoot s
  · intro i
    simpa only [funext (saveExec s i)] using
      storeEffect i "tmp" (fun _ => pid i) (fun _ _ _ => rfl)
  · intro i
    rw [funext (copyExec s i)]
    apply storeEffect
    intro m n h
    unfold loaded
    rw [h ("tmp",pid i) rfl]
  · simpa using disjointColumns

private def idx (n : Fin 2) : GridIndex grid := fun a =>
  ⟨n.val, by
    have z : a.val = 0 := by have := a.isLt; change a.val < 1 at this; omega
    simp [Grid.dim, grid, n.isLt]⟩

private theorem bothExec (s : BlockState) (i : GridIndex grid) (m : Memory) :
    visit .triv both s i m =
      some (store (store m "tmp" (pid i) (pid i)) "out" (pid i) (pid i)) := by
  rw [combined, saveExec]
  simp only [Option.bind_some]
  rw [copyExec]
  simp [loaded, store]

private def outputs (m : Memory) := (m "out" 0, m "out" 1, m "out" 2)

/-- Both legal CTA orders copy the intermediate values 0 and 1. The third
output cell retains its initial contents in both executions. -/
theorem readback (s : BlockState) (m : Memory) :
    let expected := some (MemCell.of .nat 0, MemCell.of .nat 1, m "out" 2)
    (((visit .triv both s (idx 0) m).bind (visit .triv both s (idx 1))).map outputs = expected) ∧
    (((visit .triv both s (idx 1) m).bind (visit .triv both s (idx 0))).map outputs = expected) := by
  simp only [bothExec s, Option.bind_some, Option.map_some]
  constructor <;> rfl

/-- Apply the draft fusion contract at every initial state and observable output. -/
example (s : BlockState) (out : MemCell × MemCell × MemCell) :
    TwoPassOutput .triv producer consumer grid s outputs out ↔
      GridOutput .triv both (.grid grid) s outputs out := by
  obtain ⟨model, saveAccess, copyAccess, bothAccess, saveLocal, copyLocal, handoff, apart, combine⟩ :=
    premises s
  exact (fusion .triv producer consumer both grid s column column column column outputs
    model saveAccess copyAccess bothAccess saveLocal copyLocal handoff apart combine).2.2.2 out

#axiomsClean premises
#axiomsClean readback

end FusionPair

namespace TwoCellTiling

private def out : RegionName := "out"
private def store (offset value : Op .nat []) : Stmt :=
  .store .nat [] (.region out offset) value .none
private def small : AlgKernel :=
  ⟨[], [out], [store (.programId 0) (.add .nat .nil (.programId 0) (.constNat 7))]⟩
private def wide : AlgKernel :=
  ⟨[], [out], [store (.constNat 0) (.constNat 7), store (.constNat 1) (.constNat 8)]⟩
private def grid1d (n : Nat) : Grid := ⟨[n]⟩
private def idx {n : Nat} (v : Fin n) : GridIndex (grid1d n) := fun ax =>
  ⟨v, by have z : ax.val = 0 := by have := ax.isLt; change ax.val < 1 at this; omega
         simp [Grid.dim, grid1d, v.isLt]⟩
private theorem pid_idx {n} (v : Fin n) : (idx v).toPids 0 = v := rfl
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
private theorem unique_one (i j : GridIndex (grid1d 1)) : i = j := by
  apply pid_eq
  have a := (i ⟨0, by decide⟩).isLt
  have b := (j ⟨0, by decide⟩).isLt
  change (i ⟨0, by decide⟩).val = (j ⟨0, by decide⟩).val
  change _ < 1 at a b
  omega
private def kernel (c : Config) := if c.blockSize = 1 then small else wide
private def grid (c : Config) := grid1d (if c.blockSize = 1 then 2 else 1)
private def single (a : Nat) : CellSet := {(out, a)}
private def pair : CellSet := {(out, 0),(out, 1)}
private def wr (c : Config) (i : GridIndex (grid c)) : CellSet :=
  if c.blockSize = 1 then single (i.toPids 0) else pair
private def ref (j : Fin 2) : MemCell := .of .nat (j.val+7)

private theorem footSmall (s : BlockState) (i : GridIndex g) :
    AccessCover small s i ∅ (single (i.toPids 0)) := by
  intro m
  constructor <;> simp [small, store, stmtFoot, accessCells,
    MaskOpt.Active, memReads, opReads, maskReads, BlockState.withGridIndex, single]
private theorem footWide (s : BlockState) (i : GridIndex g) : AccessCover wide s i ∅ pair := by
  intro m
  constructor <;> simp [wide, store, stmtsFoot, stmtFoot, Foot.seq, accessCells,
    MaskOpt.Active, memReads, opReads, maskReads, stepStmt, pair, Set.subset_def]
private def put (m : Memory) (n v : Nat) : Memory := fun r k =>
  if r = out ∧ k = n then .of .nat v else m r k
private theorem execSmall (s : BlockState) (i : GridIndex g) (m : Memory) :
    visit .triv small s i m = some (put m (i.toPids 0) (i.toPids 0 + 7)) := by
  simp [visit, small, store, execR_triv, exec, stepStmts, stepStmt]
  rfl
private theorem execWide (s : BlockState) (i : GridIndex g) (m : Memory) :
    visit .triv wide s i m = some (put (put m 0 7) 1 8) := by
  simp [visit, wide, store, execR_triv, exec, stepStmts, stepStmt]
  rfl
private theorem effectSmall (s : BlockState) (i : GridIndex g) :
    LocalEffect (visit .triv small s i) ∅ (single (i.toPids 0)) := by
  constructor
  · intro m
    refine ⟨_, execSmall s i m, ?_⟩
    rintro ⟨r, k⟩ outside
    have off : ¬ (r = out ∧ k = i.toPids 0) := by simpa [single] using outside
    simp [put, off]
  · intro m n f t hf ht _ c hc
    rw [execSmall] at hf ht
    cases hf
    cases ht
    have eq : c = (out, i.toPids 0) := hc
    subst c
    simp [put]
private theorem effectWide (s : BlockState) (i : GridIndex g) :
    LocalEffect (visit .triv wide s i) ∅ pair := by
  constructor
  · intro m
    refine ⟨_, execWide s i m, ?_⟩
    rintro ⟨r, k⟩ outside
    have h₀ : ¬ (r = out ∧ k = 0) := by
      rintro ⟨rfl, rfl⟩
      exact outside (by simp [pair])
    have h₁ : ¬ (r = out ∧ k = 1) := by
      rintro ⟨rfl, rfl⟩
      exact outside (by simp [pair])
    simp [put, h₀, h₁]
  · intro m n f t hf ht _ c hc
    rw [execWide] at hf ht
    cases hf
    cases ht
    rcases (show c = (out, 0) ∨ c = (out, 1) by simpa [pair] using hc) with rfl|rfl <;> simp [put]

private theorem separate (c : Config) :
    BlockIndependent (fun _ : GridIndex (grid c) => ∅) (wr c) := by
  intro i j ne
  by_cases h : c.blockSize = 1
  · have diff : i.toPids 0 ≠ j.toPids 0 := by
      intro eq
      exact ne (pid_eq eq)
    simp [wr, h, single, diff]
  · exfalso
    apply ne
    have one : (grid c) = grid1d 1 := by simp [grid, h]
    generalize grid c = g at one i j ⊢
    subst g
    exact unique_one i j

private theorem cover (s : BlockState) (c : Config) (j : Fin 2) :
    ∃ i : GridIndex (grid c), (out, j.val) ∈ wr c i ∧
      i.toPids 0 = j.val / c.blockSize ∧
      ∀ f, visit .triv (kernel c) s i s.mem = some f → f out j.val = ref j := by
  by_cases h : c.blockSize = 1
  · have size : j.val < (if c.blockSize = 1 then 2 else 1) := by simpa only [h, if_true] using j.isLt
    let i : GridIndex (grid c) := idx ⟨j.val, size⟩
    have atJ : i.toPids 0 = j.val := rfl
    refine ⟨i, by simp [wr, h, single, atJ], by simp [h, atJ], ?_⟩
    intro f hf
    simp only [kernel, h, if_true, execSmall] at hf
    cases hf
    simp [atJ, put, ref]
  · let i : GridIndex (grid c) := idx ⟨0, by simp [h]⟩
    have z : i.toPids 0 = 0 := rfl
    have lt : j.val < c.blockSize := by have := j.isLt; have := c.block_pos; omega
    have two : j.val = 0 ∨ j.val = 1 := by have := j.isLt; omega
    refine ⟨i, ?_, by rw [z, Nat.div_eq_of_lt lt], ?_⟩
    · rcases two with eq|eq <;> simp [wr, h, pair, eq]
    · intro f hf
      simp only [kernel, h, if_false, execWide] at hf
      cases hf
      rcases two with eq|eq <;> simp [put, ref, eq]

/-- The same two physical cells are covered by two one-element CTAs or by
one wider CTA. The final tile may be partial for every block size above two. -/
def tiles (s : BlockState) : Tiling .triv kernel grid s out 2 ref where
  reads := fun _ _ => ∅
  writes := wr
  model := FootprintModel.trivial
  accesses := by
    intro c i
    by_cases h : c.blockSize = 1
    · simpa [kernel, wr, h] using footSmall s i
    · simpa [kernel, wr, h] using footWide s i
  effect := by
    intro c i
    by_cases h : c.blockSize = 1
    · simpa [kernel, wr, h] using effectSmall s i
    · simpa [kernel, wr, h] using effectWide s i
  independent := separate
  covers := cover s

private def cfg (b : Nat) (p : 0 < b) : Config := ⟨b, 1, 1, p, by decide, by decide⟩

/-- Read both values back from two one-element CTAs and one partial
three-element CTA. An adjacent physical cell keeps its original contents. -/
theorem readback (s : BlockState) (m : Memory) :
    let read := fun f : Memory => (f out 0, f out 1, f out 2)
    let expected := some (MemCell.of .nat 7, MemCell.of .nat 8, m out 2)
    let narrow := kernel (cfg 1 (by decide))
    let wideKernel := kernel (cfg 3 (by decide))
    (((visit .triv narrow s (idx (0 : Fin 2)) m).bind
      (visit .triv narrow s (idx (1 : Fin 2)))).map read = expected) ∧
    ((visit .triv wideKernel s (idx (0 : Fin 1)) m).map read = expected) := by
  dsimp only
  change (((visit .triv small s _ m).bind (visit .triv small s _)).map _ = _) ∧
    ((visit .triv wide s _ m).map _ = _)
  simp only [execSmall s, execWide s, Option.bind_some, Option.map_some]
  constructor <;> rfl

example (s : BlockState) (c d : Config) :
    GridEquiv .triv (kernel c) (kernel d) (.grid (grid c)) (.grid (grid d)) s
      (fun m (j : Fin 2) => m out j.val) :=
  (tiling .triv kernel grid s out 2 ref (by decide) (tiles s) c d).2.2

#axiomsClean tiles
#axiomsClean readback

end TwoCellTiling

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
  refine ⟨by decide, by decide, launch_sound _ _ ?_, launch_realizes _ _,
    RingQueue.threeStage_accessible _, fun _ => ⟨rfl, rfl⟩, RingQueue.threeStage_reuse,
    RingQueue.threeStage_bits, ?_⟩
  · intro a c active hc
    simp only [RingQueue.body] at active
    split at active <;> rename_i h
    · subst a; cases hc; rfl
    · split at active
      · rename_i he; subst a; cases hc; rfl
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
  obtain ⟨x,y,hx,hy,lt,po|round|transfer|rel|count⟩ := edge
  all_goals rw [target] at hy; cases hy
  · obtain ⟨agent,px,py⟩ := po; cases py; exact ⟨x,hx,px⟩
  · obtain ⟨_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,atEnd,_⟩ := round
    simp [target,Occurrence.event?] at atEnd
  · obtain ⟨_,_,_,bad⟩ := transfer; cases bad
  · obtain ⟨_,_,_,_,_,bad,_⟩ := rel; cases bad
  · obtain ⟨_,_,_,_,_,_,_,_,_,_,_,bad,_⟩ := count
    simp [target,Occurrence.event?] at bad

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
      · rintro ⟨old,mem,_⟩
        exact List.not_mem_nil mem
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
