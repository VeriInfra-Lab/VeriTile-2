import VeriTile.Staging.Equiv.EquivSpec

/-! #835, user option C. Unsigned full-cell companions for the #237 signing round.
Every successful window observation keeps the tag and carrier; frames still compare whole cells. -/
open VeriTile VeriTile.Equiv VeriTile.Triton VeriTile.Dist
noncomputable section
namespace VeriTile.Equiv
variable {a b : KernelIO₁}

/-- The output window as whole cells (dtype tag and carrier). -/
def cellWindow (c : IOCase a b) (mem : RegionName → Nat → MemCell) (j : Fin a.Bout) : MemCell :=
  mem c.alloc.flat (c.alloc.addr a.out (a.write c.pid + j.val))

/-- What the signed window keeps of a cell. -/
def realView (cell : MemCell) : ℝ :=
  match cell.readAs .real with
  | some (some v) => v
  | _ => 0

/-- The signed window is a (lossy) function of the whole-cell window. -/
theorem window_eq (c : IOCase a b) (mem : RegionName → Nat → MemCell) (j : Fin a.Bout) :
    c.window mem j = realView (cellWindow c mem j) := rfl

/-- `KernelIO₁.Equiv` with whole-cell equality on the output window. -/
def CellEquiv (io₁ io₂ : KernelIO₁) (R : RoundingModel) : Prop :=
  ∀ A : FlatAlloc,
    A.Disjoint →
    A.regions = [io₁.inp, io₁.out]
      ++ (io₁.scratch.map (·.buf) ++ io₂.scratch.map (·.buf)) →
    (∀ r, r ∉ A.regions → A.extent r = 0) →
  ∀ pid : Nat,
    io₁.read pid + io₁.Bin ≤ A.extent io₁.inp →
    io₁.write pid + io₁.Bout ≤ A.extent io₁.out →
    (∀ p ∈ io₁.scratch, p.win pid + p.len ≤ A.extent p.buf) →
    (∀ p ∈ io₂.scratch, p.win pid + p.len ≤ A.extent p.buf) →
  ∀ s₀ : BlockState,
    s₀.pid = pid →
    s₀.undef = (fun _ _ => 0) →
    ∃ s₁ s₂,
      execR R (A.flattenKernel io₁.kernel.toAlgKernel) (A.flattenState s₀) = some s₁
      ∧ execR R (A.flattenKernel io₂.kernel.toAlgKernel) (A.flattenState s₀) = some s₂
      ∧ (∀ j : Fin io₁.Bout,
          s₁.mem A.flat (A.addr io₁.out (io₁.write pid + j.val))
            = s₂.mem A.flat (A.addr io₁.out (io₁.write pid + j.val)))
      ∧ (∀ r' o',
          (r' ≠ A.flat ∨
            ((∀ j : Fin io₁.Bout, o' ≠ A.addr io₁.out (io₁.write pid + j.val)) ∧
             (∀ p ∈ io₁.scratch, ∀ k : Fin p.len, o' ≠ A.addr p.buf (p.win pid + k.val)))) →
          s₁.mem r' o' = (A.flattenState s₀).mem r' o')
      ∧ (∀ r' o',
          (r' ≠ A.flat ∨
            ((∀ j : Fin io₁.Bout, o' ≠ A.addr io₁.out (io₁.write pid + j.val)) ∧
             (∀ p ∈ io₂.scratch, ∀ k : Fin p.len, o' ≠ A.addr p.buf (p.win pid + k.val)))) →
          s₂.mem r' o' = (A.flattenState s₀).mem r' o')

/-- The one-way bridge: the whole-cell relation implies the signed blind one. -/
theorem CellEquiv.toEquiv {R : RoundingModel} (h : CellEquiv a b R) : KernelIO₁.Equiv a b R := by
  intro A hd reg un pid hi ho hl hr s hp hu
  obtain ⟨s₁, s₂, h1, h2, obs, f1, f2⟩ := h A hd reg un pid hi ho hl hr s hp hu
  refine ⟨s₁, s₂, h1, h2, fun j => ?_, f1, f2⟩
  unfold BlockState.readMem
  rw [obs j]

/-- The two judgments, observing whole cells. -/
def GridSingleC (a b : KernelIO₁) (R : RoundingModel) (c : IOCase a b) : Prop :=
  GridEquiv R (c.alloc.flattenKernel a.kernel.toAlgKernel) (c.alloc.flattenKernel b.kernel.toAlgKernel)
    .single .single (c.alloc.flattenState c.initial) (cellWindow c)

/-- The canonical single segment finishes without issuing any cell-write event. -/
private def singleCellWrites : CellWrites where
  put := DistState.putCell
  read_same := DistState.cell_putCell
  read_other := fun s _ _ v h => s.cell_putCell_ne h v
  local_frame := by intro s p v a; cases a <;> rfl
  commute := fun s _ _ u v h => s.putCell_commute h u v

/-- Full-cell observation for the canonical distributed launch. -/
def DistSingleC (a b : KernelIO₁) (R : RoundingModel) (c : IOCase a b) : Prop :=
  let s := c.alloc.flattenState c.initial
  DistEquiv (singleLaunch singleCellWrites R (c.alloc.flattenKernel a.kernel.toAlgKernel) s)
    (singleLaunch singleCellWrites R (c.alloc.flattenKernel b.kernel.toAlgKernel) s)
    (singleInitial s) (fun cells => cellWindow c (rankZeroMemory cells))

private theorem reduceCell {R : RoundingModel} {test : IOCase a b → Prop}
    (agrees : ∀ c l r, c.run R a = some l → c.run R b = some r →
      (test c ↔ cellWindow c l.mem = cellWindow c r.mem)) :
    AtSingleIO a b R test ↔ CellEquiv a b R := by
  constructor
  · intro h A hd reg un pid inp out lfit rfit s atPid clean
    let c : IOCase a b := ⟨A,hd,reg,un,pid,inp,out,lfit,rfit,s,atPid,clean⟩
    obtain ⟨⟨l,hl,fl⟩,⟨r,hr,fr⟩,obs⟩ := h c
    exact ⟨l,r,hl,hr,fun j => congrFun ((agrees c l r hl hr).mp obs) j,fl,fr⟩
  · intro h c
    obtain ⟨l,r,hl,hr,obs,fl,fr⟩ := h c.alloc c.disjoint c.regions c.unused c.pid c.inputFits
      c.outputFits c.leftFits c.rightFits c.initial c.atPid c.clean
    exact ⟨⟨l,hl,fl⟩,⟨r,hr,fr⟩,(agrees c l r hl hr).mpr (funext obs)⟩

/-- Proposed #835/#237. Full-cell grid reduction on each admissible IO case. -/
theorem grid_single_io_cell (a b : KernelIO₁) (R : RoundingModel) :
    AtSingleIO a b R (GridSingleC a b R) ↔ CellEquiv a b R := by
  apply reduceCell
  intro c l r hl hr
  unfold GridSingleC GridEquiv
  simp only [ambientOutput]
  change (∀ out, (∃ f, c.run R a = some f ∧ cellWindow c f.mem = out) ↔
      ∃ f, c.run R b = some f ∧ cellWindow c f.mem = out) ↔ _
  simp only [hl,hr,Option.some.injEq,exists_eq_left']
  exact ⟨fun h => ((h _).mp rfl).symm,fun h out => by rw [h]⟩

/-- Proposed #835/#237. Full-cell reduction for a single canonical distributed actor. -/
theorem dist_single_io_cell (a b : KernelIO₁) (R : RoundingModel) :
    AtSingleIO a b R (DistSingleC a b R) ↔ CellEquiv a b R := by
  apply reduceCell
  intro c l r hl hr
  change (∀ o, _ ↔ _) ↔ _
  simp only [oneActorOutputs singleCellWrites hl,oneActorOutputs singleCellWrites hr]
  exact ⟨fun h => ((h _).mp rfl).symm, fun h o => by rw [h]⟩

/-- The signed judgments follow from the whole-cell ones. -/
theorem grid_blind_of_cell {R : RoundingModel} (h : AtSingleIO a b R (GridSingleC a b R)) :
    AtSingleIO a b R (GridSingle a b R) :=
  (grid_single_io a b R).mpr ((grid_single_io_cell a b R).mp h).toEquiv
/-- Project complete whole-cell outputs onto the signed real window for any
caller-supplied writer. Both canonical launches execute one segment, so
changing the writer preserves their successful complete observations. -/
theorem dist_blind_of_cell {R : RoundingModel} {w : CellWrites}
    (h : AtSingleIO a b R (DistSingleC a b R)) : AtSingleIO a b R (DistSingle a b R w) := by
  intro c
  obtain ⟨⟨l, hl, fl⟩, ⟨r, hr, fr⟩, cells⟩ := h c
  refine ⟨⟨l, hl, fl⟩, ⟨r, hr, fr⟩, ?_⟩
  change ∀ out, _ ↔ _ at cells ⊢
  simp only [oneActorOutputs singleCellWrites hl, oneActorOutputs singleCellWrites hr] at cells
  simp only [oneActorOutputs w hl, oneActorOutputs w hr]
  have eq := ((cells _).mp rfl).symm
  have projected : c.window l.mem = c.window r.mem := by
    funext j
    rw [window_eq, window_eq, eq]
  intro out
  rw [projected]

/-- `RulesSound` with the whole-cell conclusion. -/
def RulesSoundC (fragment : KernelIO₁ → Prop) (rules : Spec.Assumptions ComputeStmt)
    (R : RoundingModel) : Prop :=
  ∀ {a b}, fragment a → fragment b → Spec.Equiv a b rules → CellEquiv a b R

/-- Whole-cell soundness implies the signed `RulesSound`. -/
theorem RulesSoundC.toRulesSound {F : KernelIO₁ → Prop} {rules : Spec.Assumptions ComputeStmt}
    {R : RoundingModel} (sound : RulesSoundC F rules R) : RulesSound F rules R :=
  fun ha hb d => (sound ha hb d).toEquiv

/-- Proposed #835/#237. Whole-cell rule soundness on the single-block grid. -/
theorem grid_single_rules_cell {F : KernelIO₁ → Prop} {rules : Spec.Assumptions ComputeStmt}
    {R : RoundingModel} (sound : RulesSoundC F rules R) (ha : F a) (hb : F b)
    (derivation : Spec.Equiv a b rules) : AtSingleIO a b R (GridSingleC a b R) :=
  (grid_single_io_cell a b R).mpr (sound ha hb derivation)
/-- Proposed #835/#237. Whole-cell rule soundness at the canonical distributed launch. -/
theorem dist_single_rules_cell {F : KernelIO₁ → Prop} {rules : Spec.Assumptions ComputeStmt}
    {R : RoundingModel} (sound : RulesSoundC F rules R) (ha : F a) (hb : F b)
    (derivation : Spec.Equiv a b rules) : AtSingleIO a b R (DistSingleC a b R) :=
  (dist_single_io_cell a b R).mpr (sound ha hb derivation)

/-- The exact signed conclusions as corollaries of whole-cell soundness. -/
theorem signed_grid_rules_of_cell {F : KernelIO₁ → Prop} {rules : Spec.Assumptions ComputeStmt}
    {R : RoundingModel} (sound : RulesSoundC F rules R) (ha : F a) (hb : F b)
    (derivation : Spec.Equiv a b rules) : AtSingleIO a b R (GridSingle a b R) :=
  grid_blind_of_cell (grid_single_rules_cell sound ha hb derivation)
theorem signed_dist_rules_of_cell {F : KernelIO₁ → Prop} {rules : Spec.Assumptions ComputeStmt}
    {R : RoundingModel} (sound : RulesSoundC F rules R) (ha : F a) (hb : F b) (w : CellWrites)
    (derivation : Spec.Equiv a b rules) : AtSingleIO a b R (DistSingle a b R w) :=
  dist_blind_of_cell (dist_single_rules_cell sound ha hb derivation)

/-- A semantic fragment: every successful run of `io` leaves a `.real` cell holding a value
in each cell of `iface`'s output window. Expressible as (part of) the `fragment` argument of the
signed `RulesSound` without touching a signed row. -/
def RealOut (iface io : KernelIO₁) (R : RoundingModel) : Prop :=
  ∀ (A : FlatAlloc) (s₀ s' : BlockState),
    execR R (A.flattenKernel io.kernel.toAlgKernel) (A.flattenState s₀) = some s' →
    ∀ j : Fin iface.Bout, ∃ v : ℝ,
      s'.mem A.flat (A.addr iface.out (iface.write s₀.pid + j.val)) = MemCell.real v

/-- On that fragment the signed blind relation is the whole-cell relation. -/
theorem cell_of_blind {R : RoundingModel} (ha : RealOut a a R) (hb : RealOut a b R)
    (h : KernelIO₁.Equiv a b R) : CellEquiv a b R := by
  intro A hd reg un pid hi ho hl hr s hp hu
  obtain ⟨s₁, s₂, h1, h2, obs, f1, f2⟩ := h A hd reg un pid hi ho hl hr s hp hu
  refine ⟨s₁, s₂, h1, h2, fun j => ?_, f1, f2⟩
  subst hp
  obtain ⟨v, hv⟩ := ha A s s₁ h1 j
  obtain ⟨w, hw⟩ := hb A s s₂ h2 j
  have e := obs j
  simp only [BlockState.readMem, hv, hw, MemCell.readAs_real_real] at e
  rw [hv, hw, e]

theorem blind_iff_cell {R : RoundingModel} (ha : RealOut a a R) (hb : RealOut a b R) :
    KernelIO₁.Equiv a b R ↔ CellEquiv a b R :=
  ⟨cell_of_blind ha hb, CellEquiv.toEquiv⟩

/-- A `.real` cell holding `⊥` reads as 0 through the signed window, like a `.real` 0. -/
theorem real_bot_reads_zero (s : BlockState) (r : RegionName) (o : Nat)
    (h : s.mem r o = MemCell.of .real (none : WithBot ℝ)) : s.readMem r o = 0 := by
  simp [BlockState.readMem, h]

end VeriTile.Equiv
