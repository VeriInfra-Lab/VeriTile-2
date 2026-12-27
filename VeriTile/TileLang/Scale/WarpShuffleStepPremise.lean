import VeriTile.TileLang.Scale.UnifiedLaunch

/-! UNSIGNED (#2804 candidate: Option (b) per-step shuffle premise derived from the run).
**Candidate branch (`agy/2804-shuffle-exchange-b`) — waits on the owner's route; never lands
before the owner picks Option (b).**

Keeps `WarpShuffle`'s existing per-thread `.local c t` `[sites, bound]` `#warp_exchange` cells
(`WarpShuffle.bindings`, `WarpShuffle.generatedStart`, `UnifiedLaunch.rewrittenLaunchAt`) with
**zero** changes to lowering, barriers, or `Unroll`, and replaces the start-state abstract
`WarpShuffle.Faithful` premise (`DL-158`) by a **per-step premise derived from the run**
(`StepFaithfulAt` / `RunFaithful`):

- At each warp exchange `(w, i, k)` reached along a run, `evalOperand (frames j) site` and
  `evalArg (frames l) site` evaluate the site's actual source operand and argument in each lane's
  runtime `Expr.Frame` at that step of the run.
- `StepFaithfulAt` asserts that each lane `l`'s thread-local cell
  `localExchangeAddr c bound (32 * w + l) i k` read at that step holds
  `WarpShuffle.receive site.kind op ag l`.
- **Key structural finding for owner comparison with `#3024` (Option (a)):**
  - `localExchangeRegion_select` links `WarpShuffle.bindings`'s `#warp_exchange[i, k]` lookup to
    `localExchangeAddr c bound t i k` in `.local c t`.
  - `localExchangeAddr_peer_inaccessible`: no peer thread `t' ≠ t` (or other CTA) can access
    `localExchangeAddr c bound t i k`.
  - `stepFaithfulAt_forces_start_cell`: whenever no step along the run writes `#warp_exchange`
    (which holds on `WarpShuffle.generatedStart`, since the lowered body never writes
    `#warp_exchange`), `StepFaithfulAt` at step `m` is logically equivalent to requiring the
    **start state** `σ₀` to already hold `receive site.kind op ag l` in
    `localExchangeAddr c bound (32 * w + l) i k` (a prophecy/oracle start-state condition).
  - **Consequence on K27 `DC:62` (proved in `tests/lean/TileScaleWarpShuffleStepPremise.lean`):**
    - On any fixed input-independent start state (uninitialized `σS`, or zero-seeded `σX`),
      `StepFaithfulAt` is **unsatisfiable** across runtime inputs (`v = 42`, `v = -1`).
    - On a value-dependent oracle start state `σOracle v` (identical to `σZero v` outside the
      32 unwritten `.local` cells `localExchangeAddr cta1 bound l 0 0`, seeded with `v`),
      `StepFaithfulAt` **is satisfiable** for every int32 `v`, and K27 `M = 1` runs straight-line
      through `DC:62` with zero synthetic `T.sync_warp()` cuts.

**Draft DL-158 revision (candidate — NOT added to `LimitsRegister.md` until owner picks Option (b)):**
- `DL-158` (Option (b) wording): `WarpShuffle` lowers each exchange site `i` to a read of the
  unwritten thread-local cell `.local c t` `#warp_exchange[i, #warp_occurrence[i]]`. Correctness
  at each reached exchange `(w, i, k)` rests on the per-step run-derived premise `StepFaithfulAt`
  (equivalently, because `#warp_exchange` is never written, an oracle/prophecy start-state
  condition tying `σ₀`'s `#warp_exchange` cells to the 32 lanes' runtime operand evaluations along
  the run). No `T.sync_warp()` or `A5 (c)` barrier ordering is introduced, and no thread step
  populates `#warp_exchange`.

**Zero-move:** additive module; touches zero frozen definitions or statements (`FrozenDefinitions.tsv`,
`FrozenStatements.tsv`, `#2887 §4`) and leaves `WarpShuffle`, `ShuffleElect`, `CursorLoop`, and
`UnifiedLaunch` untouched. -/

namespace VeriTile.TileLang.Scale
open Lean VeriTile.Dist VeriTile.TileLang.Exec

namespace WarpShuffleStepPremise

/-! ## 1. Per-thread `.local c t` exchange cell address & isolation -/

/-- Exact thread-local cell address of `#warp_exchange[i, k]` in `WarpShuffle.bindings c t sites bound`. -/
def localExchangeAddr (c : Cta) (bound t i k : Nat) : Addr :=
  ⟨.«local» c t, ⟨"#warp_exchange"⟩, i * bound + k⟩

/-- Region bound to `WarpShuffle.exchangeName` by `WarpShuffle.bindings c t sites bound`. -/
def localExchangeRegion (c : Cta) (t sites bound : Nat) : Expr.Region :=
  ⟨⟨.«local» c t, ⟨"#warp_exchange"⟩, 0⟩, Expr.denseAxes [sites, bound], .int, Bool.false⟩

/-- `WarpShuffle.bindings c t sites bound` looks up `WarpShuffle.exchangeName` to
`localExchangeRegion c t sites bound`. -/
theorem bindings_lookup_exchange (c : Cta) (t sites bound : Nat) :
    (WarpShuffle.bindings c t sites bound).lookup WarpShuffle.exchangeName =
      some (.region (localExchangeRegion c t sites bound)) := by
  simp [WarpShuffle.bindings, localExchangeRegion]

/-- `Expr.Region.select` on `localExchangeRegion c t sites bound` at `(i, k)` lands on the exact
address `localExchangeAddr c bound t i k` with empty residual axes. -/
theorem localExchangeRegion_select (c : Cta) (t sites bound i k : Nat)
    (hi : i < sites) (hk : k < bound) :
    (localExchangeRegion c t sites bound).select [.point i, .point k] =
      .ok ⟨localExchangeAddr c bound t i k, [], .int, Bool.false⟩ := by
  unfold localExchangeRegion Expr.Region.select localExchangeAddr
  simp only [Expr.denseAxes, List.prod_cons, List.prod_nil, Nat.mul_one,
    List.length_cons, List.length_nil, beq_self_eq_true, ↓reduceIte,
    List.zip_cons_cons, List.zip_nil_right, List.forIn_cons, List.forIn_nil,
    Bind.bind, Except.bind, Pure.pure, Except.pure, Int.toNat_natCast,
    Nat.cast_nonneg, Nat.cast_lt, hi, hk, decide_true, Bool.and_self, Nat.zero_add]

/-- Every thread's `#warp_exchange` cell is strictly private to `.thread c g t`: no peer thread
(same CTA with `t' ≠ t`, or another CTA `c' ≠ c`) can access it. -/
theorem localExchangeAddr_peer_inaccessible (c c' : Cta) (g' t t' bound i k : Nat)
    (h : c' ≠ c ∨ t' ≠ t) :
    ¬ Accessible (.thread c' g' t') (localExchangeAddr c bound t i k).space := by
  simp only [localExchangeAddr, Accessible]
  intro ⟨hc, ht⟩
  rcases h with hne | hne
  · exact hne hc
  · exact hne ht

private theorem eval_nat_lit (f : Expr.Frame) (n : Nat) (hn : n < 2 ^ 31) :
    VeriTile.TileLang.Expr.eval f (.integer n) = .ok (.integer n) := by
  rw [VeriTile.TileLang.Expr.eval]
  have hlt : n < 2147483648 := by omega
  simp [hlt, Bind.bind, Except.bind, Pure.pure, Except.pure]

open private Expr.integer Expr.lookupView Expr.read Expr.narrow from VeriTile.TileLang.DSL.Expr in
/-- Evaluating `WarpShuffle.received i` (the lowered RHS `#warp_exchange[i, #warp_occurrence[i]]`) in
a frame with `localExchangeRegion` and `#warp_occurrence[i] = k` reads the exact cell
`localExchangeAddr c bound t i k`. -/
theorem localCell_eval_eq (f : Expr.Frame) (c : Cta) (t sites bound i k : Nat) (z : Int)
    (hreg : f.names.lookup WarpShuffle.exchangeName =
      some (.region (localExchangeRegion c t sites bound)))
    (hocc : VeriTile.TileLang.Expr.eval f (WarpShuffle.occurrence i) = .ok (.integer k))
    (hcell : (f.memory.cell (localExchangeAddr c bound t i k)).readAs .int = some z)
    (hi : i < sites) (hi31 : i < 2 ^ 31) (hk : k < bound) :
    VeriTile.TileLang.Expr.eval f (WarpShuffle.received i) = .ok (.integer (Int32.ofInt z).toInt) := by
  have hei := eval_nat_lit f i hi31
  have hsub : VeriTile.TileLang.Expr.subscripts f
      [.atIndex (.integer i), .atIndex (WarpShuffle.occurrence i)] =
      .ok [.point i, .point k] := by
    simp only [VeriTile.TileLang.Expr.subscripts, hei, hocc, Expr.integer,
      Bind.bind, Except.bind, Pure.pure, Except.pure]
  have hsel := localExchangeRegion_select c t sites bound i k hi hk
  rw [WarpShuffle.received, VeriTile.TileLang.Expr.eval]
  simp only [Expr.lookupView, hreg, hsub, hsel, Expr.read, List.isEmpty_nil, ↓reduceIte,
    hcell, Bool.false_eq_true, Expr.narrow, Bind.bind, Except.bind, Pure.pure, Except.pure]

/-! ## 2. Source site extraction & per-step runtime operand evaluation -/

open private isSelfCellShuffle from VeriTile.TileLang.Scale.WarpShuffle in
mutual
/-- Extract the ordered list of `WarpShuffle.Site` records from a source statement, matching
`WarpShuffle.rewrite`'s exact site numbering (`0, 1, ..., n - 1`). -/
def extractSitesS : Statement → List WarpShuffle.Site
  | .assign (.variable _) (.call c args) =>
    if WarpOps.isShuffle c || WarpShuffle.isReduce c then
      match WarpShuffle.parse c args with | .ok site => [site] | .error _ => []
    else []
  | .assign (.index n [.atIndex (.integer 0)]) (.call c args) =>
    if isSelfCellShuffle n c args || WarpShuffle.isReduce c then
      match WarpShuffle.parse c args with | .ok site => [site] | .error _ => []
    else []
  | .whileLoop (.call `T.warp_any args) body =>
    match WarpShuffle.parse `T.warp_any args with
    | .ok site => site :: extractSitesL body
    | .error _ => extractSitesL body
  | .branch _ y n => extractSitesL y ++ extractSitesL n
  | .loop _ _ _ body | .whileLoop _ body | .kernel _ _ body | .role _ body => extractSitesL body
  | _ => []

def extractSitesL : List Statement → List WarpShuffle.Site
  | [] => []
  | s :: ss => extractSitesS s ++ extractSitesL ss
end

/-- Runtime evaluation of a site's operand in a lane's `Expr.Frame` at a shuffle step:
- `.idx`, `.up`, `.down`, `.sum`: evaluates `site.operand` to an integer;
- `.any`: evaluates `site.operand` as a Boolean (`1` for `true`, `0` for `false`) or integer. -/
def evalOperand (f : Expr.Frame) (site : WarpShuffle.Site) : Except String Int :=
  match site.kind with
  | .any => do
    match ← VeriTile.TileLang.Expr.eval f site.operand with
    | .boolean b => return if b then 1 else 0
    | .integer z => return z
    | _ => throw "warp_any operand is neither boolean nor integer"
  | _ => do
    match ← VeriTile.TileLang.Expr.eval f site.operand with
    | .integer z => return z
    | _ => throw "warp exchange operand is not an integer"

/-- Runtime evaluation of a site's lane/delta argument in a lane's `Expr.Frame` at a shuffle step. -/
def evalArg (f : Expr.Frame) (site : WarpShuffle.Site) : Except String Int := do
  match ← VeriTile.TileLang.Expr.eval f site.arg with
  | .integer z => return z
  | _ => throw "warp exchange argument is not an integer"

/-! ## 3. Option (b) per-step premise (`StepFaithfulAt`, `RunFaithful`) & oracle equivalence -/

/-- **Option (b) per-step premise at one reached shuffle `(w, i, k)`:**
given the 32 lanes' runtime `Expr.Frame`s `frames : Fin 32 → Expr.Frame` at the step where warp `w`
in CTA `c` executes occurrence `k` of `site` (site index `i`), whenever every lane's operand
evaluates to `op j` and lane `l`'s argument evaluates to `ag`, lane `l`'s thread-local exchange
cell `localExchangeAddr c bound (32 * w + l) i k` in `(frames l).memory` holds
`WarpShuffle.receive site.kind op ag l`. -/
def StepFaithfulAt (c : Cta) (bound w i k : Nat) (site : WarpShuffle.Site)
    (frames : Fin 32 → Expr.Frame) : Prop :=
  ∀ (l : Fin 32) (op : Fin 32 → Int) (ag : Int),
    (∀ j : Fin 32, evalOperand (frames j) site = .ok (op j)) →
    evalArg (frames l) site = .ok ag →
    ((frames l).memory.cell (localExchangeAddr c bound (32 * w + l.val) i k)).readAs .int =
      some (WarpShuffle.receive site.kind op ag l)

/-- A recorded shuffle event along a run: which CTA `c`, warp `w`, site index `i`, occurrence `k`,
and the 32 lanes' runtime `Expr.Frame`s at that step of the run. -/
structure ShuffleStep where
  cta : Cta
  warp : Nat
  siteIdx : Nat
  occ : Nat
  frames : Fin 32 → Expr.Frame

/-- **Option (b) run-level premise:** `StepFaithfulAt` holds at every shuffle step reached along
the run's trace `steps`, with site specs `sites` extracted from the kernel body. -/
def RunFaithful (bound : Nat) (sites : List WarpShuffle.Site) (steps : List ShuffleStep) : Prop :=
  ∀ st ∈ steps, ∀ (hi : st.siteIdx < sites.length),
    StepFaithfulAt st.cta bound st.warp st.siteIdx st.occ sites[st.siteIdx] st.frames

/-- **Link to DL-158 `WarpShuffle.Faithful`:** if the abstract start-state `WarpShuffle.Faithful`
holds for functions `cell`, `operand`, `arg` that match the runtime cells and `evalOperand`/`evalArg`
at `(w, i, k)`, then `StepFaithfulAt` holds. -/
theorem stepFaithfulAt_of_faithful {sites : List WarpShuffle.Site} {c : Cta}
    {bound w i k : Nat} {frames : Fin 32 → Expr.Frame}
    {cell operand arg : Nat → Nat → Nat → Int}
    (hi : i < sites.length)
    (hf : WarpShuffle.Faithful (sites.map (·.kind)) cell operand arg)
    (hcell : ∀ l : Fin 32,
      ((frames l).memory.cell (localExchangeAddr c bound (32 * w + l.val) i k)).readAs .int =
        some (cell (32 * w + l.val) i k))
    (hop : ∀ (j : Fin 32) (z : Int),
      evalOperand (frames j) sites[i] = .ok z → z = operand (32 * w + j.val) i k)
    (hag : ∀ (l : Fin 32) (z : Int),
      evalArg (frames l) sites[i] = .ok z → z = arg (32 * w + l.val) i k) :
    StepFaithfulAt c bound w i k sites[i] frames := by
  intro l op ag hOp hAg
  have hi' : i < (sites.map (·.kind)).length := by simpa using hi
  have h1 := hf w l i k hi'
  simp only [List.getElem_map] at h1
  have hopEq : op = fun j => operand (32 * w + j.val) i k := by
    funext j
    exact hop j (op j) (hOp j)
  have hagEq : ag = arg (32 * w + l.val) i k := hag l ag hAg
  rw [hcell l, hopEq, hagEq, h1]

/-- **Broadcast specialization (`.idx` with uniform lane `src < 32`):** under `StepFaithfulAt`,
every lane `l` reads source lane `src`'s runtime operand `op ⟨src, hsrc⟩`. -/
theorem stepFaithfulAt_idx_broadcast {c : Cta} {bound w i k src : Nat}
    {site : WarpShuffle.Site} {frames : Fin 32 → Expr.Frame}
    (hkind : site.kind = .idx) (hsrc : src < 32)
    (hsf : StepFaithfulAt c bound w i k site frames)
    {op : Fin 32 → Int} (hOp : ∀ j : Fin 32, evalOperand (frames j) site = .ok (op j))
    (hAg : ∀ l : Fin 32, evalArg (frames l) site = .ok src) :
    ∀ l : Fin 32,
      ((frames l).memory.cell (localExchangeAddr c bound (32 * w + l.val) i k)).readAs .int =
        some (op ⟨src, hsrc⟩) := by
  intro l
  have h := hsf l op src hOp (hAg l)
  rw [hkind, WarpShuffle.receive_broadcast op hsrc l] at h
  exact h

/-- **Warp-sum uniformity (`.sum`):** under `StepFaithfulAt`, every lane `l` reads the exact same
integer sum of all 32 lanes' runtime operands. -/
theorem stepFaithfulAt_sum_uniform {c : Cta} {bound w i k : Nat}
    {site : WarpShuffle.Site} {frames : Fin 32 → Expr.Frame}
    (hkind : site.kind = .sum)
    (hsf : StepFaithfulAt c bound w i k site frames)
    {op : Fin 32 → Int} (hOp : ∀ j : Fin 32, evalOperand (frames j) site = .ok (op j))
    (hAg : ∀ l : Fin 32, evalArg (frames l) site = .ok 0) :
    ∀ l : Fin 32,
      ((frames l).memory.cell (localExchangeAddr c bound (32 * w + l.val) i k)).readAs .int =
        some ((List.finRange 32).map op).sum := by
  intro l
  have h := hsf l op 0 hOp (hAg l)
  rw [hkind, WarpShuffle.receive_sum] at h
  exact h

/-- **Operational read-back under `StepFaithfulAt`:** when lane `l` evaluates the lowered RHS
`WarpShuffle.received i` at occurrence `k`, it evaluates directly to
`Int32.ofInt (WarpShuffle.receive site.kind op ag l)`. -/
theorem localCell_eval_of_stepFaithful {c : Cta} {sites bound w i k : Nat}
    {site : WarpShuffle.Site} {frames : Fin 32 → Expr.Frame} (l : Fin 32)
    {op : Fin 32 → Int} {ag : Int}
    (hsf : StepFaithfulAt c bound w i k site frames)
    (hOp : ∀ j : Fin 32, evalOperand (frames j) site = .ok (op j))
    (hAg : evalArg (frames l) site = .ok ag)
    (hreg : (frames l).names.lookup WarpShuffle.exchangeName =
      some (.region (localExchangeRegion c (32 * w + l.val) sites bound)))
    (hocc : VeriTile.TileLang.Expr.eval (frames l) (WarpShuffle.occurrence i) = .ok (.integer k))
    (hi : i < sites) (hi31 : i < 2 ^ 31) (hk : k < bound) :
    VeriTile.TileLang.Expr.eval (frames l) (WarpShuffle.received i) =
      .ok (.integer (Int32.ofInt (WarpShuffle.receive site.kind op ag l)).toInt) :=
  localCell_eval_eq (frames l) c (32 * w + l.val) sites bound i k
    (WarpShuffle.receive site.kind op ag l) hreg hocc (hsf l op ag hOp hAg) hi hi31 hk

/-- **Prophecy / oracle equivalence theorem (key comparison vs Option (a)):**
because `#warp_exchange` is thread-local and never written by the lowered thread body, if the
run preserves `σ₀.cell (localExchangeAddr c bound (32 * w + l) i k)` up to the shuffle step, then
`StepFaithfulAt` at that step **forces** the start state `σ₀` itself to have been pre-seeded with
`WarpShuffle.receive site.kind op ag l` (derived from the runtime operands along the run). -/
theorem stepFaithfulAt_forces_start_cell {σ₀ : DistState} {c : Cta} {bound w i k : Nat}
    {site : WarpShuffle.Site} {frames : Fin 32 → Expr.Frame} (l : Fin 32)
    {op : Fin 32 → Int} {ag : Int}
    (hunwritten : (frames l).memory.cell (localExchangeAddr c bound (32 * w + l.val) i k) =
      σ₀.cell (localExchangeAddr c bound (32 * w + l.val) i k))
    (hsf : StepFaithfulAt c bound w i k site frames)
    (hOp : ∀ j : Fin 32, evalOperand (frames j) site = .ok (op j))
    (hAg : evalArg (frames l) site = .ok ag) :
    (σ₀.cell (localExchangeAddr c bound (32 * w + l.val) i k)).readAs .int =
      some (WarpShuffle.receive site.kind op ag l) := by
  rw [← hunwritten]
  exact hsf l op ag hOp hAg

/-- **Converse (oracle-seeded start state satisfies `StepFaithfulAt`):**
conversely, if `σ₀` seeds `localExchangeAddr c bound (32 * w + l) i k` with the runtime value
`receive site.kind op ag l` and the run leaves `#warp_exchange` unwritten, then `StepFaithfulAt`
holds at that step. -/
theorem stepFaithfulAt_of_oracle_start {σ₀ : DistState} {c : Cta} {bound w i k : Nat}
    {site : WarpShuffle.Site} {frames : Fin 32 → Expr.Frame}
    {op₀ : Fin 32 → Int} {ag₀ : Fin 32 → Int}
    (hunwritten : ∀ l : Fin 32,
      (frames l).memory.cell (localExchangeAddr c bound (32 * w + l.val) i k) =
        σ₀.cell (localExchangeAddr c bound (32 * w + l.val) i k))
    (hOp₀ : ∀ j : Fin 32, evalOperand (frames j) site = .ok (op₀ j))
    (hAg₀ : ∀ l : Fin 32, evalArg (frames l) site = .ok (ag₀ l))
    (horacle : ∀ l : Fin 32,
      (σ₀.cell (localExchangeAddr c bound (32 * w + l.val) i k)).readAs .int =
        some (WarpShuffle.receive site.kind op₀ (ag₀ l) l)) :
    StepFaithfulAt c bound w i k site frames := by
  intro l op ag hOp hAg
  have hopEq : op = op₀ := by
    funext j
    have h1 := hOp j
    rw [hOp₀ j] at h1
    exact Except.ok.inj h1 |>.symm
  have hagEq : ag = ag₀ l := by
    have h1 := hAg
    rw [hAg₀ l] at h1
    exact Except.ok.inj h1 |>.symm
  rw [hunwritten l, hopEq, hagEq, horacle l]

end WarpShuffleStepPremise
end VeriTile.TileLang.Scale
