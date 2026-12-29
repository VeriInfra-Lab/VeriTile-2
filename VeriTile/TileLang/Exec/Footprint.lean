import VeriTile.TileLang.Exec.Bridge
import VeriTile.Dist.Slice
import VeriTile.TileLang.ParallelGrouped

/-! Step 2.3 of the 2.0 b design (#2580, #2596): expression footprints and the
S3 segment of a comm-free TileLang statement list, `Segment.ofTileStmts`.

UNSIGNED. New definitions and theorems only; no signed text changes.

The footprints follow the run. They depend on the state the code starts in, as
`Segment.ofStmts` does for upstream statements. A scalar statement reads the
cells its index expressions and right-hand side load and writes the cell it
stores to. A tile-operator call has its A5 contract's footprints. Loops and
branches take the union along the iterations and the arm the run takes. Counter
`while` loops use the same shape, bound and post-step checks as `runCounter` (#2637).

The segment runs as the CTA or one of its threads. The latter sees its own
local cells. Both use the same scoped-expression and tile-contract proofs. -/

namespace VeriTile.TileLang.Exec
open Lean Elab Tactic Meta in
/-- Unfold a private definition of another module in the target. Proofs here need the
bodies of private helpers of `Expr.lean`; their names clash with exported names. -/
elab "unfold_private " m:ident n:ident : tactic => do
  let c := Name.mkNum (`_private ++ m.getId) 0 ++ n.getId
  unless (← getEnv).contains c do throwError "unknown private constant {c}"
  liftMetaTactic fun g => do return [← unfoldTarget g c]
end VeriTile.TileLang.Exec

namespace VeriTile.TileLang.Expr
open Lean VeriTile.Dist
open private lookupView read assign from VeriTile.TileLang.DSL.Expr

/-- UNSIGNED (#2596). The cell that `n[coords]` selects in `f`, if it resolves. -/
def indexCell (f : Frame) (n : Name) (coords : List Index) : Set Addr :=
  match (do let view ← lookupView f n; view.select (← subscripts f coords)) with
  | .ok d => {d.base}
  | .error _ => ∅

mutual
/-- UNSIGNED (#2596). The cells an expression may load in `f`. Every subexpression is
counted, also an arm that `eval` skips: expressions have no effect, so this is sound. -/
def evalReads (f : Frame) : Value → Set Addr
  | .index n coords => indexReads f coords ∪ indexCell f n coords
  | .neg x => evalReads f x
  | .not x => evalReads f x
  | .binary _ x y => evalReads f x ∪ evalReads f y
  | .conditional a b c => evalReads f a ∪ evalReads f b ∪ evalReads f c
  | .call _ args => argReads f args
  | _ => ∅

/-- UNSIGNED (#2596). The cells the arguments of a call may load. -/
def argReads (f : Frame) : List Argument → Set Addr
  | [] => ∅
  | .pos v :: as => evalReads f v ∪ argReads f as
  | .keyword _ v :: as => evalReads f v ∪ argReads f as

/-- UNSIGNED (#2596). The cells the subscripts of an index may load. -/
def indexReads (f : Frame) : List Index → Set Addr
  | [] => ∅
  | .atIndex x :: xs => evalReads f x ∪ indexReads f xs
  | .slice lo hi :: xs => optReads f lo ∪ optReads f hi ∪ indexReads f xs

/-- UNSIGNED (#2596). -/
def optReads (f : Frame) : Option Value → Set Addr
  | none => ∅
  | some x => evalReads f x
end

/-- UNSIGNED (#2596). The read footprint of one expression statement in `f`. -/
def stepReads (f : Frame) : Statement → Set Addr
  | .assign (.index _ coords) x => evalReads f x ∪ indexReads f coords
  -- the components of a tuple assignment (#2804 P7), as call arguments are counted
  | .assign (.unpack _) (.tuple xs) => argReads f (xs.map .pos)
  | .assign _ x => evalReads f x
  | .update (.index n coords) _ x => evalReads f x ∪ evalReads f (.index n coords)
  | .update _ _ x => evalReads f x
  | _ => ∅

/-- UNSIGNED (#2596). The write footprint of one expression statement in `f`. -/
def stepWrites (f : Frame) : Statement → Set Addr
  | .assign (.index n coords) _ => indexCell f n coords
  | .update (.index n coords) _ _ => indexCell f n coords
  | _ => ∅

/-! ## Expressions read only their footprint -/

private theorem agree_mono {S T : Set Addr} {σ₁ σ₂ : DistState} (h : S ⊆ T)
    (ht : DistState.AgreesOn T σ₁ σ₂) : DistState.AgreesOn S σ₁ σ₂ :=
  fun p hp => ht p (h hp)

private theorem agree_sub {S T : Set Addr} {σ₁ σ₂ : DistState}
    (ht : DistState.AgreesOn T σ₁ σ₂) (h : ∀ p, p ∈ S → p ∈ T) : DistState.AgreesOn S σ₁ σ₂ :=
  fun p hp => ht p (h p hp)

private theorem read_congr (f : Frame) (σ : DistState) (r : Region)
    (h : σ.cell r.base = f.memory.cell r.base) :
    read (f := { f with memory := σ }) (r := r) = read (f := f) (r := r) := by
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.read
  simp only [h]
  rfl

private theorem lookupView_congr (f : Frame) (σ : DistState) (n : Name) :
    lookupView { f with memory := σ } n = lookupView f n := rfl

/-- Subscripts read only their footprint, given the property for the values inside. -/
private theorem subscripts_congr_of (f : Frame) (σ : DistState) : ∀ (coords : List Index),
    (∀ x : Value, sizeOf x < sizeOf coords → DistState.AgreesOn (evalReads f x) f.memory σ →
      eval { f with memory := σ } x = eval f x ∧ evalReads { f with memory := σ } x = evalReads f x) →
    DistState.AgreesOn (indexReads f coords) f.memory σ →
    subscripts { f with memory := σ } coords = subscripts f coords ∧
      indexReads { f with memory := σ } coords = indexReads f coords
  | [], _, _ => by simp [subscripts, indexReads]
  | .atIndex x :: xs, ih, h => by
    have hx := ih x (by simp; omega) (agree_mono (fun p hp => by simp [indexReads, hp]) h)
    have hxs := subscripts_congr_of f σ xs (fun y hy => ih y (by simp; omega))
      (agree_mono (fun p hp => by simp [indexReads, hp]) h)
    refine ⟨?_, ?_⟩
    · simp only [subscripts, hx.1, hxs.1]
    · simp only [indexReads, hx.2, hxs.2]
  | .slice lo hi :: xs, ih, h => by
    have hxs := subscripts_congr_of f σ xs (fun y hy => ih y (by simp; omega))
      (agree_mono (fun p hp => by simp [indexReads, hp]) h)
    have hopt : ∀ o : Option Value, sizeOf o < sizeOf (Index.slice lo hi :: xs) →
        DistState.AgreesOn (optReads f o) f.memory σ →
        (o.map (eval { f with memory := σ })) = o.map (eval f) ∧
          optReads { f with memory := σ } o = optReads f o := by
      intro o ho hag
      cases o with
      | none => simp [optReads]
      | some x =>
        have := ih x (by simp at ho ⊢; omega) hag
        simp [optReads, this.1, this.2]
    have hlo := hopt lo (by cases lo <;> simp <;> omega)
      (agree_mono (fun p hp => by simp [indexReads, hp]) h)
    have hhi := hopt hi (by cases hi <;> simp <;> omega)
      (agree_mono (fun p hp => by simp [indexReads, hp]) h)
    refine ⟨?_, ?_⟩
    · cases lo <;> cases hi <;> simp_all [subscripts]
    · simp only [indexReads, hlo.2, hhi.2, hxs.2]

private theorem argReads_congr_of (f : Frame) (σ : DistState) : ∀ (args : List Argument),
    (∀ x : Value, sizeOf x < sizeOf args → DistState.AgreesOn (evalReads f x) f.memory σ →
      evalReads { f with memory := σ } x = evalReads f x) →
    DistState.AgreesOn (argReads f args) f.memory σ →
    argReads { f with memory := σ } args = argReads f args
  | [], _, _ => by simp [argReads]
  | .pos x :: as, ih, h => by
    simp only [argReads]
    rw [ih x (by simp; omega) (agree_mono (fun p hp => by simp [argReads, hp]) h),
      argReads_congr_of f σ as (fun y hy => ih y (by simp; omega))
        (agree_mono (fun p hp => by simp [argReads, hp]) h)]
  | .keyword k x :: as, ih, h => by
    simp only [argReads]
    rw [ih x (by simp; omega) (agree_mono (fun p hp => by simp [argReads, hp]) h),
      argReads_congr_of f σ as (fun y hy => ih y (by simp; omega))
        (agree_mono (fun p hp => by simp [argReads, hp]) h)]

private theorem index_eval_congr (f : Frame) (σ : DistState) (m : Name) (coords : List Index)
    (hc : subscripts { f with memory := σ } coords = subscripts f coords)
    (h : DistState.AgreesOn (indexCell f m coords) f.memory σ) :
    (do
      let view ← lookupView { f with memory := σ } m
      let subs ← subscripts { f with memory := σ } coords
      let d ← view.select subs
      read (f := { f with memory := σ }) (r := d)) =
    (do
      let view ← lookupView f m
      let subs ← subscripts f coords
      let d ← view.select subs
      read (f := f) (r := d)) := by
  rw [lookupView_congr, hc]
  cases hv : lookupView f m with
  | error e => rfl
  | ok view =>
    cases hs : subscripts f coords with
    | error e => rfl
    | ok subs =>
      cases hd : view.select subs with
      | error e => simp only [bind, Except.bind, hd]
      | ok d =>
        simp only [bind, Except.bind, hd]
        refine read_congr f σ d (h d.base ?_).symm
        simp only [indexCell, hv, hs, hd, bind, Except.bind]
        rfl

/-- UNSIGNED (#2596). An expression evaluates alike, and has the same footprint, in two
states that agree on its read footprint. -/
theorem eval_congr (f : Frame) (σ : DistState) (v : Value)
    (h : DistState.AgreesOn (evalReads f v) f.memory σ) :
    eval { f with memory := σ } v = eval f v ∧ evalReads { f with memory := σ } v = evalReads f v := by
  induction hn : sizeOf v using Nat.strong_induction_on generalizing v with
  | _ n ih =>
  have ih' : ∀ w, sizeOf w < sizeOf v → DistState.AgreesOn (evalReads f w) f.memory σ →
      eval { f with memory := σ } w = eval f w ∧
        evalReads { f with memory := σ } w = evalReads f w :=
    fun w hw hag => ih _ (hn ▸ hw) w hag rfl
  clear ih hn
  have hidx : ∀ (m : Name) (coords : List Index), v = .index m coords →
      subscripts { f with memory := σ } coords = subscripts f coords ∧
        indexReads { f with memory := σ } coords = indexReads f coords := by
    rintro m coords rfl
    exact subscripts_congr_of f σ coords (fun x hx => ih' x (by simp; omega))
      (agree_mono (fun p hp => by simp [evalReads, hp]) h)
  have hreads : evalReads { f with memory := σ } v = evalReads f v := by
    cases v with
    | index m coords =>
      have hc := hidx m coords rfl
      simp only [evalReads, hc.2, indexCell, lookupView_congr, hc.1]
    | neg x => simp only [evalReads]; exact (ih' x (by simp) h).2
    | not x => simp only [evalReads]; exact (ih' x (by simp) h).2
    | binary op x y =>
      simp only [evalReads]
      rw [(ih' x (by simp; omega) (agree_mono (fun p hp => by simp [evalReads, hp]) h)).2,
        (ih' y (by simp) (agree_mono (fun p hp => by simp [evalReads, hp]) h)).2]
    | conditional a b c =>
      simp only [evalReads]
      rw [(ih' a (by simp; omega) (agree_mono (fun p hp => by simp [evalReads, hp]) h)).2,
        (ih' b (by simp; omega) (agree_mono (fun p hp => by simp [evalReads, hp]) h)).2,
        (ih' c (by simp) (agree_mono (fun p hp => by simp [evalReads, hp]) h)).2]
    | call m args =>
      simp only [evalReads]
      exact argReads_congr_of f σ args (fun x hx hag => (ih' x (by simp; omega) hag).2) h
    | _ => simp [evalReads]
  have ihe : ∀ w, sizeOf w < sizeOf v → DistState.AgreesOn (evalReads f w) f.memory σ →
      eval { f with memory := σ } w = eval f w := fun w hw hag => (ih' w hw hag).1
  refine ⟨?_, hreads⟩
  conv_lhs => rw [eval.eq_def]
  conv_rhs => rw [eval.eq_def]
  split
  all_goals first
    | rfl
    | exact index_eval_congr f σ _ _ (hidx _ _ rfl).1
        (agree_mono (fun p hp => by simp [evalReads, hp]) h)
    | ((simp (disch := first
          | (simp <;> omega)
          | exact agree_sub h (fun p hp => by simp [evalReads, argReads, hp])) only [ihe]) <;> rfl)

/-! ## Expression statements -/

/-- UNSIGNED (#2596). Every buffer in scope lies in a space that `a` can address. -/
def Scoped (a : Agent) (names : List (Name × Scalar)) : Prop :=
  ∀ n r, (n, Scalar.region r) ∈ names → ViewName.Visible a r.base

private theorem lookup_mem {names : List (Name × Scalar)} {n : Name} {v : Scalar}
    (h : names.lookup n = some v) : ∃ m, (m, v) ∈ names := by
  induction names with
  | nil => simp at h
  | cons x xs ih =>
    obtain ⟨k, w⟩ := x
    simp only [List.lookup] at h
    split at h
    · cases h; exact ⟨k, by simp⟩
    · obtain ⟨m, hm⟩ := ih h; exact ⟨m, by simp [hm]⟩

theorem bind_ok {α β : Type} {X : Except String α} {k : α → Except String β} {d : β}
    (h : X >>= k = .ok d) : ∃ a, X = .ok a ∧ k a = .ok d := by
  cases X with
  | error e => cases h
  | ok a => exact ⟨a, rfl, h⟩

private theorem select_space {v d : Region} {subs : List Subscript} (h : v.select subs = .ok d) :
    d.base.space = v.base.space := by
  unfold Region.select at h
  simp only [pure_bind] at h
  split at h
  · obtain ⟨r, -, h⟩ := bind_ok h
    simp only [pure, Except.pure, Except.ok.injEq] at h
    subst h
    rfl
  · cases h

private theorem lookupView_ok {f : Frame} {n : Name} {r : Region} :
    lookupView f n = .ok r → f.names.lookup n = some (.region r) := by
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.lookupView
  split <;> intro h <;> cases h; assumption

private theorem indexCell_visible {a : Agent} {f : Frame} (hs : Scoped a f.names) {n : Name}
    {coords : List Index} {p : Addr} (hp : p ∈ indexCell f n coords) : ViewName.Visible a p := by
  unfold indexCell at hp
  split at hp
  · rename_i d hd
    simp only [Set.mem_singleton_iff] at hp
    subst hp
    simp only [bind, Except.bind] at hd
    split at hd
    · cases hd
    · rename_i view hv
      split at hd
      · cases hd
      · obtain ⟨m, hm⟩ := lookup_mem (lookupView_ok hv)
        have := hs m view hm
        unfold ViewName.Visible at this ⊢
        rw [select_space hd]
        exact this
  · simp at hp


open private floats from VeriTile.TileLang.DSL.Expr in
private theorem floats_congr (f : Frame) (σ : DistState) : floats { f with memory := σ } = floats f := rfl

private theorem assign_variable (f : Frame) (σ : DistState) (id : Name) (v : Scalar) :
    assign { f with memory := σ } (.variable id) v =
      (fun g => { g with memory := σ }) <$> assign f (.variable id) v := by
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.assign
  simp only
  repeat' split
  all_goals simp_all [Functor.map, Except.map, bind, Except.bind, pure, Except.pure]

private theorem assign_variable_shape (f : Frame) (id : Name) (v : Scalar) (f' : Frame) :
    assign f (.variable id) v = .ok f' → f'.memory = f.memory ∧ f'.fixed = f.fixed ∧
      f'.floats = f.floats ∧ ∀ n r, (n, Scalar.region r) ∈ f'.names → (n, Scalar.region r) ∈ f.names := by
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.assign
  simp only
  intro h
  repeat' split at h
  all_goals simp_all [bind, Except.bind, pure, Except.pure]
  all_goals
    subst_vars
    simp only [List.mem_cons, Prod.mk.injEq, true_and]
    try (rintro n r (⟨-, h⟩ | h)
         · first
             | exact absurd h.symm (‹∀ view : Region, ¬v = Scalar.region view› r)
             | (cases h; done)
         · exact h)

private theorem assign_index (f : Frame) (σ : DistState) (id : Name) (coords : List Index) (v : Scalar)
    (hc : subscripts { f with memory := σ } coords = subscripts f coords) (f' : Frame) :
    assign f (.index id coords) v = .ok f' → ∃ p c, f' = { f with memory := f.memory.putCell p c } ∧
      p ∈ indexCell f id coords ∧
      assign { f with memory := σ } (.index id coords) v = .ok { f with memory := σ.putCell p c } := by
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.assign
  simp only [lookupView_congr, floats_congr, hc, bind, Except.bind]
  cases hv : lookupView f id with
  | error e => simp
  | ok view =>
  simp only
  cases hs : subscripts f coords with
  | error e => simp
  | ok subs =>
  simp only
  cases hd : view.select subs with
  | error e => simp
  | ok d =>
  simp only
  have hp : d.base ∈ indexCell f id coords := by simp [indexCell, hv, hs, hd, bind, Except.bind]
  repeat' split
  all_goals
    intro h
    simp only [pure, Except.pure, Except.ok.injEq, reduceCtorEq] at h ⊢
  all_goals first
    | (subst h; exact ⟨_, _, rfl, hp, rfl⟩)


private theorem assign_unpack (f : Frame) (ns : List Name) (v : Scalar) (f' : Frame) :
    assign f (.unpack ns) v ≠ .ok f' := by
  unfold_private VeriTile.TileLang.DSL.Expr VeriTile.TileLang.Expr.assign
  simp [throw, throwThe, MonadExceptOf.throw]

/-- UNSIGNED (#2596). Subscripts evaluate alike in two states that agree on their footprint. -/
theorem subscripts_congr (f : Frame) (σ : DistState) (coords : List Index)
    (h : DistState.AgreesOn (indexReads f coords) f.memory σ) :
    subscripts { f with memory := σ } coords = subscripts f coords ∧
      indexReads { f with memory := σ } coords = indexReads f coords :=
  subscripts_congr_of f σ coords (fun x _ hx => eval_congr f σ x hx) h

private theorem indexCell_congr (f : Frame) (σ : DistState) (n : Name) (coords : List Index)
    (h : subscripts { f with memory := σ } coords = subscripts f coords) :
    indexCell { f with memory := σ } n coords = indexCell f n coords := by
  simp only [indexCell, lookupView_congr, h]

private theorem indexCell_single {f : Frame} {n : Name} {coords : List Index} {p : Addr}
    (h : p ∈ indexCell f n coords) : indexCell f n coords = {p} := by
  unfold indexCell at h ⊢
  split at h <;> simp_all

/-- A tuple assignment's components evaluate alike in two states that agree on their reads. -/
private theorem mapM_eval_congr (f : Frame) (σ : DistState) : ∀ xs : List Value,
    DistState.AgreesOn (argReads f (xs.map .pos)) f.memory σ →
    xs.mapM (eval { f with memory := σ }) = xs.mapM (eval f)
  | [], _ => rfl
  | x :: xs, h => by
    simp only [List.map_cons, argReads] at h
    simp only [List.mapM_cons, (eval_congr f σ x (agree_mono Set.subset_union_left h)).1,
      mapM_eval_congr f σ xs (agree_mono Set.subset_union_right h)]

/-- The bindings of a tuple assignment: they keep the memory and bind no new region. -/
private theorem unpack_fold (σ : DistState) : ∀ (ps : List (Name × Scalar)) (f f' : Frame),
    ps.foldlM (fun g p => assign g (.variable p.1) p.2) f = .ok f' →
    f'.memory = f.memory ∧ f'.fixed = f.fixed ∧ f'.floats = f.floats ∧
      (∀ n r, (n, Scalar.region r) ∈ f'.names → (n, Scalar.region r) ∈ f.names) ∧
      ps.foldlM (fun g p => assign g (.variable p.1) p.2) { f with memory := σ } =
        .ok { f' with memory := σ }
  | [], f, f', h => by
    simp only [List.foldlM_nil, pure, Except.pure, Except.ok.injEq] at h
    subst h
    exact ⟨rfl, rfl, rfl, fun _ _ h => h, rfl⟩
  | p :: ps, f, f', h => by
    simp only [List.foldlM_cons] at h ⊢
    obtain ⟨g, hg, h⟩ := bind_ok h
    obtain ⟨hm, hfx, hfl, hn⟩ := assign_variable_shape f p.1 p.2 g hg
    obtain ⟨hm', hfx', hfl', hn', hσ⟩ := unpack_fold σ ps g f' h
    refine ⟨hm'.trans hm, hfx'.trans hfx, hfl'.trans hfl, fun n r hr => hn n r (hn' n r hr), ?_⟩
    rw [assign_variable, hg]
    simp only [Functor.map, Except.map, bind, Except.bind]
    exact hσ

/-- UNSIGNED (#2596). The cell a successful expression statement stores to, with its value. -/
def applyWrite : Option (Addr × VeriTile.Triton.MemCell) → DistState → DistState
  | none, σ => σ
  | some (p, c), σ => σ.putCell p c

/-- UNSIGNED (#2596). -/
def writeSet : Option (Addr × VeriTile.Triton.MemCell) → Set Addr
  | none => ∅
  | some (p, _) => {p}

/-- UNSIGNED (#2596). An expression statement in two states that agree on its read
footprint: the footprints agree, and a run in the first state has a run in the second one
that binds the same names and stores the same cell. -/
theorem step_congr (f : Frame) (σ : DistState) (s : Statement)
    (h : DistState.AgreesOn (stepReads f s) f.memory σ) :
    stepReads { f with memory := σ } s = stepReads f s ∧
    stepWrites { f with memory := σ } s = stepWrites f s ∧
    ∀ f', step f s = .ok f' → ∃ ns w, f' = { f with names := ns, memory := applyWrite w f.memory } ∧
      step { f with memory := σ } s = .ok { f with names := ns, memory := applyWrite w σ } ∧
      stepWrites f s = writeSet w ∧
      ∀ n r, (n, Scalar.region r) ∈ ns → (n, Scalar.region r) ∈ f.names := by
  cases s with
  | assign dst x =>
    cases dst with
    | «variable» id =>
      have hx := eval_congr f σ x h
      refine ⟨by simp only [stepReads, hx.2], rfl, fun f' hf => ?_⟩
      obtain ⟨v, hv, ha⟩ := bind_ok hf
      obtain ⟨hm, hfx, hfl, hn⟩ := assign_variable_shape f id v f' ha
      refine ⟨f'.names, none, ?_, ?_, rfl, hn⟩
      · cases f'; simp_all [applyWrite]
      · simp only [Expr.step, hx.1, hv, bind, Except.bind, assign_variable, ha, Functor.map,
          Except.map, applyWrite]
        cases f'; simp_all
    | index id coords =>
      have hx := eval_congr f σ x (agree_sub h fun p hp => by simp [stepReads, hp])
      have hc := subscripts_congr f σ coords (agree_sub h fun p hp => by simp [stepReads, hp])
      refine ⟨by simp only [stepReads, hx.2, hc.2], indexCell_congr f σ id coords hc.1,
        fun f' hf => ?_⟩
      obtain ⟨v, hv, ha⟩ := bind_ok hf
      obtain ⟨p, c, rfl, hp, hσ⟩ := assign_index f σ id coords v hc.1 f' ha
      refine ⟨f.names, some (p, c), rfl, ?_, indexCell_single hp, fun _ _ h => h⟩
      simp only [Expr.step, hx.1, hv, bind, Except.bind, hσ, applyWrite]
    | unpack ns =>
      cases x with
      | tuple xs =>
        have hr := argReads_congr_of f σ (xs.map .pos) (fun y _ hag => (eval_congr f σ y hag).2) h
        refine ⟨by simp only [stepReads, hr], rfl, fun f' hf => ?_⟩
        obtain ⟨vs, hvs, hf⟩ := bind_ok hf
        by_cases hd : ns.Nodup
        · by_cases hl : ns.length = vs.length
          · simp only [hd, hl, beq_self_eq_true, if_true, bind, Except.bind, pure,
              Except.pure] at hf
            obtain ⟨hm, hfx, hfl, hn, hσ⟩ := unpack_fold σ _ f f' hf
            refine ⟨f'.names, none, ?_, ?_, rfl, hn⟩
            · cases f; cases f'; simp_all [applyWrite]
            · simp only [Expr.step, mapM_eval_congr f σ xs h, hvs, hd, hl, beq_self_eq_true,
                if_true, bind, Except.bind, pure, Except.pure, hσ, applyWrite]
              cases f; cases f'; simp_all
          · simp [hd, hl, bind, Except.bind, pure, Except.pure] at hf
        · simp [hd, bind, Except.bind] at hf
      | _ =>
        refine ⟨by simp only [stepReads, (eval_congr f σ _ h).2], rfl, fun f' hf => ?_⟩
        obtain ⟨v, -, ha⟩ := bind_ok hf
        exact absurd ha (assign_unpack f ns v f')
  | update dst op x =>
    cases dst with
    | «variable» id =>
      have hx := eval_congr f σ x h
      have hi := eval_congr f σ (.ident id) (fun p hp => by simp [evalReads] at hp)
      refine ⟨by simp only [stepReads, hx.2], rfl, fun f' hf => ?_⟩
      obtain ⟨old, hold, hf⟩ := bind_ok hf
      obtain ⟨w, hw, hf⟩ := bind_ok hf
      obtain ⟨v, hv, ha⟩ := bind_ok hf
      obtain ⟨hm, hfx, hfl, hn⟩ := assign_variable_shape f id v f' ha
      refine ⟨f'.names, none, ?_, ?_, rfl, hn⟩
      · cases f'; simp_all [applyWrite]
      · simp only [Expr.step, hi.1, hold, hx.1, hw, bind, Except.bind]
        rw [hv]
        simp only [assign_variable, ha, Functor.map, Except.map, applyWrite]
        cases f'; simp_all
    | index id coords =>
      have hx := eval_congr f σ x (agree_sub h fun p hp => by simp [stepReads, hp])
      have hi := eval_congr f σ (.index id coords) (agree_sub h fun p hp => by simp [stepReads, hp])
      have hc := subscripts_congr f σ coords (agree_sub h fun p hp => by simp [stepReads, evalReads, hp])
      refine ⟨by simp only [stepReads, hx.2, hi.2], indexCell_congr f σ id coords hc.1,
        fun f' hf => ?_⟩
      obtain ⟨old, hold, hf⟩ := bind_ok hf
      obtain ⟨w, hw, hf⟩ := bind_ok hf
      obtain ⟨v, hv, ha⟩ := bind_ok hf
      obtain ⟨p, c, rfl, hp, hσ⟩ := assign_index f σ id coords v hc.1 _ ha
      refine ⟨f.names, some (p, c), rfl, ?_, indexCell_single hp, fun _ _ h => h⟩
      simp only [Expr.step, hi.1, hold, hx.1, hw, bind, Except.bind]
      rw [hv]
      exact hσ
    | unpack ns =>
      refine ⟨by simp only [stepReads, (eval_congr f σ x h).2], rfl, fun f' hf => ?_⟩
      simp [Expr.step, bind, Except.bind] at hf
  | _ =>
    refine ⟨rfl, rfl, fun f' hf => ?_⟩
    simp [Expr.step, throw, throwThe, MonadExceptOf.throw] at hf

end VeriTile.TileLang.Expr

namespace VeriTile.TileLang.Exec
open Lean VeriTile.Dist Expr Parallel
open VeriTile.Triton (BlockState)

/-! ## Confinement to the executing CTA or thread -/

/-- The thread coordinates are a group and a CTA-linear index, not a lane index. -/
structure Worker extends Context where
  thread : Option (Nat × Nat)

instance : Coe Context Worker := ⟨fun ctx => ⟨ctx, none⟩⟩

def Worker.agent (c : Worker) : Agent :=
  match c.thread with
  | none => .cta c.cta
  | some (g, t) => .thread c.cta g t

def Worker.tid (c : Worker) := c.thread.map Prod.snd

theorem Worker.hasCta (c : Worker) : c.agent.cta? = some c.cta := by
  unfold agent
  split <;> rfl

def Within (c : Worker) (σ σ' : DistState) : Prop := ∃ b, σ' = σ.setView c.agent b

private theorem within_refl (c : Worker) (σ : DistState) : Within c σ σ :=
  ⟨σ.view c.agent, (σ.setView_view c.agent).symm⟩

open private setView_setView from VeriTile.TileLang.ParallelGrouped in
private theorem within_trans {c : Worker} {σ₁ σ₂ σ₃ : DistState} (h₁ : Within c σ₁ σ₂)
    (h₂ : Within c σ₂ σ₃) : Within c σ₁ σ₃ := by
  obtain ⟨b₂, rfl⟩ := h₂
  obtain ⟨b₁, rfl⟩ := h₁
  exact ⟨b₂, setView_setView _ _ _ _⟩

open private setView_putCell from VeriTile.TileLang.Parallel in
private theorem within_putCell {c : Worker} {σ : DistState} {p : Addr}
    (hp : ViewName.Visible c.agent p) (v : VeriTile.Triton.MemCell) :
    Within c σ (σ.putCell p v) :=
  ⟨_, (setView_putCell c.hasCta hp σ v).symm⟩

private theorem withMem_symm {X Y : BlockState} (h : { X with mem := Y.mem } = Y) :
    { Y with mem := X.mem } = X := by
  cases X; cases Y; simp_all

private theorem withMem_trans {X Y Z : BlockState} (h₁ : { X with mem := Y.mem } = Y)
    (h₂ : { Y with mem := Z.mem } = Z) : { X with mem := Z.mem } = Z := by
  cases X; cases Y; cases Z; simp_all

private theorem sameLocal_symm {a : Agent} {σ τ : DistState} (h : DistState.SameLocal a σ τ) :
    DistState.SameLocal a τ σ := withMem_symm h

private theorem sameLocal_trans {a : Agent} {σ₁ σ₂ σ₃ : DistState} (h₁ : DistState.SameLocal a σ₁ σ₂)
    (h₂ : DistState.SameLocal a σ₂ σ₃) : DistState.SameLocal a σ₁ σ₃ := withMem_trans h₁ h₂

private theorem sameLocal_applyWrite {a : Agent} {σ τ : DistState} (h : DistState.SameLocal a σ τ)
    (w : Option (Addr × VeriTile.Triton.MemCell)) :
    DistState.SameLocal a (applyWrite w σ) (applyWrite w τ) := by
  cases w with
  | none => exact h
  | some pc =>
    exact sameLocal_trans (sameLocal_symm (DistState.sameLocal_putCell σ _ _ a))
      (sameLocal_trans h (DistState.sameLocal_putCell τ _ _ a))

private theorem applyWrite_cell (w : Option (Addr × VeriTile.Triton.MemCell)) (σ : DistState) (p : Addr)
    (hp : p ∉ writeSet w) : (applyWrite w σ).cell p = σ.cell p := by
  cases w with
  | none => rfl
  | some pc =>
    obtain ⟨q, c⟩ := pc
    exact DistState.cell_putCell_ne _ (by simpa [writeSet] using hp) _

private theorem applyWrite_agree (w : Option (Addr × VeriTile.Triton.MemCell)) (σ τ : DistState) :
    DistState.AgreesOn (writeSet w) (applyWrite w σ) (applyWrite w τ) := by
  intro p hp
  cases w with
  | none => simp [writeSet] at hp
  | some pc =>
    obtain ⟨q, c⟩ := pc
    simp only [writeSet, Set.mem_singleton_iff] at hp
    subst hp
    simp [applyWrite]

/-! ## Frame transformers with footprints -/

/-- UNSIGNED (#2596). A frame transformer with state-dependent read and write footprints. -/
structure Fx where
  run : Expr.Frame → Except String Expr.Frame
  reads : Expr.Frame → Set Addr
  writes : Expr.Frame → Set Addr

/-- UNSIGNED (#2596). The frame form of `Segment.FootprintSound` for CTA `c`. Frames that
differ only in memory are compared, and buffers in scope must be visible to `c`. -/
structure Fx.Sound (c : Worker) (F : Fx) : Prop where
  keeps : ∀ f f', Scoped c.agent f.names → F.run f = .ok f' → Scoped c.agent f'.names
  frame : ∀ f f', F.run f = .ok f' → ∀ p, p ∉ F.writes f → f'.memory.cell p = f.memory.cell p
  within : ∀ f f', Scoped c.agent f.names → F.run f = .ok f' → Within c f.memory f'.memory
  determine : ∀ f σ, DistState.AgreesOn (F.reads f) f.memory σ →
    DistState.SameLocal c.agent f.memory σ →
    F.reads { f with memory := σ } = F.reads f ∧ F.writes { f with memory := σ } = F.writes f ∧
    ∀ f', F.run f = .ok f' → ∃ τ, F.run { f with memory := σ } = .ok { f' with memory := τ } ∧
      DistState.AgreesOn (F.writes f) f'.memory τ ∧ DistState.SameLocal c.agent f'.memory τ

/-- A failed run fails in every state that agrees on the read footprint. -/
private theorem Fx.Sound.no_run {c : Worker} {F : Fx} (hF : F.Sound c) {f : Frame} {σ : DistState}
    (hag : DistState.AgreesOn (F.reads f) f.memory σ) (hsl : DistState.SameLocal c.agent f.memory σ)
    (h : ∀ f', F.run f ≠ .ok f') : ∀ g, F.run { f with memory := σ } ≠ .ok g := by
  intro g hg
  have hr := (hF.determine f σ hag hsl).1
  obtain ⟨-, -, hrun⟩ := hF.determine { f with memory := σ } f.memory
    (fun p hp => by rw [hr] at hp; exact (hag p hp).symm) (sameLocal_symm hsl)
  obtain ⟨τ, hτ, -⟩ := hrun g hg
  exact h _ (by simpa using hτ)

/-- UNSIGNED (#2596). -/
def Fx.ok : Fx := ⟨fun f => .ok f, fun _ => ∅, fun _ => ∅⟩

/-- UNSIGNED (#2596). -/
def Fx.fail (e : String) : Fx := ⟨fun _ => .error e, fun _ => ∅, fun _ => ∅⟩

/-- UNSIGNED (#2596). Run `a`, then `b` on its result. -/
def Fx.seq (a b : Fx) : Fx where
  run f := a.run f >>= b.run
  reads f := a.reads f ∪ (match a.run f with | .ok g => b.reads g | .error _ => ∅)
  writes f := a.writes f ∪ (match a.run f with | .ok g => b.writes g | .error _ => ∅)

/-- UNSIGNED (#2596). Compute a value from the frame, reading `G`, then continue with `k`. -/
def Fx.cond {α : Type} (g : Expr.Frame → Except String α) (G : Expr.Frame → Set Addr)
    (k : α → Fx) : Fx where
  run f := g f >>= fun x => (k x).run f
  reads f := G f ∪ (match g f with | .ok x => (k x).reads f | .error _ => ∅)
  writes f := match g f with | .ok x => (k x).writes f | .error _ => ∅

/-- UNSIGNED (#2596). One loop iteration with lexical bindings `bs` (`iteration`). -/
def Fx.scope (bs : List (Name × Scalar)) (body : Fx) : Fx where
  run f := iteration body.run f bs
  reads f := body.reads { f with names := bs ++ f.names, fixed := bs.map Prod.fst ++ f.fixed }
  writes f := body.writes { f with names := bs ++ f.names, fixed := bs.map Prod.fst ++ f.fixed }

/-- UNSIGNED (#2596). Run `k x` for each `x` of `xs` in order. -/
def Fx.iter {β : Type} (k : β → Fx) : List β → Fx
  | [] => Fx.ok
  | x :: xs => Fx.seq (k x) (Fx.iter k xs)

theorem Fx.ok_sound (c : Worker) : Fx.ok.Sound c where
  keeps f f' h hr := by cases hr; exact h
  frame f f' hr p _ := by cases hr; rfl
  within f f' _ hr := by cases hr; exact within_refl c _
  determine f σ _ hsl := ⟨rfl, rfl, fun f' hr => by cases hr; exact ⟨σ, rfl, fun _ h => h.elim, hsl⟩⟩

theorem Fx.fail_sound (c : Worker) (e : String) : (Fx.fail e).Sound c where
  keeps f f' _ hr := by cases hr
  frame f f' hr := by cases hr
  within f f' _ hr := by cases hr
  determine f σ _ _ := ⟨rfl, rfl, fun f' hr => by cases hr⟩

theorem Fx.seq_sound {c : Worker} {a b : Fx} (ha : a.Sound c) (hb : b.Sound c) : (Fx.seq a b).Sound c where
  keeps f f' h hr := by
    obtain ⟨g, hg, hr⟩ := bind_ok hr
    exact hb.keeps g f' (ha.keeps f g h hg) hr
  frame f f' hr p hp := by
    obtain ⟨g, hg, hr⟩ := bind_ok hr
    simp only [Fx.seq, hg, Set.mem_union, not_or] at hp
    rw [hb.frame g f' hr p hp.2, ha.frame f g hg p hp.1]
  within f f' h hr := by
    obtain ⟨g, hg, hr⟩ := bind_ok hr
    exact within_trans (ha.within f g h hg) (hb.within g f' (ha.keeps f g h hg) hr)
  determine f σ hag hsl := by
    have hag₁ : DistState.AgreesOn (a.reads f) f.memory σ :=
      agree_sub hag fun p hp => by simp [Fx.seq, hp]
    obtain ⟨hra, hwa, hruna⟩ := ha.determine f σ hag₁ hsl
    cases hg : a.run f with
    | error e =>
      have hσ := ha.no_run hag₁ hsl (fun g h => by rw [hg] at h; cases h)
      cases hgσ : a.run { f with memory := σ } with
      | error e' =>
        refine ⟨?_, ?_, fun f' hr => ?_⟩
        · simp only [Fx.seq, hra, hg, hgσ]
        · simp only [Fx.seq, hwa, hg, hgσ]
        · simp [Fx.seq, hg, bind, Except.bind] at hr
      | ok g' => exact absurd hgσ (hσ g')
    | ok g =>
      obtain ⟨τ₁, hτ₁, hw₁, hsl₁⟩ := hruna g hg
      have hag₂ : DistState.AgreesOn (b.reads g) g.memory τ₁ := by
        intro p hp
        by_cases hpw : p ∈ a.writes f
        · exact hw₁ p hpw
        · have e1 := ha.frame f g hg p hpw
          have e2 := ha.frame { f with memory := σ } { g with memory := τ₁ } hτ₁ p (by rw [hwa]; exact hpw)
          simp only at e2
          rw [e1, e2]
          exact hag p (by simp [Fx.seq, hg, hp])
      obtain ⟨hrb, hwb, hrunb⟩ := hb.determine g τ₁ hag₂ hsl₁
      refine ⟨?_, ?_, fun f' hr => ?_⟩
      · simp only [Fx.seq, hra, hg, hτ₁, hrb]
      · simp only [Fx.seq, hwa, hg, hτ₁, hwb]
      · obtain ⟨g₁, hg₁, hr⟩ := bind_ok hr
        rw [hg] at hg₁; cases hg₁
        obtain ⟨τ₂, hτ₂, hw₂, hsl₂⟩ := hrunb f' hr
        refine ⟨τ₂, by simp only [Fx.seq, hτ₁, bind, Except.bind, hτ₂], fun p hp => ?_, hsl₂⟩
        simp only [Fx.seq, hg, Set.mem_union] at hp
        by_cases hpb : p ∈ b.writes g
        · exact hw₂ p hpb
        · have e1 := hb.frame g f' hr p hpb
          have e2 := hb.frame { g with memory := τ₁ } { f' with memory := τ₂ } hτ₂ p (by rw [hwb]; exact hpb)
          simp only at e2
          rw [e1, e2]
          exact hw₁ p (hp.resolve_right hpb)

theorem Fx.cond_sound {c : Worker} {α : Type} {g : Expr.Frame → Except String α}
    {G : Expr.Frame → Set Addr} {k : α → Fx}
    (hg : ∀ f σ, DistState.AgreesOn (G f) f.memory σ →
      G { f with memory := σ } = G f ∧ g { f with memory := σ } = g f)
    (hk : ∀ x, (∃ f, g f = .ok x) → (k x).Sound c) : (Fx.cond g G k).Sound c where
  keeps f f' h hr := by
    obtain ⟨x, hx, hr⟩ := bind_ok hr
    exact (hk x ⟨f, hx⟩).keeps f f' h hr
  frame f f' hr p hp := by
    obtain ⟨x, hx, hr⟩ := bind_ok hr
    simp only [Fx.cond, hx] at hp
    exact (hk x ⟨f, hx⟩).frame f f' hr p hp
  within f f' h hr := by
    obtain ⟨x, hx, hr⟩ := bind_ok hr
    exact (hk x ⟨f, hx⟩).within f f' h hr
  determine f σ hag hsl := by
    obtain ⟨hG, hgσ⟩ := hg f σ (agree_sub hag fun p hp => by simp [Fx.cond, hp])
    cases hx : g f with
    | error e =>
      refine ⟨?_, ?_, fun f' hr => ?_⟩
      · simp only [Fx.cond, hG, hgσ, hx]
      · simp only [Fx.cond, hgσ, hx]
      · simp [Fx.cond, hx, bind, Except.bind] at hr
    | ok x =>
      obtain ⟨hr, hw, hrun⟩ := (hk x ⟨f, hx⟩).determine f σ
        (agree_sub hag fun p hp => by simp [Fx.cond, hx, hp]) hsl
      refine ⟨?_, ?_, fun f' hrf => ?_⟩
      · simp only [Fx.cond, hG, hgσ, hx, hr]
      · simp only [Fx.cond, hgσ, hx, hw]
      · obtain ⟨x', hx', hrf⟩ := bind_ok hrf
        rw [hx] at hx'; cases hx'
        obtain ⟨τ, hτ, hw', hsl'⟩ := hrun f' hrf
        exact ⟨τ, by simp only [Fx.cond, hgσ, hx, bind, Except.bind, hτ],
          by simpa only [Fx.cond, hx] using hw', hsl'⟩

theorem Fx.scope_sound {c : Worker} {bs : List (Name × Scalar)} {body : Fx}
    (hbs : ∀ n r, (n, Scalar.region r) ∉ bs) (hb : body.Sound c) : (Fx.scope bs body).Sound c where
  keeps f f' h hr := by
    obtain ⟨g, -, hr⟩ := bind_ok hr
    cases hr; exact h
  frame f f' hr p hp := by
    obtain ⟨g, hg, hr⟩ := bind_ok hr
    cases hr
    exact hb.frame _ g hg p hp
  within f f' h hr := by
    obtain ⟨g, hg, hr⟩ := bind_ok hr
    cases hr
    refine hb.within { f with names := bs ++ f.names, fixed := bs.map Prod.fst ++ f.fixed } g ?_ hg
    intro n r hm
    simp only [List.mem_append] at hm
    exact hm.elim (fun hm => absurd hm (hbs n r)) (h n r)
  determine f σ hag hsl := by
    obtain ⟨hr, hw, hrun⟩ := hb.determine
      { f with names := bs ++ f.names, fixed := bs.map Prod.fst ++ f.fixed } σ hag hsl
    refine ⟨hr, hw, fun f' hrf => ?_⟩
    obtain ⟨g, hg, hrf⟩ := bind_ok hrf
    cases hrf
    obtain ⟨τ, hτ, hw', hsl'⟩ := hrun g hg
    exact ⟨τ, by simp only [Fx.scope, iteration, bind, Except.bind, hτ]; rfl, hw', hsl'⟩

theorem Fx.iter_sound {c : Worker} {β : Type} {k : β → Fx} :
    ∀ xs, (∀ x ∈ xs, (k x).Sound c) → (Fx.iter k xs).Sound c
  | [], _ => Fx.ok_sound c
  | x :: xs, hk => Fx.seq_sound (hk x (by simp)) (Fx.iter_sound xs fun y hy => hk y (by simp [hy]))

theorem Fx.iter_run {β : Type} (k : β → Fx) (xs : List β) (f : Expr.Frame) :
    (Fx.iter k xs).run f = xs.foldlM (fun acc x => (k x).run acc) f := by
  induction xs generalizing f with
  | nil => rfl
  | cons x xs ih =>
    simp only [Fx.iter, Fx.seq, List.foldlM_cons]
    cases (k x).run f with
    | error e => rfl
    | ok g => exact ih g


/-! ## Leaves -/

/-- UNSIGNED (#2596). An expression statement with its footprints. -/
def stepFx (s : Statement) : Fx := ⟨fun f => Expr.step f s, (stepReads · s), (stepWrites · s)⟩

private theorem stepWrites_visible {a : Agent} {f : Frame} (hs : Scoped a f.names) {s : Statement}
    {p : Addr} (hp : p ∈ stepWrites f s) : ViewName.Visible a p := by
  cases s with
  | assign dst x =>
    cases dst with
    | index n coords => exact indexCell_visible hs hp
    | _ => simp [stepWrites] at hp
  | update dst op x =>
    cases dst with
    | index n coords => exact indexCell_visible hs hp
    | _ => simp [stepWrites] at hp
  | _ => simp [stepWrites] at hp

theorem stepFx_sound (c : Worker) (s : Statement) : (stepFx s).Sound c where
  keeps f f' h hr := by
    obtain ⟨ns, w, rfl, -, -, hn⟩ := (step_congr f f.memory s (fun _ _ => rfl)).2.2 f' hr
    exact fun n r hm => h n r (hn n r hm)
  frame f f' hr p hp := by
    obtain ⟨ns, w, rfl, -, hw, -⟩ := (step_congr f f.memory s (fun _ _ => rfl)).2.2 f' hr
    exact applyWrite_cell w f.memory p (by rw [← hw]; exact hp)
  within f f' h hr := by
    obtain ⟨ns, w, rfl, -, hw, -⟩ := (step_congr f f.memory s (fun _ _ => rfl)).2.2 f' hr
    cases w with
    | none => exact within_refl c _
    | some pc =>
      obtain ⟨p, v⟩ := pc
      exact within_putCell (stepWrites_visible h (by rw [hw]; simp [writeSet])) v
  determine f σ hag hsl := by
    obtain ⟨hr, hw, hrun⟩ := step_congr f σ s hag
    refine ⟨hr, hw, fun f' hf => ?_⟩
    obtain ⟨ns, w, rfl, hσ, hws, -⟩ := hrun f' hf
    refine ⟨applyWrite w σ, hσ, ?_, sameLocal_applyWrite hsl w⟩
    change DistState.AgreesOn (stepWrites f s) _ _
    rw [hws]
    exact applyWrite_agree w _ _

/-- Cells written by `allocFx`: for a `T.alloc_local` allocation (`havocLocal = true` and
`a.form = .local sh ty`), the allocated region's cells; empty otherwise. -/
def allocWrites (c : Worker) (a : Allocation) (havocLocal : Bool := Bool.true) : Set Addr :=
  match a.form with
  | .local sh ty =>
    if havocLocal then
      match region { a.addr c.cta (c.tid.getD 0) 0 with region := ⟨c.storage a.name⟩ } sh ty c.consts with
      | .ok r => regionCells r
      | .error _ => ∅
    else ∅
  | _ => ∅

@[simp] theorem allocWrites_false (c : Worker) (a : Allocation) :
    allocWrites c a Bool.false = ∅ := by
  unfold allocWrites; cases a.form <;> simp

@[simp] theorem allocWrites_var (c : Worker) (n : Name) (ty : Value) (init : Option Value) (h : Bool) :
    allocWrites c ⟨n, .var ty init⟩ h = ∅ := rfl

@[simp] theorem allocWrites_shared (c : Worker) (n : Name) (sh ty : Value) (h : Bool) :
    allocWrites c ⟨n, .shared sh ty⟩ h = ∅ := rfl

@[simp] theorem allocWrites_fragment (c : Worker) (n : Name) (sh ty : Value) (h : Bool) :
    allocWrites c ⟨n, .fragment sh ty⟩ h = ∅ := rfl

@[simp] theorem allocWrites_barrier (c : Worker) (n : Name) (k : Value) (h : Bool) :
    allocWrites c ⟨n, .barrier k⟩ h = ∅ := rfl

private theorem foldl_putCell_cell_ne (r : Region) (oracle : Addr → VeriTile.Triton.MemCell)
    (p : Addr) : ∀ (ks : List Nat) (σ : DistState),
    (∀ k ∈ ks, p ≠ { r.base with offset := r.base.offset + k }) →
    (ks.foldl (fun s k => let q := { r.base with offset := r.base.offset + k }; s.putCell q (oracle q)) σ).cell p =
      σ.cell p
  | [], _, _ => rfl
  | k :: ks, σ, hne => by
    simp only [List.foldl_cons]
    rw [foldl_putCell_cell_ne r oracle p ks _ (fun j hj => hne j (List.mem_cons_of_mem k hj))]
    exact DistState.cell_putCell_ne σ (hne k (List.mem_cons_self ..)) _

private theorem foldl_putCell_cell_mem (r : Region) (oracle : Addr → VeriTile.Triton.MemCell)
    (p : Addr) : ∀ (ks : List Nat) (σ : DistState),
    (∃ k ∈ ks, p = { r.base with offset := r.base.offset + k }) →
    (ks.foldl (fun s k => let q := { r.base with offset := r.base.offset + k }; s.putCell q (oracle q)) σ).cell p =
      oracle p
  | [], _, ⟨_, hm, _⟩ => nomatch hm
  | k :: ks, σ, ⟨j, hj, hp⟩ => by
    simp only [List.foldl_cons]
    by_cases hRest : ∃ m ∈ ks, p = { r.base with offset := r.base.offset + m }
    · exact foldl_putCell_cell_mem r oracle p ks _ hRest
    · have hjk : j = k := by
        rcases List.mem_cons.mp hj with rfl | hmem
        · rfl
        · exact absurd ⟨j, hmem, hp⟩ hRest
      subst hjk
      rw [foldl_putCell_cell_ne r oracle p ks _ (fun m hm hEq => hRest ⟨m, hm, hEq⟩)]
      subst hp
      simp [DistState.putCell, Function.update]

theorem havocLocalRegion_cell_in (r : Region)
    (oracle : DistState → Addr → VeriTile.Triton.MemCell)
    (σ : DistState) {p : Addr} (hp : p ∈ regionCells r) :
    (havocLocalRegion r oracle σ).cell p =
      oracle
        { numRanks := 0
          cell := fun q =>
            if (q.space == r.base.space) && (q.region == r.base.region) &&
               decide (r.base.offset ≤ q.offset ∧ q.offset < r.base.offset + regionSize r)
            then σ.cell q
            else VeriTile.Triton.MemCell.of .int (0 : Int)
          context := fun _ => ⟨fun _ _ _ => none, fun _ _ => 0, fun _ => 0⟩ } p := by
  obtain ⟨hs, hr, hlo, hhi⟩ := hp
  refine foldl_putCell_cell_mem r _ p (List.range (regionSize r)) σ ⟨p.offset - r.base.offset, ?_, ?_⟩
  · exact List.mem_range.mpr (by omega)
  · cases p with
    | mk ps pr po =>
      cases r with
      | mk rb _ _ _ =>
        cases rb with
        | mk bs br bo =>
          simp only at hs hr hlo hhi ⊢
          subst hs; subst hr
          congr 1
          omega

theorem havocLocalRegion_cell_out (r : Region)
    (oracle : DistState → Addr → VeriTile.Triton.MemCell)
    (σ : DistState) {p : Addr} (hp : p ∉ regionCells r) :
    (havocLocalRegion r oracle σ).cell p = σ.cell p := by
  refine foldl_putCell_cell_ne r _ p (List.range (regionSize r)) σ fun k hk hEq => hp ?_
  have hlt := List.mem_range.mp hk
  subst hEq
  exact ⟨rfl, rfl, Nat.le_add_right _ _, Nat.add_lt_add_left hlt _⟩

theorem havocLocalRegion_cell_in_agrees (r : Region)
    (oracle : DistState → Addr → VeriTile.Triton.MemCell)
    {σ τ : DistState} (hag : DistState.AgreesOn (regionCells r) σ τ)
    {p : Addr} (hp : p ∈ regionCells r) :
    (havocLocalRegion r oracle σ).cell p = (havocLocalRegion r oracle τ).cell p := by
  rw [havocLocalRegion_cell_in r oracle σ hp, havocLocalRegion_cell_in r oracle τ hp]
  congr 1
  congr 1
  funext q
  by_cases hq : q ∈ regionCells r
  · have hb : ((q.space == r.base.space) && (q.region == r.base.region) &&
        decide (r.base.offset ≤ q.offset ∧ q.offset < r.base.offset + regionSize r)) = Bool.true := by
      simp [hq.1, hq.2.1, hq.2.2.1, hq.2.2.2]
    simp only [hb, ↓reduceIte]
    exact hag q hq
  · have hb : ((q.space == r.base.space) && (q.region == r.base.region) &&
        decide (r.base.offset ≤ q.offset ∧ q.offset < r.base.offset + regionSize r)) = Bool.false := by
      by_cases ht : ((q.space == r.base.space) && (q.region == r.base.region) &&
          decide (r.base.offset ≤ q.offset ∧ q.offset < r.base.offset + regionSize r)) = Bool.true
      · simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at ht
        exact absurd ⟨ht.1.1, ht.1.2, ht.2.1, ht.2.2⟩ hq
      · exact Bool.eq_false_iff.mpr ht
    simp only [hb, Bool.false_eq_true, ↓reduceIte]

theorem havocLocalRegion_cell_in_const (r : Region) (g : Addr → VeriTile.Triton.MemCell)
    (σ : DistState) {p : Addr} (hp : p ∈ regionCells r) :
    (havocLocalRegion r (fun _ q => g q) σ).cell p = g p :=
  havocLocalRegion_cell_in r (fun _ q => g q) σ hp

theorem havocLocalRegion_cell_in_stale (r : Region) (σ : DistState) {p : Addr}
    (hp : p ∈ regionCells r) :
    (havocLocalRegion r (fun s q => s.cell q) σ).cell p = σ.cell p := by
  rw [havocLocalRegion_cell_in r (fun s q => s.cell q) σ hp]
  dsimp only
  have hb : ((p.space == r.base.space) && (p.region == r.base.region) &&
      decide (r.base.offset ≤ p.offset ∧ p.offset < r.base.offset + regionSize r)) = Bool.true := by
    simp [hp.1, hp.2.1, hp.2.2.1, hp.2.2.2]
  simp only [hb, ↓reduceIte]

private theorem foldl_putCell_within (c : Worker) (r : Region) (oracle : Addr → VeriTile.Triton.MemCell)
    (hv : ViewName.Visible c.agent r.base) : ∀ (ks : List Nat) (σ : DistState),
    Within c σ (ks.foldl (fun s k => let q := { r.base with offset := r.base.offset + k }; s.putCell q (oracle q)) σ)
  | [], σ => within_refl c σ
  | k :: ks, σ => by
    simp only [List.foldl_cons]
    have hq : ViewName.Visible c.agent { r.base with offset := r.base.offset + k } := hv
    exact within_trans (within_putCell hq _) (foldl_putCell_within c r oracle hv ks _)

private theorem foldl_putCell_sameLocal (a : Agent) (r : Region) (oracle₁ oracle₂ : Addr → VeriTile.Triton.MemCell) :
    ∀ (ks : List Nat) (σ τ : DistState), DistState.SameLocal a σ τ →
    DistState.SameLocal a
      (ks.foldl (fun s k => let q := { r.base with offset := r.base.offset + k }; s.putCell q (oracle₁ q)) σ)
      (ks.foldl (fun s k => let q := { r.base with offset := r.base.offset + k }; s.putCell q (oracle₂ q)) τ)
  | [], _, _, h => h
  | k :: ks, σ, τ, h => by
    simp only [List.foldl_cons]
    refine foldl_putCell_sameLocal a r oracle₁ oracle₂ ks _ _ ?_
    exact sameLocal_trans (sameLocal_symm (DistState.sameLocal_putCell σ _ _ a))
      (sameLocal_trans h (DistState.sameLocal_putCell τ _ _ a))

/-- UNSIGNED (#2596, #2804 gap 2 option (c)). A local allocation: binds a region, and when
`havocLocal = true` on `AllocForm.local` (`T.alloc_local`), havocs its cells with
`c.localAllocOracle` (reading and writing `allocWrites c a havocLocal`). -/
def allocFx (c : Worker) (a : Allocation) (havocLocal : Bool := Bool.true) : Fx :=
  ⟨fun f => allocate c.storage c.cta f a c.tid c.consts c.localAllocOracle havocLocal,
   fun _ => allocWrites c a havocLocal,
   fun _ => allocWrites c a havocLocal⟩

@[simp] theorem allocFx_shared_false (c : Worker) (n : Name) (sh ty : Value) :
    allocFx c ⟨n, .shared sh ty⟩ Bool.false = allocFx c ⟨n, .shared sh ty⟩ Bool.true := rfl

@[simp] theorem allocFx_var_false (c : Worker) (n : Name) (ty : Value) (init : Option Value) :
    allocFx c ⟨n, .var ty init⟩ Bool.false = allocFx c ⟨n, .var ty init⟩ Bool.true := rfl

@[simp] theorem allocFx_fragment_false (c : Worker) (n : Name) (sh ty : Value) :
    allocFx c ⟨n, .fragment sh ty⟩ Bool.false = allocFx c ⟨n, .fragment sh ty⟩ Bool.true := rfl

private theorem allocate_congr (c : Worker) (f : Frame) (σ : DistState) (a : Allocation)
    (havocLocal : Bool := Bool.false) (hNoHavoc : havocLocal = Bool.false := by rfl) :
    allocate c.storage c.cta { f with memory := σ } a c.tid c.consts c.localAllocOracle havocLocal =
      (fun g => { g with memory := σ }) <$> allocate c.storage c.cta f a c.tid c.consts c.localAllocOracle havocLocal := by
  subst hNoHavoc
  unfold allocate
  repeat' split
  all_goals simp_all [Functor.map, Except.map, bind, Except.bind, pure, Except.pure]
  all_goals (repeat' split) <;> simp_all

private theorem region_base {base : Addr} {sh ty : Value} {cs : List (Name × Scalar)} {r : Region}
    (h : region base sh ty cs = .ok r) : r.base = base := by
  unfold region at h
  simp only at h
  repeat' (first | (obtain ⟨_, -, h⟩ := bind_ok h) | split at h)
  all_goals (try cases h)
  all_goals rfl

private theorem allocate_shape (c : Worker) (f f' : Frame) (a : Allocation)
    (havocLocal : Bool := Bool.true)
    (h : allocate c.storage c.cta f a c.tid c.consts c.localAllocOracle havocLocal = .ok f') :
    (∀ p, p ∉ allocWrites c a havocLocal → f'.memory.cell p = f.memory.cell p) ∧
    (∀ n r, (n, Scalar.region r) ∈ f'.names → (n, Scalar.region r) ∈ f.names ∨
      r.base = { a.addr c.cta (c.tid.getD 0) 0 with region := ⟨c.storage a.name⟩ }) := by
  rcases a with ⟨aname, aform⟩
  unfold allocate at h
  cases aform with
  | shared sh ty | fragment sh ty =>
    simp only [Bind.bind, Except.bind, Pure.pure, Except.pure] at h
    cases hr : region { (Allocation.mk aname _).addr c.cta (c.tid.getD 0) 0 with region := ⟨c.storage aname⟩ } sh ty c.consts with
    | error e => rw [hr] at h; cases h
    | ok r =>
      rw [hr] at h; cases h
      refine ⟨fun _ _ => rfl, fun n r' hm => ?_⟩
      simp only [List.mem_cons, Prod.mk.injEq, Scalar.region.injEq] at hm
      rcases hm with ⟨-, rfl⟩ | hm
      · exact .inr (region_base hr)
      · exact .inl hm
  | «local» sh ty =>
    simp only [Bind.bind, Except.bind, Pure.pure, Except.pure] at h
    cases hr : region { (Allocation.mk aname _).addr c.cta (c.tid.getD 0) 0 with region := ⟨c.storage aname⟩ } sh ty c.consts with
    | error e => rw [hr] at h; cases h
    | ok r =>
      rw [hr] at h; cases h
      refine ⟨fun p hp => ?_, fun n r' hm => ?_⟩
      · cases havocLocal
        · rfl
        · exact havocLocalRegion_cell_out r c.localAllocOracle f.memory (by simpa [allocWrites, hr] using hp)
      · simp only [List.mem_cons, Prod.mk.injEq, Scalar.region.injEq] at hm
        rcases hm with ⟨-, rfl⟩ | hm
        · exact .inr (region_base hr)
        · exact .inl hm
  | var ty init =>
    simp only at h
    split at h
    all_goals try split_ifs at h
    all_goals
      obtain ⟨sd, hsd, h⟩ := bind_ok h
      try cases hsd
    all_goals
      obtain ⟨r, hr, h⟩ := bind_ok h
      cases h
    all_goals
      refine ⟨fun _ _ => rfl, fun n r' hm => ?_⟩
      simp only [List.mem_cons, Prod.mk.injEq, Scalar.region.injEq] at hm
      rcases hm with ⟨-, rfl⟩ | hm
      · exact .inr (region_base hr)
      · exact .inl hm
  | barrier _ | reducer _ _ _ _ =>
    simp [Bind.bind, Except.bind] at h

private theorem allocate_noHavoc_mem (c : Worker) (f f' : Frame) (a : Allocation)
    (h : allocate c.storage c.cta f a c.tid c.consts c.localAllocOracle Bool.false = .ok f') :
    f'.memory = f.memory := by
  rcases a with ⟨aname, aform⟩
  unfold allocate at h
  cases aform with
  | shared sh ty | fragment sh ty | «local» sh ty =>
    simp only [Bind.bind, Except.bind, Pure.pure, Except.pure] at h
    cases hr : region { (Allocation.mk aname _).addr c.cta (c.tid.getD 0) 0 with region := ⟨c.storage aname⟩ } sh ty c.consts with
    | error e => rw [hr] at h; cases h
    | ok r => rw [hr] at h; cases h; rfl
  | var ty init =>
    simp only at h
    split at h
    all_goals try split_ifs at h
    all_goals
      obtain ⟨sd, hsd, h⟩ := bind_ok h
      try cases hsd
    all_goals
      obtain ⟨r, hr, h⟩ := bind_ok h
      cases h
    all_goals rfl
  | barrier _ | reducer _ _ _ _ =>
    simp [Bind.bind, Except.bind] at h

theorem allocWrites_region (c : Worker) (a : Allocation) (havocLocal : Bool) {p : Addr}
    (hp : p ∈ allocWrites c a havocLocal) :
    p.space = (a.addr c.cta (c.tid.getD 0) 0).space ∧ p.region = ⟨c.storage a.name⟩ := by
  unfold allocWrites at hp
  cases h : a.form <;> simp [h] at hp
  cases havocLocal <;> simp at hp
  split at hp
  · rename_i r hr
    exact ⟨by rw [hp.1, region_base hr], by rw [hp.2.1, region_base hr]⟩
  · simp at hp

theorem allocWrites_space (c : Worker) (a : Allocation) (havocLocal : Bool) {p : Addr}
    (hp : p ∈ allocWrites c a havocLocal) : p.space = (a.addr c.cta (c.tid.getD 0) 0).space :=
  (allocWrites_region c a havocLocal hp).1

theorem allocFx_sound (c : Worker) (a : Allocation) (ha : ViewName.Visible c.agent (a.addr c.cta (c.tid.getD 0) 0))
    (havocLocal : Bool := Bool.true) :
    (allocFx c a havocLocal).Sound c where
  keeps f f' h hr := by
    obtain ⟨-, hn⟩ := allocate_shape c f f' a havocLocal hr
    intro n r hm
    rcases hn n r hm with hm | hb
    · exact h n r hm
    · unfold ViewName.Visible at ha ⊢; rw [hb]; exact ha
  frame f f' hr p hp := (allocate_shape c f f' a havocLocal hr).1 p hp
  within f f' _ hr := by
    rcases a with ⟨aname, aform⟩
    simp only [allocFx] at hr
    unfold allocate at hr
    cases aform with
    | shared sh ty | fragment sh ty =>
      simp only [Bind.bind, Except.bind, Pure.pure, Except.pure] at hr
      cases hr_reg : region { (Allocation.mk aname _).addr c.cta (c.tid.getD 0) 0 with region := ⟨c.storage aname⟩ } sh ty c.consts with
      | error e => rw [hr_reg] at hr; cases hr
      | ok r => rw [hr_reg] at hr; cases hr; exact within_refl c _
    | «local» sh ty =>
      simp only [Bind.bind, Except.bind, Pure.pure, Except.pure] at hr
      cases hr_reg : region { (Allocation.mk aname _).addr c.cta (c.tid.getD 0) 0 with region := ⟨c.storage aname⟩ } sh ty c.consts with
      | error e => rw [hr_reg] at hr; cases hr
      | ok r =>
        rw [hr_reg] at hr; cases hr
        cases havocLocal
        · exact within_refl c _
        · have hv : ViewName.Visible c.agent r.base := by
            unfold ViewName.Visible at ha ⊢; rw [region_base hr_reg]; exact ha
          exact foldl_putCell_within c r _ hv _ _
    | var ty init =>
      simp only at hr
      split at hr
      all_goals try split_ifs at hr
      all_goals
        obtain ⟨sd, hsd, hr⟩ := bind_ok hr
        try cases hsd
      all_goals
        obtain ⟨r, hr_reg, hr⟩ := bind_ok hr
        cases hr
      all_goals exact within_refl c _
    | barrier _ | reducer _ _ _ _ =>
      simp [Bind.bind, Except.bind] at hr
  determine f σ hag hsl := by
    refine ⟨rfl, rfl, fun f' hr => ?_⟩
    rcases a with ⟨aname, aform⟩
    simp only [allocFx] at hr hag ⊢
    unfold allocate at hr ⊢
    cases aform with
    | shared sh ty | fragment sh ty =>
      simp only [Bind.bind, Except.bind, Pure.pure, Except.pure] at hr ⊢
      cases hr_reg : region { (Allocation.mk aname _).addr c.cta (c.tid.getD 0) 0 with region := ⟨c.storage aname⟩ } sh ty c.consts with
      | error e => rw [hr_reg] at hr; cases hr
      | ok r =>
        rw [hr_reg] at hr; cases hr
        exact ⟨σ, by simp, fun _ h => by simp [allocWrites] at h, hsl⟩
    | «local» sh ty =>
      simp only [Bind.bind, Except.bind, Pure.pure, Except.pure] at hr ⊢
      cases hr_reg : region { (Allocation.mk aname _).addr c.cta (c.tid.getD 0) 0 with region := ⟨c.storage aname⟩ } sh ty c.consts with
      | error e => rw [hr_reg] at hr; cases hr
      | ok r =>
        rw [hr_reg] at hr; cases hr
        cases havocLocal
        · exact ⟨σ, by simp, fun _ h => by simp [allocWrites] at h, hsl⟩
        · have hag' : DistState.AgreesOn (regionCells r) f.memory σ := by
            intro q hq
            exact hag q (by simpa [allocWrites, hr_reg] using hq)
          refine ⟨havocLocalRegion r c.localAllocOracle σ, by simp, fun p hp => ?_,
            foldl_putCell_sameLocal c.agent r _ _ _ _ _ hsl⟩
          have hp' : p ∈ regionCells r := by simpa [allocWrites, hr_reg] using hp
          simp only [↓reduceIte]
          exact havocLocalRegion_cell_in_agrees r c.localAllocOracle hag' hp'
    | var ty init =>
      simp only at hr ⊢
      split at hr
      all_goals try split_ifs at hr
      all_goals
        obtain ⟨sd, hsd, hr⟩ := bind_ok hr
        try cases hsd
      all_goals
        obtain ⟨r, hr_reg, hr⟩ := bind_ok hr
        cases hr
      all_goals
        refine ⟨σ, ?_, fun _ h => by simp [allocWrites] at h, hsl⟩
        simp_all [Bind.bind, Except.bind, Pure.pure, Except.pure]
    | barrier _ | reducer _ _ _ _ =>
      simp [Bind.bind, Except.bind] at hr

/-- UNSIGNED (#2596). Every contract the executor builds is sound and runs as the selected agent. -/
def ContractsSound (ctx : Worker) : Prop :=
  ∀ f s k, contractFor ctx.toContext f s ctx.agent = .ok k → k.Sound ∧ k.agent = ctx.agent

/-- UNSIGNED (#2596). A tile-operator call: the footprints of its A5 contract. -/
noncomputable def invokeFx (ctx : Worker) (s : Statement)
    (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) : Fx where
  run f := do
    let k ← contractFor ctx.toContext f s ctx.agent lib
    applyContract f k "tile contract precondition failed"
  reads f := match contractFor ctx.toContext f s ctx.agent lib with | .ok k => k.reads f.memory | .error _ => ∅
  writes f := match contractFor ctx.toContext f s ctx.agent lib with | .ok k => k.writes f.memory | .error _ => ∅

private theorem contractFor_congr (ctx : Worker) (f : Frame) (σ : DistState) (s : Statement) :
    contractFor ctx.toContext { f with memory := σ } s ctx.agent = contractFor ctx.toContext f s ctx.agent := rfl

theorem invokeFx_sound (ctx : Worker) (hk : ContractsSound ctx) (n : Name) (args : List Argument) :
    (invokeFx ctx (.invoke n args)).Sound ctx where
  keeps f f' h hr := by
    simp only [invokeFx, applyContract] at hr
    obtain ⟨k, -, hr⟩ := bind_ok hr
    split at hr <;> cases hr
    exact h
  frame f f' hr p hp := by
    simp only [invokeFx, applyContract] at hr
    obtain ⟨k, hkb, hr⟩ := bind_ok hr
    simp only [invokeFx, applyContract, hkb] at hp
    split at hr <;> cases hr
    rename_i m hm
    exact Ops.Contract.Sound.frame (hk f _ k hkb).1 hm hp
  within f f' _ hr := by
    simp only [invokeFx, applyContract] at hr
    obtain ⟨k, hkb, hr⟩ := bind_ok hr
    split at hr <;> cases hr
    rename_i m hm
    obtain ⟨⟨b, hb⟩, -⟩ := Segment.FootprintSound.confined (hk f _ k hkb).1 f.memory m hm
    obtain ⟨-, hag⟩ := hk f _ k hkb
    exact ⟨b, by simpa only [Ops.Contract.segment, hag] using hb⟩
  determine f σ hag hsl := by
    cases hkb : contractFor ctx.toContext f (.invoke n args) ctx.agent with
    | error e =>
      refine ⟨?_, ?_, fun f' hr => ?_⟩
      · simp only [invokeFx, applyContract, contractFor_congr, hkb]
      · simp only [invokeFx, applyContract, contractFor_congr, hkb]
      · simp only [invokeFx, applyContract, hkb] at hr; cases hr
    | ok k =>
      obtain ⟨hks, hka⟩ := hk f _ k hkb
      have hag' : DistState.AgreesOn (k.segment.reads f.memory) f.memory σ := by
        simpa only [invokeFx, hkb] using hag
      obtain ⟨hr, hw, hrun⟩ := Segment.FootprintSound.reads_determine hks f.memory σ hag'
        (by simpa only [Ops.Contract.segment, hka] using hsl)
      refine ⟨?_, ?_, fun f' hrf => ?_⟩
      · simpa only [invokeFx, contractFor_congr, hkb] using hr
      · simpa only [invokeFx, contractFor_congr, hkb] using hw
      · simp only [invokeFx, applyContract, hkb, bind, Except.bind] at hrf
        split at hrf <;> cases hrf
        rename_i m hm
        obtain ⟨τ, hτ, hwτ, hslτ⟩ := hrun m hm
        refine ⟨τ, ?_, by simpa only [invokeFx, hkb] using hwτ,
          by simpa only [Ops.Contract.segment, hka] using hslτ⟩
        simp only [invokeFx, applyContract, contractFor_congr, hkb, bind, Except.bind]
        rw [show k.run σ = some τ from hτ]
        rfl


/-! ## Loops -/

open private intBound runSerial from VeriTile.TileLang.Exec.Stmt

/-- UNSIGNED (#2596). The bindings of the iterations `runLoop` visits, in order, computed
with the bound evaluator `ib` and the fixed names `fixed` of the frame. -/
def loopPlanWith (ib : Value → Except String Int) (fixed : List Name) (loop : LoopForm) :
    Except String (List (List (Name × Scalar))) := do
  let bs := loop.ranges.map (·.binder)
  unless bs.Nodup && bs.all (fun b => !fixed.contains b) do throw "duplicate or shadowed loop binder"
  match loop.schedule with
  | .parallel =>
    let ns ← loop.ranges.mapM fun r => do
      let stop ← ib r.stop
      if stop < 0 then throw "negative parallel extent"
      return stop.toNat
    return (Expr.indices ns).map fun point => bs.zip (point.map fun i => Scalar.integer i)
  | .serial | .pipelined _ =>
    if let .pipelined stages := loop.schedule then
      if (← ib stages) < 0 then throw "negative pipeline depth"
    let [r] := loop.ranges | throw "expected one serial range"
    let lo ← ib r.start
    let hi ← ib r.stop
    let step ← ib r.step
    if step == 0 then throw "zero loop step"
    let distance := (if step > 0 then hi - lo else lo - hi).toNat
    let count := (distance + step.natAbs - 1) / step.natAbs
    return (List.range count).map fun k => [(r.binder, Scalar.integer (lo + step * k))]
  | _ => throw "unsupported loop schedule"

/-- UNSIGNED (#2596). -/
noncomputable def loopPlan (f : Frame) (loop : LoopForm) : Except String (List (List (Name × Scalar))) :=
  loopPlanWith (intBound f) f.fixed loop

/-- UNSIGNED (#2596). The values a loop header evaluates. -/
def loopValues (loop : LoopForm) : List Value :=
  (match loop.schedule with | .pipelined s => [s] | _ => []) ++
    loop.ranges.flatMap fun r => [r.start, r.stop, r.step]

/-- UNSIGNED (#2596). The cells a loop header may load. -/
def planReads (f : Frame) (loop : LoopForm) : Set Addr :=
  {p | ∃ v ∈ loopValues loop, p ∈ evalReads f v}

private theorem mapM_congr' {α β : Type} {g₁ g₂ : α → Except String β} :
    ∀ (xs : List α), (∀ x ∈ xs, g₁ x = g₂ x) → xs.mapM g₁ = xs.mapM g₂
  | [], _ => rfl
  | x :: xs, h => by
    simp only [List.mapM_cons, h x (by simp), mapM_congr' xs fun y hy => h y (by simp [hy])]

private theorem loopPlanWith_congr {ib₁ ib₂ : Value → Except String Int} (fixed : List Name)
    (loop : LoopForm) (h : ∀ v ∈ loopValues loop, ib₁ v = ib₂ v) :
    loopPlanWith ib₁ fixed loop = loopPlanWith ib₂ fixed loop := by
  have hr : ∀ r ∈ loop.ranges, ib₁ r.start = ib₂ r.start ∧ ib₁ r.stop = ib₂ r.stop ∧
      ib₁ r.step = ib₂ r.step := fun r hr =>
    ⟨h _ (by simp [loopValues]; exact .inr ⟨r, hr, by simp⟩),
      h _ (by simp [loopValues]; exact .inr ⟨r, hr, by simp⟩),
      h _ (by simp [loopValues]; exact .inr ⟨r, hr, by simp⟩)⟩
  unfold loopPlanWith
  cases hs : loop.schedule with
  | parallel =>
    simp only
    rw [mapM_congr' loop.ranges fun r hm => by rw [(hr r hm).2.1]]
  | pipelined stages =>
    have hst : ib₁ stages = ib₂ stages := h _ (by simp [loopValues, hs])
    simp only [hst]
    cases hl : loop.ranges with
    | nil => rfl
    | cons r rs =>
      cases rs with
      | nil =>
        obtain ⟨h1, h2, h3⟩ := hr r (by simp [hl])
        simp only [h1, h2, h3]
      | cons _ _ => rfl
  | serial =>
    simp only
    cases hl : loop.ranges with
    | nil => rfl
    | cons r rs =>
      cases rs with
      | nil =>
        obtain ⟨h1, h2, h3⟩ := hr r (by simp [hl])
        simp only [h1, h2, h3]
      | cons _ _ => rfl
  | _ => rfl

private theorem intBound_congr (f : Frame) (σ : DistState) (v : Value)
    (h : eval { f with memory := σ } v = eval f v) : intBound { f with memory := σ } v = intBound f v := by
  unfold_private VeriTile.TileLang.Exec.Stmt VeriTile.TileLang.Exec.intBound
  rw [h]

theorem loopPlan_congr (f : Frame) (σ : DistState) (loop : LoopForm)
    (h : DistState.AgreesOn (planReads f loop) f.memory σ) :
    planReads { f with memory := σ } loop = planReads f loop ∧
      loopPlan { f with memory := σ } loop = loopPlan f loop := by
  have hv : ∀ v ∈ loopValues loop, eval { f with memory := σ } v = eval f v ∧
      evalReads { f with memory := σ } v = evalReads f v := fun v hv =>
    eval_congr f σ v fun p hp => h p ⟨v, hv, hp⟩
  refine ⟨?_, loopPlanWith_congr _ loop fun v hm => intBound_congr f σ v (hv v hm).1⟩
  ext p
  simp only [planReads, Set.mem_setOf_eq]
  exact ⟨fun ⟨v, hm, hp⟩ => ⟨v, hm, (hv v hm).2 ▸ hp⟩, fun ⟨v, hm, hp⟩ => ⟨v, hm, (hv v hm).2.symm ▸ hp⟩⟩

theorem loopPlan_integer {f : Frame} {loop : LoopForm} {plan : List (List (Name × Scalar))}
    (h : loopPlan f loop = .ok plan) : ∀ bs ∈ plan, ∀ n r, (n, Scalar.region r) ∉ bs := by
  obtain ⟨sched, ranges, lbody⟩ := loop
  unfold loopPlan loopPlanWith at h
  intro bs hbs n r hm
  cases sched
  all_goals
    simp only [bind, Except.bind] at h
    repeat' split at h
  all_goals simp only [pure, Except.pure, reduceCtorEq, Except.ok.injEq] at h
  all_goals try (injections; done)
  all_goals subst h
  all_goals simp only [List.mem_map] at hbs
  all_goals obtain ⟨_, -, rfl⟩ := hbs
  all_goals first
    | (simp at hm; done)
    | (obtain ⟨-, hv⟩ := List.of_mem_zip hm
       simp at hv)

theorem runLoop_eq (body : Expr.Frame → Except String Expr.Frame) (f : Frame) (loop : LoopForm) :
    runLoop body f loop =
      loopPlan f loop >>= fun plan => plan.foldlM (fun acc bs => iteration body acc bs) f := by
  obtain ⟨sched, ranges, lbody⟩ := loop
  unfold runLoop loopPlan loopPlanWith runParallel
  unfold_private VeriTile.TileLang.Exec.Stmt VeriTile.TileLang.Exec.runSerial
  cases sched
  all_goals
    simp only
    split
    all_goals
      rename_i hc
      simp only [hc, Bool.false_eq_true, ↓reduceIte, bind_assoc, pure_bind, List.foldlM_map]
  all_goals try rfl
  all_goals
    split
    all_goals simp only [bind_assoc, pure_bind, List.foldlM_map]
  all_goals try rfl
  all_goals
    simp only [bind, Except.bind]
    repeat' split
  all_goals first
    | rfl
    | (injections; subst_vars; rfl)
    | (simp only [List.foldlM_map, pure, Except.pure]; done)
    | (simp only [pure, Except.pure, reduceCtorEq, Except.ok.injEq] at *; done)
    | (simp only [pure, Except.pure, reduceCtorEq, Except.ok.injEq] at *
       subst_vars
       simp only [← List.map_eq_flatMap, List.foldlM_map]
       done)


/-! ## Counter loops -/

/-- UNSIGNED (#2637). Unlike a serial loop, a counter loop carries the entire
frame to the next iteration. Its post-step check reads the updated frame. -/
noncomputable def counterFx (cond : Value) (code : List Statement) (body : Fx) : Fx :=
  match counterShape cond code with
  | .error e => Fx.fail e
  | .ok (i, bound) =>
    Fx.cond (counterBounds i bound) (evalReads · bound) fun start =>
      Fx.iter (fun k => Fx.seq body
        (Fx.cond (checkCounter i bound start k) (evalReads · bound) fun _ => Fx.ok))
        (List.range (start.2 - start.1).toNat)

theorem counterFx_run (cond : Value) (code : List Statement) (body : Fx) (f : Frame) :
    (counterFx cond code body).run f = runCounter body.run f cond code := by
  unfold counterFx runCounter
  cases counterShape cond code with
  | error => rfl
  | ok p =>
    rcases p with ⟨i, bound⟩
    simp only [Fx.cond, Fx.iter_run, Fx.seq, Fx.ok, bind, Except.bind, pure, Except.pure]

private theorem counterBounds_congr (i : Name) (bound : Value) (f : Frame) (σ : DistState)
    (h : DistState.AgreesOn (evalReads f bound) f.memory σ) :
    evalReads { f with memory := σ } bound = evalReads f bound ∧
    counterBounds i bound { f with memory := σ } = counterBounds i bound f := by
  obtain ⟨he, hr⟩ := eval_congr f σ bound h
  refine ⟨hr, ?_⟩
  unfold counterBounds
  rw [intBound_congr f σ bound he, intBound_congr f σ (.ident i)
    (eval_congr f σ (.ident i) (by simp [DistState.AgreesOn, evalReads])).1]

theorem counterFx_sound {c : Worker} {body : Fx} (h : body.Sound c) (cond : Value)
    (code : List Statement) : (counterFx cond code body).Sound c := by
  unfold counterFx
  split
  · exact Fx.fail_sound _ _
  · rename_i i bound _
    refine Fx.cond_sound (counterBounds_congr i bound) fun start _ =>
      Fx.iter_sound _ fun k _ => Fx.seq_sound h (Fx.cond_sound ?_ fun _ _ => Fx.ok_sound _)
    intro f σ hag
    obtain ⟨hr, hb⟩ := counterBounds_congr i bound f σ hag
    exact ⟨hr, by unfold checkCounter; rw [hb]⟩

/-! ## Statements -/

private theorem execStmt_whileLoop (ctx : Context) (f : Frame) (cond : Value)
    (body : List Statement) :
    execStmt ctx f (.whileLoop cond body) = runCounter (execStmts ctx · body) f cond body := by
  unfold execStmt
  rw [Runtime.runStmt]
  rfl

private theorem execStmt_branch (ctx : Context) (f : Frame) (cond : Value)
    (yes no : List Statement) :
    execStmt ctx f (.branch cond yes no) = (do
      let .boolean b ← eval f cond | throw "expected a boolean condition"
      if b then execStmts ctx f yes else execStmts ctx f no) := by
  unfold execStmt
  rw [Runtime.runStmt]
  rfl

mutual
/-- UNSIGNED (#2596). The executor's statement with its footprints (`execStmt`). -/
noncomputable def stmtFx (ctx : Worker) :
    Statement → (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) → Fx
  | .assign (.variable n) (.call callee args), _ =>
    match ctx.allocs.find? (·.name == n) with
    | some a => allocFx ctx a (callee == `T.alloc_local)
    | none => stepFx (.assign (.variable n) (.call callee args))
  | .invoke n args, lib => invokeFx ctx (.invoke n args) lib
  | .loop bs iter args code, lib =>
    match (Statement.loop bs iter args code).loopForm with
    | .ok l => Fx.cond (loopPlan · l) (planReads · l) fun plan =>
        Fx.iter (fun b => Fx.scope b (stmtsFx ctx code lib)) plan
    | .error e => Fx.fail e
  | .branch cond yes no, lib => Fx.cond (eval · cond) (evalReads · cond) fun
      | .boolean b => if b then stmtsFx ctx yes lib else stmtsFx ctx no lib
      | _ => Fx.fail "expected a boolean condition"
  | .whileLoop cond code, lib => counterFx cond code (stmtsFx ctx code lib)
  | s, _ => stepFx s

/-- UNSIGNED (#2596). A statement list with its footprints (`execStmts`). The library defaults to
`libraryAt` (F10b, #2804). -/
noncomputable def stmtsFx (ctx : Worker) :
    List Statement → (lib : Ops.Library := Ops.libraryAt ctx.mode ctx.support ctx.rounding) → Fx
  | [], _ => Fx.ok
  | s :: ss, lib => Fx.seq (stmtFx ctx s lib) (stmtsFx ctx ss lib)
end


mutual
/-- UNSIGNED (#2596). The footprinted statement runs as the executor does. -/
theorem stmtFx_run (ctx : Context) : ∀ (s : Statement),
    ∀ f, (stmtFx ctx s).run f = execStmt ctx f s
  | .assign dst x, f => by
    cases dst <;> cases x
    all_goals first
      | rfl
      | (simp only [stmtFx, execStmt_assign]; split <;> (rename_i heq; simp only [heq]; rfl))
  | .annotate .., _ => rfl
  | .update .., _ => rfl
  | .invoke .., _ => by rw [execStmt_invoke]; rfl
  | .ret .., _ => rfl
  | .kernel .., _ => rfl
  | .role .., _ => rfl
  | .assertStatic .., _ => rfl
  | .breakLoop, _ => rfl
  | .continueLoop, _ => rfl
  | .whileLoop cond code, f => by
    have hb : (stmtsFx ctx code).run = (execStmts ctx · code) := funext (stmtsFx_run ctx code)
    simp only [stmtFx, execStmt_whileLoop, counterFx_run, hb]
  | .branch cond yes no, f => by
    simp only [stmtFx, execStmt_branch, Fx.cond]
    cases eval f cond with
    | error e => rfl
    | ok r =>
      cases r with
      | boolean b =>
        cases b
        · exact stmtsFx_run ctx no f
        · exact stmtsFx_run ctx yes f
      | _ => rfl
  | .loop bs iter args code, f => by
    have hb : (stmtsFx ctx code).run = (execStmts ctx · code) := funext (stmtsFx_run ctx code)
    simp only [stmtFx, execStmt_loopForm]
    cases (Statement.loop bs iter args code).loopForm with
    | error e => rfl
    | ok l =>
      simp only [Fx.cond, Fx.iter_run, Fx.scope, hb, runLoop_eq, bind, Except.bind]

/-- UNSIGNED (#2596). -/
theorem stmtsFx_run (ctx : Context) : ∀ (ss : List Statement),
    ∀ f, (stmtsFx ctx ss).run f = execStmts ctx f ss
  | [], _ => rfl
  | s :: ss, f => by
    simp only [stmtsFx, Fx.seq, execStmts_cons, stmtFx_run ctx s f]
    cases execStmt ctx f s with
    | error e => rfl
    | ok g => exact stmtsFx_run ctx ss g
end

/-- A CTA excludes local allocations. A thread can see every one of its own allocations. -/
def AllocsScoped (ctx : Worker) : Prop :=
  ∀ a ∈ ctx.allocs, ViewName.Visible ctx.agent (a.addr ctx.cta (ctx.tid.getD 0) 0)

theorem thread_allocsScoped (ctx : Context) (g t : Nat) :
    AllocsScoped ⟨ctx, some (g, t)⟩ := by
  intro a _
  rw [ViewName.visible_iff_accessible]
  cases h : a.form <;> simp [Allocation.addr, h, AllocForm.space, Worker.agent, Worker.tid,
    Accessible, Agent.within, Agent.cta?]

mutual
/-- UNSIGNED (#2596). The footprints of every statement are sound. -/
theorem stmtFx_sound (ctx : Worker) (hk : ContractsSound ctx) (ha : AllocsScoped ctx) :
    ∀ (s : Statement), (stmtFx ctx s).Sound ctx
  | .assign dst x => by
    cases dst <;> cases x
    all_goals first
      | exact stepFx_sound _ _
      | (simp only [stmtFx]
         split
         · rename_i a hfind
           exact allocFx_sound ctx a (ha a (List.mem_of_find?_eq_some hfind)) _
         · exact stepFx_sound _ _)
  | .annotate .. => stepFx_sound _ _
  | .update .. => stepFx_sound _ _
  | .invoke n args => invokeFx_sound ctx hk n args
  | .ret .. => stepFx_sound _ _
  | .kernel .. => stepFx_sound _ _
  | .role .. => stepFx_sound _ _
  | .assertStatic .. => stepFx_sound _ _
  | .breakLoop => stepFx_sound _ _
  | .continueLoop => stepFx_sound _ _
  | .whileLoop cond code => counterFx_sound (stmtsFx_sound ctx hk ha code) cond code
  | .branch cond yes no => by
    refine Fx.cond_sound (fun f σ h => ⟨(eval_congr f σ cond h).2, (eval_congr f σ cond h).1⟩)
      fun r _ => ?_
    cases r with
    | boolean b =>
      cases b
      · exact stmtsFx_sound ctx hk ha no
      · exact stmtsFx_sound ctx hk ha yes
    | _ => exact Fx.fail_sound _ _
  | .loop bs iter args code => by
    simp only [stmtFx]
    split
    · rename_i l _
      refine Fx.cond_sound (fun f σ h => loopPlan_congr f σ l h) fun plan ⟨f, hf⟩ => ?_
      exact Fx.iter_sound plan fun b hb =>
        Fx.scope_sound (loopPlan_integer hf b hb) (stmtsFx_sound ctx hk ha code)
    · exact Fx.fail_sound _ _

/-- UNSIGNED (#2596). -/
theorem stmtsFx_sound (ctx : Worker) (hk : ContractsSound ctx) (ha : AllocsScoped ctx) :
    ∀ (ss : List Statement), (stmtsFx ctx ss).Sound ctx
  | [] => Fx.ok_sound _
  | s :: ss => Fx.seq_sound (stmtFx_sound ctx hk ha s) (stmtsFx_sound ctx hk ha ss)
end


/-! ## The segment -/

/-- Project the worker effect to a segment. The template supplies the lexical frame only. -/
noncomputable def Fx.segment (F : Fx) (ctx : Worker) (f : Frame) : Segment where
  agent := ctx.agent
  run σ := (F.run { f with memory := σ }).toOption.map (·.memory)
  reads σ := F.reads { f with memory := σ }
  writes σ := F.writes { f with memory := σ }

theorem Fx.Sound.segment {F : Fx} {ctx : Worker} (hF : F.Sound ctx)
    (f : Frame) (hs : Scoped ctx.agent f.names) : (F.segment ctx f).FootprintSound := by
  have hok : ∀ σ σ', (F.segment ctx f).run σ = some σ' →
      ∃ g, F.run { f with memory := σ } = .ok g ∧ g.memory = σ' := by
    intro σ σ' h
    simp only [Fx.segment] at h
    cases hr : F.run { f with memory := σ } with
    | error e => simp [hr, Except.toOption] at h
    | ok g => simp only [hr, Except.toOption, Option.map_some, Option.some.injEq] at h; exact ⟨g, rfl, h⟩
  refine ⟨?_, ?_, ?_⟩
  · intro σ σ' h p hp
    obtain ⟨g, hg, rfl⟩ := hok σ σ' h
    exact hF.frame _ g hg p hp
  · intro σ σ' h
    obtain ⟨g, hg, rfl⟩ := hok σ σ' h
    obtain ⟨b, hb⟩ := hF.within { f with memory := σ } g hs hg
    refine ⟨⟨b, hb⟩, fun t ht _ => ?_⟩
    rw [hb]
    refine DistState.sameLocal_setView_ne σ (w := ctx.agent) ?_ b
    rintro rfl
    apply ht
    change ctx.agent.within ctx.agent
    cases ctx.agent <;> simp [Agent.within, Agent.cta?, Agent.rankOf]
  · intro σ₁ σ₂ hag hsl
    obtain ⟨hr, hw', hd⟩ := hF.determine { f with memory := σ₁ } σ₂ hag hsl
    simp only at hr hw' hd
    refine ⟨hr, hw', fun σ₁' h => ?_⟩
    obtain ⟨g, hg, rfl⟩ := hok σ₁ σ₁' h
    obtain ⟨τ, hτ, hagw, hslw⟩ := hd g hg
    refine ⟨τ, ?_, hagw, hslw⟩
    simp only [Fx.segment, hτ, Except.toOption, Option.map_some]


/-- The worker's local statements, cut at the communication boundary. -/
noncomputable def _root_.VeriTile.Dist.Segment.ofTileStmts (ctx : Worker) (f : Frame)
    (code : List Statement) : Segment :=
  (stmtsFx ctx code).segment ctx f

/-- The CTA path still runs the ordinary executor. -/
theorem ofTileStmts_cta_run (ctx : Context) (f : Frame) (code : List Statement) (σ : DistState) :
    (Segment.ofTileStmts ctx f code).run σ =
      (execStmts ctx {f with memory := σ} code).toOption.map (·.memory) :=
  congrArg (fun r => r.toOption.map (·.memory)) (stmtsFx_run ctx code _)

theorem _root_.VeriTile.Dist.Segment.ofTileStmts_footprintSound (ctx : Worker) (f : Frame)
    (code : List Statement) (hk : ContractsSound ctx) (ha : AllocsScoped ctx)
    (hs : Scoped ctx.agent f.names) :
    (Segment.ofTileStmts ctx f code).FootprintSound :=
  (stmtsFx_sound ctx hk ha code).segment f hs

theorem thread_local_private (cta : Cta) (g t u : Nat) (h : u ≠ t) (a : Allocation)
    (hl : a.form.lifetime = .thread) (off : Nat) :
    ¬ ViewName.Visible (.thread cta g u) (a.addr cta t off) := by
  rw [ViewName.visible_iff_accessible]
  cases eq : a.form <;> simp [Allocation.addr, eq, AllocForm.lifetime, AllocForm.space,
    Accessible, h] at hl ⊢

/-! ## The contracts of the library -/

/-- UNSIGNED (#2596). A builder returns sound contracts of the agent it is given. -/
def BuilderSound (B : Ops.Builder) : Prop :=
  ∀ a names c k, B a names c = .ok k → k.Sound ∧ k.agent = a

private theorem ok_of_bind_const {α β : Type} {x : Except String α} {y : Except String β} {k : β}
    (h : (x >>= fun _ => y) = .ok k) : y = .ok k := by
  cases x with
  | error e => cases h
  | ok _ => exact h

private theorem ok_of_bind {α β : Type} {x : Except String α} {K : α → Except String β} {k : β}
    (h : (x >>= K) = .ok k) : ∃ v, K v = .ok k := by
  cases x with
  | error e => cases h
  | ok v => exact ⟨v, h⟩

private theorem pure_ok {α : Type} {x y : α} (h : (pure x : Except String α) = .ok y) : x = y := by
  cases h; rfl

theorem copyBuilder_sound (mode) (R) : BuilderSound (Ops.copyBuilder mode R) := by
  intro a names c k h
  simp only [Ops.copyBuilder] at h
  split at h
  · cases h
  simp only [pure_bind] at h
  obtain ⟨src, h⟩ := ok_of_bind h
  obtain ⟨dst, h⟩ := ok_of_bind h
  split at h
  · cases h
  cases pure_ok h
  exact ⟨Ops.copyContract_sound R a src dst, rfl⟩

theorem gemmBuilder_sound (support : Ops.GemmSupport) : BuilderSound (Ops.gemmBuilder support) := by
  intro a names c k h
  simp only [Ops.gemmBuilder] at h
  obtain ⟨⟨A, allocA⟩, h⟩ := ok_of_bind h
  obtain ⟨⟨B, allocB⟩, h⟩ := ok_of_bind h
  obtain ⟨⟨C, allocC⟩, h⟩ := ok_of_bind h
  obtain ⟨tA, h⟩ := ok_of_bind h
  obtain ⟨tB, h⟩ := ok_of_bind h
  obtain ⟨-, h⟩ := ok_of_bind h
  obtain ⟨cl, h⟩ := ok_of_bind h
  cases pure_ok h
  exact ⟨Ops.gemmContract_sound support a A B C allocA allocB allocC tA tB cl, rfl⟩

theorem reduceBuilder_sound (kind : Ops.ReduceKind) : BuilderSound (Ops.reduceBuilder kind) := by
  intro a names c k h
  simp only [Ops.reduceBuilder] at h
  obtain ⟨src, h⟩ := ok_of_bind h
  obtain ⟨dst, h⟩ := ok_of_bind h
  obtain ⟨dim, h⟩ := ok_of_bind h
  obtain ⟨cl, h⟩ := ok_of_bind h
  cases pure_ok h
  exact ⟨Ops.reduceContract_sound kind a src dst dim cl, rfl⟩

theorem cumsumBuilder_sound : BuilderSound Ops.cumsumBuilder := by
  intro a names c k h
  simp only [Ops.cumsumBuilder] at h
  obtain ⟨src, h⟩ := ok_of_bind h
  split at h
  all_goals obtain ⟨dst, h⟩ := ok_of_bind h
  all_goals obtain ⟨dim, h⟩ := ok_of_bind h
  all_goals obtain ⟨rv, h⟩ := ok_of_bind h
  all_goals cases pure_ok h
  all_goals exact ⟨Ops.cumsumContract_sound a src dst dim rv, rfl⟩

theorem fillBuilder_sound : BuilderSound Ops.fillBuilder := by
  intro a names c k h
  simp only [Ops.fillBuilder] at h
  obtain ⟨buf, h⟩ := ok_of_bind h
  obtain ⟨v, h⟩ := ok_of_bind h
  cases pure_ok h
  exact ⟨Ops.fillContract_sound a buf v, rfl⟩

theorem clearBuilder_sound : BuilderSound Ops.clearBuilder := by
  intro a names c k h
  simp only [Ops.clearBuilder] at h
  obtain ⟨buf, h⟩ := ok_of_bind h
  cases pure_ok h
  exact ⟨Ops.clearContract_sound a buf, rfl⟩

open private scaleBuilder from VeriTile.TileLang.Exec.Library in
private theorem scaleBuilder_sound {B : Ops.Builder} (hB : BuilderSound B) :
    BuilderSound (scaleBuilder B) := by
  intro a names c k h
  apply hB
  simp only [scaleBuilder] at h
  split at h <;> exact ok_of_bind_const h

/-- UNSIGNED (#2804 P6). The warp barrier's local contract changes nothing, so it is sound for
every agent. -/
theorem syncWarpContract_sound (a : Agent) : (Ops.syncWarpContract a).Sound where
  frame σ σ' h p _ := by
    obtain ⟨-, rfl⟩ := (Ops.syncWarpContract a).run_eq_some_iff.1 h; rfl
  confined σ σ' h := by
    obtain ⟨-, rfl⟩ := (Ops.syncWarpContract a).run_eq_some_iff.1 h
    exact ⟨⟨σ.view a, (DistState.setView_view σ a).symm⟩, fun _ _ _ => rfl⟩
  reads_determine σ₁ σ₂ _ hl := by
    refine ⟨rfl, rfl, fun σ₁' h => ?_⟩
    obtain ⟨-, rfl⟩ := (Ops.syncWarpContract a).run_eq_some_iff.1 h
    exact ⟨σ₂, (Ops.syncWarpContract a).run_eq_some_of_pre trivial,
      fun _ h => by simp [Ops.Contract.segment, Ops.syncWarpContract] at h, hl⟩

/-- UNSIGNED (#2596). Every entry of the pinned library builds sound contracts. -/
theorem libraryAt_sound (mode) (support : Ops.GemmSupport) (R)
    (n) (B : Ops.Builder) (h : Ops.libraryAt mode support R n = some B) : BuilderSound B := by
  have hlib : ∀ B, (Ops.gemmLibrary support n <|> Ops.reduceLibrary n) = some B → BuilderSound B := by
    intro B hB
    cases hg : Ops.gemmLibrary support n with
    | some G =>
      rw [hg] at hB; cases hB
      unfold Ops.gemmLibrary at hg; split at hg <;> cases hg
      exact gemmBuilder_sound support
    | none =>
      rw [hg] at hB
      change Ops.reduceLibrary n = some B at hB
      unfold Ops.reduceLibrary at hB
      split at hB <;> cases hB
      all_goals first
        | exact reduceBuilder_sound _
        | exact cumsumBuilder_sound
        | exact fillBuilder_sound
        | exact clearBuilder_sound
  unfold Ops.libraryAt at h
  split at h
  · cases h; exact copyBuilder_sound mode R
  · cases h
    intro a _ _ k hk
    cases hk
    exact ⟨syncWarpContract_sound a, rfl⟩
  · cases hb : (Ops.gemmLibrary support n <|> Ops.reduceLibrary n) with
    | none => rw [hb] at h; cases h
    | some G =>
      rw [hb] at h
      cases h
      split
      · exact scaleBuilder_sound (hlib G hb)
      · exact hlib G hb

/-- UNSIGNED (#2596). The executor's contracts are sound in every context. -/
theorem contractsSound (ctx : Worker) : ContractsSound ctx := by
  intro f s k h
  simp only [contractFor] at h
  obtain ⟨call, h⟩ := ok_of_bind h
  split at h
  · rename_i B hB
    exact libraryAt_sound ctx.mode ctx.support ctx.rounding _ B hB ctx.agent f.names call k h
  · cases h

/-- No allocation-visibility premise is needed for a thread. -/
theorem thread_footprintSound (ctx : Context) (g t : Nat) (f : Frame) (code : List Statement)
    (hs : Scoped (.thread ctx.cta g t) f.names) :
    (Segment.ofTileStmts ⟨ctx, some (g, t)⟩ f code).FootprintSound :=
  Segment.ofTileStmts_footprintSound _ _ _ (contractsSound _) (thread_allocsScoped ctx g t) hs

end VeriTile.TileLang.Exec
