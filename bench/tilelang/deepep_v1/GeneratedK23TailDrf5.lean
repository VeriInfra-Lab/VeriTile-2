import bench.tilelang.deepep_v1.GeneratedK23TailDrf4

/-! # #2597 K23, round 94 B: the CTA 0 read footprint, `K23Cta0Reads` proved

UNSIGNED, CANDIDATE, NO CLAIM. Every declaration here is new; no earlier statement, signed text,
frozen definition, ledger value or limits state changes. No core file changes: the read
counterpart of the name-level store footprint of `WriteFootprint.lean` lives in this file.

**Read names.** `rdNV`, `rdNS`, `rdNL`: computable; the buffer names a value, statement or list
may load through (`.index n _` at any depth, the coordinates of an indexed target, the header
values of a loop and the bound of a counter loop). They mirror `Expr.evalReads` and
`Expr.stepReads`. A call's operand heads are already `storeNames`.

**Reads at the statement and walk level.** `stmtFx_rdR` (every statement), `walk_rdR` (the walk
of a cursor): in a frame whose buffers bound to names of `N` lie in `Q` (`StoreHome N Q`), code
whose store and read names lie in `N` loads only cells in `Q`. Tile-call contracts are covered
for every builder of `Ops.threadLibraryAt` (`threadLibraryAt_contractsRd`).

**Continuations.** `program_next_rdR`: every continuation of a cut at cursor `p` reads only
through names `p.todo` reads through (the read twin of `Unroll.program_next_todo`).

**K23.** `genK23_reach0R`: every reachable state of a CTA 0 thread is its start or a cursor whose
code stores and reads only through names of `N0`, bound to own-rank buffers outside
`channel_prefix_matrix` and `is_token_in_rank`. `genK23_cta0Reads` proves `K23Cta0Reads`.
-/

set_option linter.unusedSimpArgs false

namespace VeriTile.Bench.DeepEP.GeneratedK23
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Exec VeriTile.TileLang.Scale
open VeriTile.Bench.DeepEP.ReachWrap

/-! ## Read names -/

mutual
/-- Round 94. The buffer names a value may load through (mirrors `Expr.evalReads`). -/
def rdNV : Value → List Name
  | .index n coords => n :: rdNI coords
  | .neg x => rdNV x
  | .not x => rdNV x
  | .binary _ x y => rdNV x ++ rdNV y
  | .conditional a b c => rdNV a ++ rdNV b ++ rdNV c
  | .call _ args => rdNA args
  | _ => []

def rdNA : List Argument → List Name
  | [] => []
  | .pos v :: as => rdNV v ++ rdNA as
  | .keyword _ v :: as => rdNV v ++ rdNA as

def rdNI : List Index → List Name
  | [] => []
  | .atIndex x :: xs => rdNV x ++ rdNI xs
  | .slice lo hi :: xs => rdNO lo ++ rdNO hi ++ rdNI xs

def rdNO : Option Value → List Name
  | none => []
  | some x => rdNV x
end

/-- Round 94. The names an assignment target loads through: its coordinates. -/
def rdNP : Place → List Name
  | .index _ cs => rdNI cs
  | _ => []

/-- Round 94. The names an update target loads through: the buffer and its coordinates. -/
def rdNU : Place → List Name
  | .index n cs => n :: rdNI cs
  | _ => []

/-- Round 94. The components of a tuple value (a tuple assignment loads them). -/
def rdNT : Value → List Name
  | .tuple xs => rdNA (xs.map .pos)
  | _ => []

/-- Round 94. The names a loop header loads through, from its elaborated form. -/
def loopRdN (s : Statement) : List Name :=
  match s.loopForm with
  | .ok l => (loopValues l).flatMap rdNV
  | .error _ => []

mutual
/-- Round 94. The buffer names a statement may load through (mirrors `Expr.stepReads`, plus the
nested code, loop headers and branch conditions). -/
def rdNS : Statement → List Name
  | .assign dst x => rdNP dst ++ (rdNV x ++ rdNT x)
  | .update dst _ x => rdNU dst ++ rdNV x
  | .invoke _ args => rdNA args
  | .branch c yes no => rdNV c ++ (rdNL yes ++ rdNL no)
  | .loop bs it args body => loopRdN (.loop bs it args body) ++ rdNL body
  | .whileLoop c body => rdNV c ++ rdNL body
  | .kernel _ _ body => rdNL body
  | .role _ body => rdNL body
  | _ => []

def rdNL : List Statement → List Name
  | [] => []
  | s :: ss => rdNS s ++ rdNL ss
end

theorem rdNL_append (l m : List Statement) : rdNL (l ++ m) = rdNL l ++ rdNL m := by
  induction l with
  | nil => rfl
  | cons s ss ih => simp [rdNL, ih]

theorem rdNL_tail {s : Statement} {l : List Statement} {N : List Name} (h : rdNL (s :: l) ⊆ N) :
    rdNL l ⊆ N := fun _ hm => h (by simp [rdNL, hm])

theorem rdNL_head {s : Statement} {l : List Statement} {N : List Name} (h : rdNL (s :: l) ⊆ N) :
    rdNS s ⊆ N := fun _ hm => h (by simp [rdNL, hm])

theorem rdNL_takeWhile (q : Statement → Bool) : ∀ l : List Statement, rdNL (l.takeWhile q) ⊆ rdNL l
  | [] => fun _ h => h
  | s :: ss => by
    simp only [List.takeWhile]
    split
    · intro x hx
      simp only [rdNL, List.mem_append] at hx ⊢
      rcases hx with hx | hx
      · exact .inl hx
      · exact .inr (rdNL_takeWhile q ss hx)
    · intro x hx; simp [rdNL] at hx

theorem rdNL_dropWhile (q : Statement → Bool) : ∀ l : List Statement, rdNL (l.dropWhile q) ⊆ rdNL l
  | [] => fun _ h => h
  | s :: ss => by
    simp only [List.dropWhile]
    split
    · intro x hx
      simp only [rdNL, List.mem_append]
      exact .inr (rdNL_dropWhile q ss hx)
    · exact fun _ h => h

/-! ## Values and expression statements -/

section
variable {N : List Name} {Q : Addr → Prop}

theorem argReads_rdR {f : Expr.Frame} : ∀ (args : List Argument),
    (∀ x : Value, sizeOf x < sizeOf args → rdNV x ⊆ N → ∀ p ∈ Expr.evalReads f x, Q p) →
    rdNA args ⊆ N → ∀ p ∈ Expr.argReads f args, Q p
  | [], _, _, p, hp => by simp [Expr.argReads] at hp
  | .pos x :: as, ih, hn, p, hp => by
    simp only [Expr.argReads, Set.mem_union] at hp
    rcases hp with hp | hp
    · exact ih x (by simp; omega) (fun _ h => hn (by simp [rdNA, h])) p hp
    · exact argReads_rdR as (fun y hy => ih y (by simp; omega)) (fun _ h => hn (by simp [rdNA, h])) p hp
  | .keyword k x :: as, ih, hn, p, hp => by
    simp only [Expr.argReads, Set.mem_union] at hp
    rcases hp with hp | hp
    · exact ih x (by simp; omega) (fun _ h => hn (by simp [rdNA, h])) p hp
    · exact argReads_rdR as (fun y hy => ih y (by simp; omega)) (fun _ h => hn (by simp [rdNA, h])) p hp

theorem indexReads_rdR {f : Expr.Frame} : ∀ (coords : List Index),
    (∀ x : Value, sizeOf x < sizeOf coords → rdNV x ⊆ N → ∀ p ∈ Expr.evalReads f x, Q p) →
    rdNI coords ⊆ N → ∀ p ∈ Expr.indexReads f coords, Q p
  | [], _, _, p, hp => by simp [Expr.indexReads] at hp
  | .atIndex x :: xs, ih, hn, p, hp => by
    simp only [Expr.indexReads, Set.mem_union] at hp
    rcases hp with hp | hp
    · exact ih x (by simp; omega) (fun _ h => hn (by simp [rdNI, h])) p hp
    · exact indexReads_rdR xs (fun y hy => ih y (by simp; omega)) (fun _ h => hn (by simp [rdNI, h])) p hp
  | .slice lo hi :: xs, ih, hn, p, hp => by
    simp only [Expr.indexReads, Set.mem_union] at hp
    rcases hp with (hp | hp) | hp
    · cases lo with
      | none => simp [Expr.optReads] at hp
      | some x => exact ih x (by simp; omega) (fun _ h => hn (by simp [rdNI, rdNO, h])) p hp
    · cases hi with
      | none => simp [Expr.optReads] at hp
      | some x => exact ih x (by simp; omega) (fun _ h => hn (by simp [rdNI, rdNO, h])) p hp
    · exact indexReads_rdR xs (fun y hy => ih y (by simp; omega)) (fun _ h => hn (by simp [rdNI, h])) p hp

/-- Round 94. **An expression loads only `Q` cells** in a `StoreHome N Q` frame when every name it
loads through is in `N`. -/
theorem evalReads_rdR (hQ : BaseClosed Q) {f : Expr.Frame} (hs : StoreHome N Q f.names) :
    ∀ (v : Value), rdNV v ⊆ N → ∀ p ∈ Expr.evalReads f v, Q p := by
  intro v
  induction hn : sizeOf v using Nat.strong_induction_on generalizing v with
  | _ n ih =>
  have ih' : ∀ w, sizeOf w < sizeOf v → rdNV w ⊆ N → ∀ p ∈ Expr.evalReads f w, Q p :=
    fun w hw => ih _ (hn ▸ hw) w rfl
  clear ih hn
  intro hN p hp
  cases v
  case index m coords =>
    simp only [Expr.evalReads, Set.mem_union] at hp
    rcases hp with hp | hp
    · exact indexReads_rdR coords (fun x hx => ih' x (by simp; omega)) (fun _ h => hN (by simp [rdNV, h])) p hp
    · exact indexCell_store hQ hs (hN (by simp [rdNV])) hp
  case neg x => exact ih' x (by simp) (fun _ h => hN (by simp [rdNV, h])) p hp
  case «not» x => exact ih' x (by simp) (fun _ h => hN (by simp [rdNV, h])) p hp
  case binary o x y =>
    simp only [Expr.evalReads, Set.mem_union] at hp
    rcases hp with hp | hp
    · exact ih' x (by simp; omega) (fun _ h => hN (by simp [rdNV, h])) p hp
    · exact ih' y (by simp) (fun _ h => hN (by simp [rdNV, h])) p hp
  case conditional x y z =>
    simp only [Expr.evalReads, Set.mem_union] at hp
    rcases hp with (hp | hp) | hp
    · exact ih' x (by simp; omega) (fun _ h => hN (by simp [rdNV, h])) p hp
    · exact ih' y (by simp; omega) (fun _ h => hN (by simp [rdNV, h])) p hp
    · exact ih' z (by simp) (fun _ h => hN (by simp [rdNV, h])) p hp
  case call c args =>
    exact argReads_rdR args (fun x hx => ih' x (by simp; omega)) (fun _ h => hN (by simp [rdNV, h])) p hp
  all_goals simp [Expr.evalReads] at hp

theorem argReads_rdR' (hQ : BaseClosed Q) {f : Expr.Frame} (hs : StoreHome N Q f.names)
    (args : List Argument) (hn : rdNA args ⊆ N) : ∀ p ∈ Expr.argReads f args, Q p :=
  argReads_rdR args (fun x _ => evalReads_rdR hQ hs x) hn

theorem indexReads_rdR' (hQ : BaseClosed Q) {f : Expr.Frame} (hs : StoreHome N Q f.names)
    (cs : List Index) (hn : rdNI cs ⊆ N) : ∀ p ∈ Expr.indexReads f cs, Q p :=
  indexReads_rdR cs (fun x _ => evalReads_rdR hQ hs x) hn

/-- Round 94. **An expression statement loads only `Q` cells.** -/
theorem stepReads_rdR (hQ : BaseClosed Q) {f : Expr.Frame} (hs : StoreHome N Q f.names) (s : Statement)
    (hN : s.storeNames ⊆ N) (hR : rdNS s ⊆ N) : ∀ p ∈ Expr.stepReads f s, Q p := by
  intro p hp
  have E := evalReads_rdR hQ hs
  have A := argReads_rdR' hQ hs
  have I := indexReads_rdR' hQ hs
  cases s with
  | assign dst x =>
    cases dst with
    | index n cs =>
      simp only [Expr.stepReads, Set.mem_union] at hp
      rcases hp with hp | hp
      · exact E x (fun _ h => hR (by simp [rdNS, h])) p hp
      · exact I cs (fun _ h => hR (by simp [rdNS, rdNP, h])) p hp
    | «variable» n =>
      cases x <;> simp only [Expr.stepReads] at hp <;> exact E _ (fun _ h => hR (by simp [rdNS, h])) p hp
    | unpack ns =>
      cases x
      case tuple xs =>
        simp only [Expr.stepReads] at hp
        exact A _ (fun _ h => hR (by simp [rdNS, rdNT, h])) p hp
      all_goals simp only [Expr.stepReads] at hp
      all_goals exact E _ (fun _ h => hR (by simp [rdNS, h])) p hp
  | update dst o x =>
    cases dst with
    | index n cs =>
      simp only [Expr.stepReads, Set.mem_union] at hp
      rcases hp with hp | hp
      · exact E x (fun _ h => hR (by simp [rdNS, h])) p hp
      · exact E (.index n cs) (fun _ h => hR (by simp [rdNS, rdNU, rdNV] at h ⊢; tauto)) p hp
    | «variable» n =>
      simp only [Expr.stepReads] at hp
      exact E x (fun _ h => hR (by simp [rdNS, h])) p hp
    | unpack ns =>
      simp only [Expr.stepReads] at hp
      exact E x (fun _ h => hR (by simp [rdNS, h])) p hp
  | _ => simp [Expr.stepReads] at hp

end

/-! ## Statements -/

namespace FxRd
variable {N : List Name} {Q : Addr → Prop}

theorem fail (e : String) : FxRd N Q (Fx.fail e) := ⟨FxStores.fail e, fun _ _ p hp => by simp [Fx.fail] at hp⟩

end FxRd

/-- Round 94. Named premise: every contract built with `lib` for a statement whose store names
lie in `N`, in a `StoreHome N Q` frame, reads only cells in `Q`. -/
def ContractsRd (N : List Name) (Q : Addr → Prop) (ctx : Worker) (lib : Ops.Library) : Prop :=
  ∀ f s k, StoreHome N Q f.names → s.storeNames ⊆ N →
    contractFor ctx.toContext f s ctx.agent lib = .ok k → ∀ σ, ∀ p ∈ k.reads σ, Q p

/-- Round 94. A builder whose contracts read only `Q` cells when its operands name `Q` buffers. -/
def BuilderRd (Q : Addr → Prop) (a : Agent) (B : Ops.Builder) : Prop :=
  ∀ names c k, OperandsStore Q names c → B a names c = .ok k → ∀ σ, ∀ p ∈ k.reads σ, Q p

section
variable {N : List Name} {Q : Addr → Prop}

theorem contractsRd_of_builders {ctx : Worker} {lib : Ops.Library}
    (h : ∀ n B, lib n = some B → BuilderRd Q ctx.agent B) : ContractsRd N Q ctx lib := by
  intro f s k hs hN hk
  simp only [contractFor] at hk
  obtain ⟨call, hc, hk⟩ := Expr.bind_ok hk
  split at hk
  · rename_i B hB
    exact h _ B hB f.names call k (operandsStore_of_tileOpAt hs hN hc) hk
  · cases hk

theorem invokeFx_rdR {ctx : Worker} {lib : Ops.Library} (hk : ContractsStore N Q ctx lib)
    (hr : ContractsRd N Q ctx lib) (n : Name) (args : List Argument)
    (hN : (Statement.invoke n args).storeNames ⊆ N) : FxRd N Q (invokeFx ctx (.invoke n args) lib) where
  stores := invokeFx_stores hk n args hN
  reads f h p hp := by
    simp only [invokeFx] at hp
    split at hp
    · rename_i k hkb; exact hr f _ k h hN hkb f.memory p hp
    · simp at hp

theorem counterShape_cond {c : Value} {code : List Statement} {i : Name} {b : Value}
    (h : counterShape c code = .ok (i, b)) : c = .binary .lt (.ident i) b := by
  unfold counterShape at h
  simp only [bind, Except.bind, pure, Except.pure] at h
  repeat' split at h
  all_goals first | (cases h; done) | skip
  all_goals (try simp only [Except.ok.injEq, Prod.mk.injEq] at h)
  all_goals (try (obtain ⟨rfl, rfl⟩ := h; rfl))

theorem counter_rdR (hQ : BaseClosed Q) {body : Fx} (h : FxRd N Q body) (c : Value) (code : List Statement)
    (hc : rdNV c ⊆ N) : FxRd N Q (counterFx c code body) := by
  unfold counterFx
  split
  · exact FxRd.fail _
  · rename_i i bound hsh
    have hb : ∀ f, StoreHome N Q f.names → ∀ p ∈ Expr.evalReads f bound, Q p := fun f hs =>
      evalReads_rdR hQ hs bound (fun _ hm => hc (by rw [counterShape_cond hsh]; simp [rdNV, hm]))
    exact FxRd.cond hb fun _ _ => FxRd.iter _ fun _ _ => FxRd.seq h (FxRd.cond hb fun _ _ => FxRd.ok)

theorem allocFx_rdR (hL : ∀ p : Addr, (∀ q, p.space ≠ .global q) → Q p) (ctx : Worker) (alloc : Allocation) :
    FxRd N Q (allocFx ctx alloc) := ⟨allocFx_stores hL ctx alloc, fun _ _ p hp => by simp [allocFx] at hp⟩

theorem planReads_rdR (hQ : BaseClosed Q) {f : Expr.Frame} (hs : StoreHome N Q f.names) {s : Statement}
    {l : LoopForm} (hl : s.loopForm = .ok l) (hR : loopRdN s ⊆ N) : ∀ p ∈ planReads f l, Q p := by
  intro p hp
  obtain ⟨v, hv, hp⟩ := hp
  refine evalReads_rdR hQ hs v (fun _ hm => hR ?_) p hp
  unfold loopRdN
  rw [hl]
  exact List.mem_flatMap.2 ⟨v, hv, hm⟩

mutual
/-- Round 94. **Every statement whose store and read names lie in `N` keeps `StoreHome N Q` and
loads only `Q` cells**, given the contract premises. -/
theorem stmtFx_rdR (hQ : BaseClosed Q) (hL : ∀ p : Addr, (∀ q, p.space ≠ .global q) → Q p)
    (ctx : Worker) {lib : Ops.Library} (hk : ContractsStore N Q ctx lib) (hr : ContractsRd N Q ctx lib) :
    ∀ (s : Statement), s.storeNames ⊆ N → rdNS s ⊆ N → FxRd N Q (stmtFx ctx s lib)
  | .assign dst x, hN, hR => by
    have st : FxRd N Q (stepFx (.assign dst x)) :=
      FxRd.step hQ _ hN fun f hf => stepReads_rdR hQ hf _ hN hR
    cases dst <;> cases x
    all_goals first
      | exact st
      | (simp only [stmtFx]
         split
         · exact allocFx_rdR hL ctx _
         · exact st)
  | .annotate .., hN, hR => FxRd.step hQ _ hN fun f hf => stepReads_rdR hQ hf _ hN hR
  | .update .., hN, hR => FxRd.step hQ _ hN fun f hf => stepReads_rdR hQ hf _ hN hR
  | .invoke n args, hN, _ => invokeFx_rdR hk hr n args hN
  | .ret .., hN, hR => FxRd.step hQ _ hN fun f hf => stepReads_rdR hQ hf _ hN hR
  | .kernel .., hN, _ => rd_step0 hQ _ (fun _ h => by simp [Statement.storeNames] at h ⊢; exact hN h)
      fun f => by simp [Expr.stepReads]
  | .role .., hN, _ => rd_step0 hQ _ (fun _ h => by simp [Statement.storeNames] at h ⊢; exact hN h)
      fun f => by simp [Expr.stepReads]
  | .assertStatic .., hN, hR => FxRd.step hQ _ hN fun f hf => stepReads_rdR hQ hf _ hN hR
  | .breakLoop, hN, hR => FxRd.step hQ _ hN fun f hf => stepReads_rdR hQ hf _ hN hR
  | .continueLoop, hN, hR => FxRd.step hQ _ hN fun f hf => stepReads_rdR hQ hf _ hN hR
  | .whileLoop cv code, hN, hR =>
    counter_rdR hQ (stmtsFx_rdR hQ hL ctx hk hr code
      (fun _ h => hN (by simpa [Statement.storeNames] using h)) (fun _ h => hR (by simp [rdNS, h])))
      cv code (fun _ h => hR (by simp [rdNS, h]))
  | .branch c yes no, hN, hR => by
    refine FxRd.cond (fun f hs => evalReads_rdR hQ hs c (fun _ h => hR (by simp [rdNS, h]))) fun r _ => ?_
    cases r with
    | boolean b =>
      cases b
      · exact stmtsFx_rdR hQ hL ctx hk hr no
          (fun _ h => hN (by simp [Statement.storeNames, h])) (fun _ h => hR (by simp [rdNS, h]))
      · exact stmtsFx_rdR hQ hL ctx hk hr yes
          (fun _ h => hN (by simp [Statement.storeNames, h])) (fun _ h => hR (by simp [rdNS, h]))
    | _ => exact FxRd.fail _
  | .loop bs iter args code, hN, hR => by
    simp only [stmtFx]
    split
    · rename_i l hl
      refine FxRd.cond (fun f hs => planReads_rdR hQ hs hl (fun _ h => hR (by simp [rdNS, h])))
        fun plan ⟨f, hf⟩ => ?_
      exact FxRd.iter plan fun b hb =>
        FxRd.scope (loopPlan_integer hf b hb)
          (stmtsFx_rdR hQ hL ctx hk hr code (fun _ h => hN (by simpa [Statement.storeNames] using h))
            (fun _ h => hR (by simp [rdNS, h])))
    · exact FxRd.fail _

/-- Round 94. Statement lists. -/
theorem stmtsFx_rdR (hQ : BaseClosed Q) (hL : ∀ p : Addr, (∀ q, p.space ≠ .global q) → Q p)
    (ctx : Worker) {lib : Ops.Library} (hk : ContractsStore N Q ctx lib) (hr : ContractsRd N Q ctx lib) :
    ∀ (ss : List Statement), Statement.storeNamesL ss ⊆ N → rdNL ss ⊆ N → FxRd N Q (stmtsFx ctx ss lib)
  | [], _, _ => FxRd.ok
  | s :: ss, hN, hR =>
    FxRd.seq (stmtFx_rdR hQ hL ctx hk hr s (fun _ h => hN (by simp [Statement.storeNamesL, h]))
        (rdNL_head hR))
      (stmtsFx_rdR hQ hL ctx hk hr ss (fun _ h => hN (by simp [Statement.storeNamesL, h])) (rdNL_tail hR))
end

end

/-! ## Builders: contracts read only their named operands -/

section
variable {Q : Addr → Prop} {a : Agent}

theorem wc_rdR {ag : Agent} {ok : Prop} [Decidable ok] {R W : Set Addr}
    {g : (Addr → VeriTile.Triton.MemCell) → Addr → VeriTile.Triton.MemCell}
    (hR : ∀ p ∈ R, Q p) (σ : DistState) : ∀ p ∈ (Ops.writeContract ag ok R W g).reads σ, Q p :=
  fun p hp => hR p hp

theorem upd_rdR {ι : Type} {ag : Agent} {pre : Prop} [Decidable pre] {R : Set Addr}
    {js : List ι} {dst : ι → Addr} {val : DistState → ι → VeriTile.Triton.MemCell}
    (hR : ∀ p ∈ R, Q p) (σ : DistState) : ∀ p ∈ (Ops.Contract.update ag pre R js dst val).reads σ, Q p :=
  fun p hp => hR p hp

theorem threadFillFor_rdR {plan : Ops.FillPlan} {buffer : Expr.Region}
    {value : VeriTile.Triton.MemCell} {k : Ops.Contract}
    (h : Ops.threadFillFor plan a buffer value = .ok k) (σ : DistState) : ∀ p ∈ k.reads σ, Q p := by
  unfold Ops.threadFillFor at h
  split at h <;> cases h
  all_goals exact wc_rdR (by simp) σ

open private regionOperand fillValue from VeriTile.TileLang.Ops.Reduce in
theorem threadFillBuilder_rdR (plan : Ops.FillPlan) : BuilderRd Q a (Ops.threadFillBuilder plan) := by
  intro names c k ho h
  simp only [Ops.threadFillBuilder] at h
  obtain ⟨buf, hbuf, h⟩ := Expr.bind_ok h
  obtain ⟨_, -, h⟩ := Expr.bind_ok h
  exact threadFillFor_rdR h

open private regionOperand from VeriTile.TileLang.Ops.Reduce in
theorem threadClearBuilder_rdR (plan : Ops.FillPlan) : BuilderRd Q a (Ops.threadClearBuilder plan) := by
  intro names c k ho h
  simp only [Ops.threadClearBuilder] at h
  obtain ⟨buf, hbuf, h⟩ := Expr.bind_ok h
  exact threadFillFor_rdR h

theorem copyBuilder_rdR (hQ : BaseClosed Q) (mode : TileLang.Mode) (R : VeriTile.Triton.RoundingModel) :
    BuilderRd Q a (Ops.copyBuilder mode R) := by
  intro names c k ho h
  simp only [Ops.copyBuilder] at h
  split at h
  · cases h
  simp only [pure_bind] at h
  obtain ⟨src, hsrc, h⟩ := Expr.bind_ok h
  obtain ⟨dst, hdst, h⟩ := Expr.bind_ok h
  split at h
  · cases h
  cases h
  exact upd_rdR (fun p hp => cells_store hQ (operand_base hQ ho (copySide_from hsrc)) hp)

theorem threadCopyBuilder_rdR (hQ : BaseClosed Q) (plan : Ops.FillPlan) (mode : TileLang.Mode)
    (R : VeriTile.Triton.RoundingModel) : BuilderRd Q a (Ops.threadCopyBuilder plan mode R) := by
  intro names c k ho h
  simp only [Ops.threadCopyBuilder] at h
  obtain ⟨src, hsrc, h⟩ := Expr.bind_ok h
  obtain ⟨dst, hdst, h⟩ := Expr.bind_ok h
  split at h
  · obtain ⟨_, -, h⟩ := Expr.bind_ok h
    cases h
    refine upd_rdR (fun p hp => ?_)
    obtain ⟨j, -, rfl⟩ := hp
    exact addrAt_store hQ (operand_base hQ ho (copySide_from hsrc)) _
  · split at h
    · cases h
    · split at h
      · cases h
      · exact copyBuilder_rdR hQ mode R names c k ho h

theorem syncWarp_rdR : BuilderRd Q a fun a _ _ => .ok (Ops.syncWarpContract a) := by
  intro names c k _ h σ p hp
  cases h
  simp [Ops.syncWarpContract] at hp

theorem gemmBuilder_rdR (hQ : BaseClosed Q) (support : Ops.GemmSupport) :
    BuilderRd Q a (Ops.gemmBuilder support) := by
  intro names c k ho h
  simp only [Ops.gemmBuilder] at h
  obtain ⟨⟨A, _⟩, hA, h⟩ := Expr.bind_ok h
  obtain ⟨⟨B, _⟩, hB, h⟩ := Expr.bind_ok h
  obtain ⟨⟨C, _⟩, hC, h⟩ := Expr.bind_ok h
  obtain ⟨_, -, h⟩ := Expr.bind_ok h
  obtain ⟨_, -, h⟩ := Expr.bind_ok h
  obtain ⟨_, -, h⟩ := Expr.bind_ok h
  obtain ⟨_, -, h⟩ := Expr.bind_ok h
  cases h
  have hA := operand_base hQ ho (gemmOperand_from hA)
  have hB := operand_base hQ ho (gemmOperand_from hB)
  have hC := operand_base hQ ho (gemmOperand_from hC)
  refine upd_rdR (fun p hp => ?_)
  rcases hp with (hp | hp) | hp
  · exact cells_store hQ hA hp
  · exact cells_store hQ hB hp
  · exact cells_store hQ hC hp

open private regionOperand from VeriTile.TileLang.Ops.Reduce in
theorem reduceBuilder_rdR (hQ : BaseClosed Q) (kind : Ops.ReduceKind) :
    BuilderRd Q a (Ops.reduceBuilder kind) := by
  intro names c k ho h
  simp only [Ops.reduceBuilder] at h
  obtain ⟨src, hsrc, h⟩ := Expr.bind_ok h
  obtain ⟨dst, hdst, h⟩ := Expr.bind_ok h
  obtain ⟨_, -, h⟩ := Expr.bind_ok h
  obtain ⟨_, -, h⟩ := Expr.bind_ok h
  cases h
  have hsrc := operand_base hQ ho (regionOperand_from hsrc)
  have hdst := operand_base hQ ho (regionOperand_from hdst)
  refine wc_rdR (fun p hp => ?_)
  obtain ⟨o, -, ⟨j, -, rfl⟩ | ⟨-, rfl⟩⟩ := hp
  · exact pointAddr_store hQ hsrc _
  · exact pointAddr_store hQ hdst _

open private regionOperand from VeriTile.TileLang.Ops.Reduce in
theorem cumsumBuilder_rdR (hQ : BaseClosed Q) : BuilderRd Q a Ops.cumsumBuilder := by
  intro names c k ho h
  simp only [Ops.cumsumBuilder] at h
  obtain ⟨src, hsrc, h⟩ := Expr.bind_ok h
  have hsrc := operand_base hQ ho (regionOperand_from hsrc)
  split at h
  all_goals
    obtain ⟨dst, hdst, h⟩ := Expr.bind_ok h
    obtain ⟨_, -, h⟩ := Expr.bind_ok h
    obtain ⟨_, -, h⟩ := Expr.bind_ok h
    cases h
  · refine wc_rdR (fun p hp => ?_)
    obtain ⟨o, -, j, -, rfl⟩ := hp
    exact pointAddr_store hQ hsrc _
  · refine wc_rdR (fun p hp => ?_)
    obtain ⟨o, -, j, -, rfl⟩ := hp
    exact pointAddr_store hQ hsrc _

open private regionOperand fillValue from VeriTile.TileLang.Ops.Reduce in
theorem fillBuilder_rdR : BuilderRd Q a Ops.fillBuilder := by
  intro names c k ho h
  simp only [Ops.fillBuilder] at h
  obtain ⟨buf, hbuf, h⟩ := Expr.bind_ok h
  obtain ⟨_, -, h⟩ := Expr.bind_ok h
  cases h
  exact wc_rdR (by simp)

open private regionOperand from VeriTile.TileLang.Ops.Reduce in
theorem clearBuilder_rdR : BuilderRd Q a Ops.clearBuilder := by
  intro names c k ho h
  simp only [Ops.clearBuilder] at h
  obtain ⟨buf, hbuf, h⟩ := Expr.bind_ok h
  cases h
  unfold Ops.clearContract
  exact wc_rdR (by simp)

private theorem ok_of_bind_constR {α β : Type} {x : Except String α} {y : Except String β} {k : β}
    (h : (x >>= fun _ => y) = .ok k) : y = .ok k := by
  cases x with
  | error e => cases h
  | ok _ => exact h

open private scaleBuilder from VeriTile.TileLang.Exec.Library in
theorem scaleBuilder_rdR {B : Ops.Builder} (hB : BuilderRd Q a B) : BuilderRd Q a (scaleBuilder B) := by
  intro names c k ho h
  apply hB names c k ho
  simp only [scaleBuilder] at h
  split at h <;> exact ok_of_bind_constR h

theorem libraryAt_builderRd (hQ : BaseClosed Q) (mode : TileLang.Mode) (support : Ops.GemmSupport)
    (R : VeriTile.Triton.RoundingModel) (n : Name) (B : Ops.Builder)
    (h : Ops.libraryAt mode support R n = some B) : BuilderRd Q a B := by
  have hlib : ∀ B, (Ops.gemmLibrary support n <|> Ops.reduceLibrary n) = some B → BuilderRd Q a B := by
    intro B hB
    cases hg : Ops.gemmLibrary support n with
    | some G =>
      rw [hg] at hB; cases hB
      unfold Ops.gemmLibrary at hg; split at hg <;> cases hg
      exact gemmBuilder_rdR hQ support
    | none =>
      rw [hg] at hB
      change Ops.reduceLibrary n = some B at hB
      unfold Ops.reduceLibrary at hB
      split at hB <;> cases hB
      all_goals first
        | exact reduceBuilder_rdR hQ _
        | exact cumsumBuilder_rdR hQ
        | exact fillBuilder_rdR
        | exact clearBuilder_rdR
  unfold Ops.libraryAt at h
  split at h
  · cases h; exact copyBuilder_rdR hQ mode R
  · cases h; exact syncWarp_rdR
  · cases hb : (Ops.gemmLibrary support n <|> Ops.reduceLibrary n) with
    | none => rw [hb] at h; cases h
    | some G =>
      rw [hb] at h
      cases h
      split
      · exact scaleBuilder_rdR (hlib G hb)
      · exact hlib G hb

theorem threadLibraryAt_builderRd (hQ : BaseClosed Q) (mode : TileLang.Mode) (support : Ops.GemmSupport)
    (R : VeriTile.Triton.RoundingModel) (plan : Ops.FillPlan) (n : Name) (B : Ops.Builder)
    (h : Ops.threadLibraryAt mode support R plan n = some B) : BuilderRd Q a B := by
  unfold Ops.threadLibraryAt at h
  split at h
  · cases h; exact threadFillBuilder_rdR plan
  · cases h; exact threadClearBuilder_rdR plan
  · cases h; exact threadCopyBuilder_rdR hQ plan mode R
  · exact libraryAt_builderRd hQ mode support R _ B h

end

/-- Round 94. **`ContractsRd` for the per-thread library.** -/
theorem threadLibraryAt_contractsRd {N : List Name} {Q : Addr → Prop} (hQ : BaseClosed Q)
    (ctx : Worker) (mode : TileLang.Mode) (support : Ops.GemmSupport) (R : VeriTile.Triton.RoundingModel)
    (plan : Ops.FillPlan) : ContractsRd N Q ctx (Ops.threadLibraryAt mode support R plan) :=
  contractsRd_of_builders fun n B h => threadLibraryAt_builderRd hQ mode support R plan n B h

/-! ## The walk -/

/-- Round 94. The frame part of a walk keeps `StoreHome N Q` and loads only `Q` cells. -/
def WalkRdR (N : List Name) (Q : Addr → Prop) (W : Walk) : Prop := FxRd N Q W.fx

namespace WalkRdR
variable {N : List Name} {Q : Addr → Prop}

theorem leaf (chk : Expr.Frame → Except String Unit) (r : List Statement) : WalkRdR N Q (Walk.leaf chk r) := by
  unfold WalkRdR; rw [Walk.leaf_fx]
  exact FxRd.cond (fun _ _ p hp => by simp at hp) fun _ _ => FxRd.ok

theorem fail (e : String) : WalkRdR N Q (Walk.fail e) := by
  unfold WalkRdR; rw [Walk.fail_fx]; exact FxRd.fail e

theorem seq {A : Fx} {W : Walk} (hA : FxRd N Q A) (hW : WalkRdR N Q W) : WalkRdR N Q (Walk.seq A W) := by
  unfold WalkRdR; rw [Walk.seq_fx]; exact FxRd.seq hA hW

theorem cond {α : Type} {g : Expr.Frame → Except String α} {G : Expr.Frame → Set Addr} {k : α → Walk}
    (hG : ∀ f, StoreHome N Q f.names → ∀ p ∈ G f, Q p)
    (hk : ∀ x, (∃ f, g f = .ok x) → WalkRdR N Q (k x)) : WalkRdR N Q (Walk.cond g G k) := by
  unfold WalkRdR; rw [Walk.cond_fx]; exact FxRd.cond hG hk

end WalkRdR

section
variable {N : List Name} {Q : Addr → Prop}

open private store from VeriTile.TileLang.Scale.Cursor in
theorem writeback_rdR (hL : ∀ p : Addr, (∀ q, p.space ≠ .global q) → Q p) (ctx : Worker)
    (pending : Option LocalWord) : FxRd N Q (LocalWord.writeback ctx pending) := by
  refine ⟨writeback_stores hL ctx pending, fun f _ p hp => ?_⟩
  unfold LocalWord.writeback at hp
  repeat' split at hp
  all_goals simp [Fx.ok, Fx.fail, store] at hp

variable (hQ : BaseClosed Q) (hL : ∀ p : Addr, (∀ q, p.space ≠ .global q) → Q p)
include hQ hL

theorem checkedEffect_rdR {ctx : Worker} {lib : Ops.Library} (hk : ContractsStore N Q ctx lib)
    (hr : ContractsRd N Q ctx lib) (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor)
    (hN : Statement.storeNamesL p.todo ⊆ N) (hR : rdNL p.todo ⊆ N) :
    FxRd N Q (p.checkedEffect ctx layout lib) := by
  unfold Cursor.checkedEffect Cursor.effect
  refine FxRd.seq ?_ (FxRd.cond (fun _ _ q hq => by simp at hq) fun _ _ => FxRd.ok)
  split
  · exact FxRd.fail _
  · rename_i code hc
    have : code = p.code := by
      unfold Cursor.localPrefix at hc
      split at hc
      · cases hc
      · cases hc; rfl
    subst this
    exact FxRd.seq (writeback_rdR hL _ _)
      (stmtsFx_rdR hQ hL ctx hk hr _ (fun _ h => hN (Statement.storeNamesL_takeWhile _ _ h))
        (fun _ h => hR (rdNL_takeWhile _ _ h)))

theorem flat_rdR {ctx : Worker} {lib : Ops.Library} (hk : ContractsStore N Q ctx lib)
    (hr : ContractsRd N Q ctx lib) (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor)
    (hN : Statement.storeNamesL p.todo ⊆ N) (hR : rdNL p.todo ⊆ N) :
    WalkRdR N Q (Nested.flat ctx layout p lib) := by
  have h := checkedEffect_rdR hQ hL hk hr layout p hN hR
  refine ⟨⟨fun f f' hs hr => ?_, h.stores.writes⟩, h.reads⟩
  obtain ⟨g, hg, rfl⟩ := Walk.map_ok hr
  obtain ⟨g₀, hg₀, rfl⟩ := Walk.map_ok hg
  exact h.stores.keeps f g₀ hs hg₀

end

theorem scopeW_rdR {N : List Name} {Q : Addr → Prop} {i : Name} {v : Nat} {W : Walk}
    {κ : Expr.Frame → List Statement → Walk} (hW : WalkRdR N Q W)
    (hκ : ∀ g r, WalkRdR N Q (κ g r)) : WalkRdR N Q (Unroll.scopeW i v W κ) where
  stores := Unroll.scopeW_stores hW.stores fun g r => (hκ g r).stores
  reads f h p hp := by
    simp only [Walk.fx, Unroll.scopeW, Set.mem_union] at hp
    rcases hp with hp | hp
    · exact hW.reads _ (Unroll.storeHome_enter h i v) p hp
    · split at hp
      · rename_i gr _
        exact (hκ gr.1 gr.2).reads { f with memory := gr.1.memory } h p hp
      · simp at hp

theorem dynK_rdR {N : List Name} {Q : Addr → Prop} {ctx : Worker} {signals : List Name}
    {chk : List Statement → Expr.Frame → Except String Unit} {i : Name} {B : List Statement}
    {Wb : Walk} {after : List Statement} {K : Walk} (hK : WalkRdR N Q K)
    (hB : WalkRdR N Q Wb) : ∀ vs, WalkRdR N Q (Unroll.dynK ctx signals chk i B Wb after K vs)
  | [] => hK
  | v :: vs => scopeW_rdR hB fun g r => by
      cases r with
      | nil => exact dynK_rdR hK hB vs
      | cons t S =>
        simp only [Unroll.iterCont]
        split
        · exact WalkRdR.cond (fun _ _ p hp => by simp at hp) fun _ _ => WalkRdR.leaf _ _
        · exact WalkRdR.fail _

theorem dyn_rdR {cells signals : List Name} {s : Statement} {l : LoopForm} {i : Name}
    {B : List Statement} (h : Unroll.dynamicCells? cells signals s = some (l, i, B)) :
    s.loopForm = .ok l ∧ rdNL B ⊆ rdNS s ∧ loopRdN s ⊆ rdNS s := by
  cases s with
  | loop bs it args body =>
    simp only [Unroll.dynamicCells?] at h
    repeat' split at h
    all_goals first | (cases h; done) | skip
    all_goals (cases h; exact ⟨by assumption, fun _ hx => by simp [rdNS, hx], fun _ hx => by simp [rdNS, hx]⟩)
  | _ => simp [Unroll.dynamicCells?] at h

section
variable {N : List Name} {Q : Addr → Prop} (hQ : BaseClosed Q)
  (hL : ∀ p : Addr, (∀ q, p.space ≠ .global q) → Q p)
include hQ hL

/-- Round 94. **The walk of a cursor whose remaining code stores and reads only through names of
`N` keeps `StoreHome N Q` and loads only `Q` cells.** -/
theorem walk_rdR {ctx : Worker} {lib : Ops.Library} (hk : ContractsStore N Q ctx lib)
    (hr : ContractsRd N Q ctx lib) (layout : Addr → Option Frontend.SignalRegion.Reading) (p : Cursor)
    (hN : Statement.storeNamesL p.todo ⊆ N) (hR : rdNL p.todo ⊆ N) :
    WalkRdR N Q (Unroll.walk ctx layout p lib) := by
  unfold Unroll.walk
  split
  · refine WalkRdR.seq (writeback_rdR hL _ _) ?_
    refine Unroll.walkL_rec ctx p.signals (Unroll.check ctx layout p) lib
      (fun W l => Statement.storeNamesL l ⊆ N → rdNL l ⊆ N → WalkRdR N Q W)
      (fun s after _ _ _ => WalkRdR.leaf _ _)
      (fun e _ _ _ => WalkRdR.fail e)
      (fun s _ _ hK hN hR => WalkRdR.seq
        (stmtFx_rdR hQ hL ctx hk hr s (fun _ h => hN (by simp [Statement.storeNamesL, h])) (rdNL_head hR))
        (hK (fun _ h => hN (by simp [Statement.storeNamesL, h])) (rdNL_tail hR)))
      (fun c yes no after K k hb hv hP hN hR => ?_)
      (fun s after K l i B hd hK hB hN hR => by
        obtain ⟨hl, hBs, hLs⟩ := dyn_rdR hd
        have hs := rdNL_head hR
        exact WalkRdR.cond (fun f hf => planReads_rdR hQ hf hl (fun _ h => hs (hLs h))) fun vs _ =>
          dynK_rdR (hK (fun _ h => hN (by simp [Statement.storeNamesL, h])) (rdNL_tail hR))
            (hB (fun _ h => hN (by simp [Statement.storeNamesL, Unroll.dynamicCells?_storeNames hd h]))
              (fun _ h => hs (hBs h))) vs)
      (fun _ _ => WalkRdR.leaf _ _) p.todo [] _ (fun _ _ => WalkRdR.leaf _ _)
      (by simpa using hN) (by simpa using hR)
    have hs := rdNL_head hR
    refine WalkRdR.cond (fun f hf => evalReads_rdR hQ hf c (fun _ h => hs (by simp [rdNS, h]))) fun v _ => ?_
    by_cases hv' : ∃ b : Bool, v = .boolean b
    · obtain ⟨b, rfl⟩ := hv'
      rw [hb]
      refine hP b (fun x hx => hN ?_) (fun x hx => hR ?_)
      · rw [Statement.storeNamesL_append] at hx
        simp only [Statement.storeNamesL, Statement.storeNames, List.mem_append] at hx ⊢
        cases b <;> simp only [Bool.false_eq_true, if_false, if_true] at hx <;> tauto
      · rw [rdNL_append] at hx
        simp only [rdNL, rdNS, List.mem_append] at hx ⊢
        cases b <;> simp only [Bool.false_eq_true, if_false, if_true] at hx <;> tauto
    · rw [hv v fun b h => hv' ⟨b, h⟩]
      exact WalkRdR.fail _
  · exact flat_rdR hQ hL hk hr layout p hN hR

end

/-! ## The continuations read only through the cursor's names -/

theorem rdA_memR {args : List Argument} {v : Value}
    (h : Argument.pos v ∈ args ∨ ∃ k, Argument.keyword k v ∈ args) : rdNV v ⊆ rdNA args := by
  induction args with
  | nil => rcases h with h | ⟨k, h⟩ <;> simp at h
  | cons x xs ih =>
    intro n hn
    rcases h with h | ⟨k, h⟩
    · rcases List.mem_cons.1 h with rfl | h'
      · simp [rdNA, hn]
      · have := ih (.inl h') hn
        cases x <;> simp [rdNA, this]
    · rcases List.mem_cons.1 h with rfl | h'
      · simp [rdNA, hn]
      · have := ih (.inr ⟨k, h'⟩) hn
        cases x <;> simp [rdNA, this]

theorem literal_rdNV (i : Int) : rdNV (MemCut.literal i) = [] := by
  unfold MemCut.literal; split <;> rfl

theorem literal_rdNT (i : Int) : rdNT (MemCut.literal i) = [] := by
  unfold MemCut.literal; split <;> rfl

private theorem conts_monoR {P P' : Cursor → Prop} {n : Next (Except String Cursor)}
    (h : ∀ x, P x → P' x) (hn : Cursor.Conts P n) : Cursor.Conts P' n := by
  cases n with
  | finish => trivial
  | emitGroup _ _ k => exact fun vs x hx => h x (hn vs x hx)

section
variable {N : List Name}

theorem resolveSt_rdR {q : Cursor} {s : Statement} {a : Agent} {args : List Argument}
    {n : Next (Except String Cursor)} (hR : rdNL (s :: q.todo) ⊆ N) (h : q.resolveSt a args = .ok n) :
    Cursor.Conts (fun q' => rdNL q'.todo ⊆ N) n := by
  obtain ⟨x, rfl, -⟩ := resolveSt_writes h
  intro vs y hy
  cases hy
  exact rdNL_tail hR

theorem resolveLd_rdR {q : Cursor} {a : Agent} {args : List Argument}
    {n : Next (Except String Cursor)} (hR : rdNL (.invoke `T.ld args :: q.todo) ⊆ N)
    (h : q.resolveLd a args = .ok n) : Cursor.Conts (fun q' => rdNL q'.todo ⊆ N) n := by
  obtain ⟨-, -, -, -, -, dn, cs, -, k, -, -, -, hv, -, -, rfl, hk, -⟩ := Cursor.resolveLd_spec h
  intro vs x hx
  obtain ⟨cell, v, -, hl, rfl⟩ := hk vs x hx
  obtain ⟨i, rfl⟩ := Cursor.loadValue_literal hl
  have hd := rdA_memR (scaleArg_mem hv)
  intro m hm
  apply hR
  simp only [rdNL, rdNS, rdNP, literal_rdNV, literal_rdNT, List.append_nil, List.nil_append,
    List.mem_append] at hm ⊢
  rcases hm with hm | hm
  · exact .inl (hd (by simp [rdNV, hm]))
  · exact .inr hm

theorem resolveWait_rdR {q : Cursor} {s : Statement} {a : Agent} {rel : Comm.Relation}
    {args : List Argument} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {n : Next (Except String Cursor)} (hR : rdNL (s :: q.todo) ⊆ N)
    (h : q.resolveWait a rel args layout = .ok n) : Cursor.Conts (fun q' => rdNL q'.todo ⊆ N) n := by
  obtain ⟨-, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -, rfl⟩ := Cursor.resolveWait_spec h
  intro vs x hx
  cases hx
  exact rdNL_tail hR

theorem resolveBlockBarrier_rdR {q : Cursor} {s : Statement} {a : Agent}
    {n : Next (Except String Cursor)} (hR : rdNL (s :: q.todo) ⊆ N) (h : q.resolveBlockBarrier s a = .ok n) :
    Cursor.Conts (fun q' => rdNL q'.todo ⊆ N) n := by
  obtain ⟨-, -, -, -, k, -, -, -, -, rfl⟩ := Cursor.resolveBlockBarrier_spec h
  intro vs x hx
  cases hx
  show rdNL (if k % 2 = 0 then s :: q.todo else q.todo) ⊆ N
  split
  · exact hR
  · exact rdNL_tail hR

theorem resolveRendezvous_rdR {q : Cursor} {s : Statement} {a : Agent} {release : Bool}
    {m : Name} {n : Next (Except String Cursor)} (hR : rdNL (s :: q.todo) ⊆ N)
    (h : q.resolveRendezvous s a release m = .ok n) : Cursor.Conts (fun q' => rdNL q'.todo ⊆ N) n := by
  obtain ⟨x, -, -, ⟨e, -, rfl⟩ | ⟨-, rfl⟩⟩ := Cursor.resolveRendezvous_spec h
  · intro vs y hy
    cases hy
    exact hR
  · intro vs y hy
    cases hy
    show rdNL (if x.phase % 2 = 0 then s :: q.todo else q.todo) ⊆ N
    split
    · exact hR
    · exact rdNL_tail hR

theorem guardCut_rdR {q : Cursor} {s : Statement} {a : Agent} {p : Addr}
    {reading : Frontend.SignalRegion.Reading} {mode : Dist.Mode}
    {n : Next (Except String Cursor)} (hR : rdNL (s :: q.todo) ⊆ N) (h : q.guardCut s a p reading mode = .ok n) :
    Cursor.Conts (fun q' => rdNL q'.todo ⊆ N) n := by
  obtain ⟨-, c, yes, no, hform, rfl⟩ := Cursor.guardCut_eq h
  obtain ⟨kg, he, hk, -⟩ := Cursor.signalGuard_shape a p mode (q.guardValue p reading c)
    (fun b => .ok {q with todo := (if b then yes else no) ++ q.todo})
  rw [he]
  intro vs x hx
  obtain ⟨b, hb⟩ := hk vs x hx
  cases hb
  intro m hm
  apply hR
  simp only [rdNL_append, List.mem_append] at hm
  rcases hform with ⟨y, n', rfl, rfl, rfl⟩ | ⟨body, rfl, rfl, rfl⟩
  all_goals
    cases b <;> simp only [rdNL, rdNS, rdNL_append, List.mem_append, if_true, if_false, Bool.false_eq_true,
      List.append_nil, List.not_mem_nil, false_or] at hm ⊢ <;> tauto

open private step_conts from VeriTile.TileLang.Scale.PutCutMeta in
theorem resolvePutWarp_rdR {q : Cursor} {s : Statement} {a : Agent} {args : List Argument}
    {n : Next (Except String Cursor)} (hR : rdNL (s :: q.todo) ⊆ N) (h : q.resolvePutWarp s a args = .ok n) :
    Cursor.Conts (fun q' => rdNL q'.todo ⊆ N) n := by
  obtain ⟨_, _, _, _, _, _, _, _, hs⟩ := Cursor.resolvePutWarp_spec h
  have hc := step_conts hs
  cases n with
  | finish => trivial
  | emitGroup _ _ k =>
  intro vs x hx
  rcases hc vs x hx with ⟨k, v, rfl⟩ | rfl
  · exact hR
  · exact rdNL_tail hR

theorem resolvePutWarpVec_rdR {q : Cursor} {s : Statement} {a : Agent} {args : List Argument}
    {n : Next (Except String Cursor)} (hR : rdNL (s :: q.todo) ⊆ N) (h : q.resolvePutWarpVec s a args = .ok n) :
    Cursor.Conts (fun q' => rdNL q'.todo ⊆ N) n := by
  obtain ⟨_, _, t, P, c, k, -, -, -, hs⟩ := Cursor.resolvePutWarpVec_spec h
  unfold PutVec.step at hs
  simp only [bind, Except.bind, pure, Except.pure] at hs
  repeat' (split at hs)
  all_goals first | (cases hs; done) | skip
  all_goals cases hs
  · intro vs x hx
    match vs, hx with
    | [some c], hx =>
      simp only [PutCut.loadResult] at hx
      split at hx
      · cases hx; exact hR
      · cases hx
  · intro vs x hx
    simp only [Except.ok.injEq] at hx
    subst hx
    exact hR
  · intro vs x hx
    simp only [Except.ok.injEq] at hx
    subst hx
    exact rdNL_tail hR

/-- Round 94. **One cut.** Every continuation of a cut at site `s` reads only through names `s` and
the rest `q.todo` read through. -/
theorem resolveCut_rdR {q : Cursor} {s : Statement} {a : Agent}
    {layout : Addr → Option Frontend.SignalRegion.Reading} {n : Next (Except String Cursor)}
    (hR : rdNL (s :: q.todo) ⊆ N) (h : q.resolveCut s a layout = .ok n) :
    Cursor.Conts (fun q' => rdNL q'.todo ⊆ N) n := by
  have tl := rdNL_tail hR
  have atom : Cursor.Conts (fun q' => q'.todo = q.todo) n → Cursor.Conts (fun q' => rdNL q'.todo ⊆ N) n :=
    conts_monoR fun x hx => by rw [hx]; exact tl
  unfold Cursor.resolveCut at h
  split at h
  all_goals first
    | with_reducible exact atom (Cursor.resolveAtom_todo h)
    | with_reducible exact (Cursor.resolveGuard_guardCut h).elim fun _ ⟨_, _, hg⟩ => guardCut_rdR hR hg
    | with_reducible exact resolveSt_rdR hR h
    | with_reducible exact resolveLd_rdR hR h
    | with_reducible exact resolveWait_rdR hR h
    | with_reducible exact resolveBlockBarrier_rdR hR h
    | with_reducible exact resolveRendezvous_rdR hR h
    | (split at h
       · exact resolvePutWarpVec_rdR hR h
       · exact resolvePutWarp_rdR hR h)
    | cases h

theorem cutAfter_rdR {ctx : Worker} {p : Cursor} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {f : Expr.Frame} {n : Next (Except String Cursor)} (hR : rdNL p.todo ⊆ N)
    (h : p.cutAfter ctx layout f = .ok n) : Cursor.Conts (fun q' => rdNL q'.todo ⊆ N) n := by
  unfold Cursor.cutAfter at h
  split at h
  · cases h
    trivial
  · rename_i s ss _ hr
    refine resolveCut_rdR (fun m hm => hR ?_) h
    rw [Cursor.todo_split, rdNL_append, hr]
    exact List.mem_append_right _ hm
  · cases h
  · obtain ⟨ops, -, hk⟩ := Expr.bind_ok h
    cases hk
    exact conts_monoR (fun x hx => by rw [hx.1]; exact fun _ h => by simp [rdNL] at h)
      (Cursor.emitActions_todo _ ops)

end

/-! ## Unit iterations and the walk's rest -/

private theorem replayValue_rdNV : ∀ {v : Value}, Unroll.replayValue v = Bool.true → rdNV v = [] ∧ rdNT v = []
  | .ident _, _ | .integer _, _ | .boolean _, _ => ⟨rfl, rfl⟩
  | .neg x, h => by simpa [rdNV, rdNT] using (replayValue_rdNV (v := x) (by simpa [Unroll.replayValue] using h)).1
  | .binary op x y, h => by
    cases op <;> simp [Unroll.replayValue] at h
    all_goals simp [rdNV, rdNT, (replayValue_rdNV h.1).1, (replayValue_rdNV h.2).1]
  | .decimal _, h | .string _, h | .tuple _, h | .list _, h | .index _ _, h
  | .not _, h | .conditional _ _ _, h | .call _ _, h | .layout _ _ _, h | .layoutMap _ _, h => by
    simp [Unroll.replayValue] at h

theorem replayable_rdNS {s : Statement} (h : Unroll.replayable s = Bool.true) : rdNS s = [] := by
  unfold Unroll.replayable at h
  split at h
  · rfl
  · simp [rdNS, rdNP, (replayValue_rdNV h).1, (replayValue_rdNV h).2]
  · cases h

theorem rdNL_replayable : ∀ {l : List Statement}, l.all Unroll.replayable = Bool.true → rdNL l = []
  | [], _ => rfl
  | s :: ss, h => by
    simp only [List.all_cons, Bool.and_eq_true] at h
    simp [rdNL, replayable_rdNS h.1, rdNL_replayable h.2]

theorem loopForm_unit (i : Name) (v : Nat) (B : List Statement) :
    (Unroll.unit i v B).loopForm = .ok ⟨.serial, [⟨i, .integer v, .integer (v + 1), .integer 1⟩], B⟩ := rfl

theorem rdNS_unit (i : Name) (v : Nat) (B : List Statement) : rdNS (Unroll.unit i v B) = rdNL B := by
  show loopRdN (Unroll.unit i v B) ++ rdNL B = rdNL B
  simp [loopRdN, loopForm_unit, loopValues, rdNV]

theorem rdNL_units (i : Name) (B : List Statement) : ∀ vs, rdNL (Unroll.units i B vs) ⊆ rdNL B
  | [] => fun _ h => by simp [Unroll.units, rdNL] at h
  | v :: vs => by
    intro x hx
    simp only [Unroll.units, List.map_cons, rdNL, List.mem_append, rdNS_unit] at hx
    rcases hx with hx | hx
    · exact hx
    · exact rdNL_units i B vs (by simpa [Unroll.units] using hx)

/-- Round 94. The statements a walk leaves read only through names in `N`. -/
def WalkRestR (N : List Name) (W : Walk) : Prop :=
  ∀ f g r, W.run f = .ok (g, r) → rdNL r ⊆ N

theorem dynK_restR {N : List Name} {ctx : Worker} {signals : List Name}
    {chk : List Statement → Expr.Frame → Except String Unit} {i : Name} {B : List Statement}
    {Wb : Walk} {after : List Statement} {K : Walk} (hK : WalkRestR N K)
    (hB : WalkRestR (rdNL B) Wb) (hBN : rdNL B ⊆ N) (hA : rdNL after ⊆ N) :
    ∀ vs, WalkRestR N (Unroll.dynK ctx signals chk i B Wb after K vs)
  | [] => hK
  | v :: vs => by
    intro f g r h
    obtain ⟨⟨g0, r0⟩, hgr, hk⟩ := Expr.bind_ok h
    have h0 := hB _ _ _ hgr
    cases r0 with
    | nil => exact dynK_restR hK hB hBN hA vs _ _ _ hk
    | cons t S =>
      simp only [Unroll.iterCont] at hk
      split at hk
      · obtain ⟨B', hB', hl⟩ := Expr.bind_ok hk
        obtain ⟨-, -, hr⟩ := Walk.map_ok hl
        cases hr
        obtain ⟨Rb, -, rfl, hR, -⟩ := Unroll.scopeStop_spec hB'
        intro x hx
        simp only [rdNL, rdNS_unit, rdNL_append, rdNL_replayable hR, List.nil_append, List.mem_append] at hx
        rcases hx with hx | hx | hx
        · exact hBN (h0 (by simpa [rdNL] using hx))
        · exact hBN (rdNL_units i B vs hx)
        · exact hA hx
      · cases hk

/-- Round 94. **The statements a walk of `p` leaves read only through names `p.todo` reads
through.** -/
theorem walk_restR {ctx : Worker} {lib : Ops.Library} (layout : Addr → Option Frontend.SignalRegion.Reading)
    (p : Cursor) {N : List Name} (hN : rdNL p.todo ⊆ N) : WalkRestR N (Unroll.walk ctx layout p lib) := by
  have leafR : ∀ chk (r : List Statement) (N' : List Name), rdNL r ⊆ N' →
      WalkRestR N' (Walk.leaf chk r) := fun chk r N' hr f g r' h => by
    obtain ⟨-, -, he⟩ := Walk.map_ok h
    cases he
    exact hr
  have nilR : ∀ chk (N' : List Name), WalkRestR N' (Walk.leaf chk []) :=
    fun chk N' => leafR chk [] N' (fun _ h => by simp [rdNL] at h)
  unfold Unroll.walk
  split
  · intro f g r h
    obtain ⟨f0, -, h1⟩ := Expr.bind_ok h
    refine Unroll.walkL_rec ctx p.signals (Unroll.check ctx layout p) lib
      (fun W l => ∀ N', rdNL l ⊆ N' → WalkRestR N' W)
      (fun s after _ N' hN' => leafR _ _ N' hN')
      (fun e _ _ _ f0 _ _ h => by cases h)
      (fun s _ K hK N' hN' f0 g r h => by
        obtain ⟨f1, -, h1⟩ := Expr.bind_ok h
        exact hK N' (rdNL_tail hN') f1 g r h1)
      (fun c yes no after K k hb hv hP N' hN' f0 g r h => ?_)
      (fun s after K l i B hd hK hB N' hN' f0 g r h => ?_)
      (fun N' _ => nilR _ N')
      p.todo [] _ (fun N' _ => nilR _ N') N (by simpa using hN) f0 g r h1
    · obtain ⟨v, -, hk⟩ := Expr.bind_ok h
      by_cases hv' : ∃ b : Bool, v = .boolean b
      · obtain ⟨b, rfl⟩ := hv'
        rw [hb] at hk
        refine hP b N' (fun x hx => hN' ?_) f0 g r hk
        rw [rdNL_append] at hx
        simp only [rdNL, rdNS, List.mem_append] at hx ⊢
        cases b <;> simp only [Bool.false_eq_true, if_false, if_true] at hx <;> tauto
      · rw [hv v fun b h => hv' ⟨b, h⟩] at hk
        cases hk
    · obtain ⟨vs, -, hk⟩ := Expr.bind_ok h
      have hsB : rdNL B ⊆ N' := fun _ h => rdNL_head hN' ((dyn_rdR hd).2.1 h)
      exact dynK_restR (hK N' (rdNL_tail hN')) (hB _ fun _ h => h) hsB (rdNL_tail hN') vs f0 g r hk
  · intro f g r h
    have h' : (fun x => (x, p.rest)) <$> (p.checkedEffect ctx layout lib).run f = .ok (g, r) := h
    cases hc : (p.checkedEffect ctx layout lib).run f with
    | error e => rw [hc] at h'; cases h'
    | ok g0 =>
    rw [hc] at h'
    cases h'
    intro x hx
    exact hN (by rw [Cursor.todo_split, rdNL_append]; exact List.mem_append_right _ hx)

private theorem sizeOf_append_rightR {α : Type} [SizeOf α] (a b : List α) :
    sizeOf b ≤ sizeOf (a ++ b) := by
  induction a with
  | nil => exact Nat.le_refl _
  | cons _ _ ih =>
    simp only [List.cons_append, List.cons.sizeOf_spec]
    omega

/-- Round 94. **One cut of the walk**, also a unit iteration's. -/
theorem cutIn_rdR {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {p : Cursor} {f : Expr.Frame} {n : Next (Except String Cursor)} {N : List Name}
    (hN : rdNL p.todo ⊆ N) (h : Unroll.cutIn ctx layout p f = .ok n) :
    Cursor.Conts (fun q' => rdNL q'.todo ⊆ N) n := by
  induction hn : sizeOf p.todo using Nat.strong_induction_on generalizing p f n with
  | _ k ih =>
  rw [Unroll.cutIn] at h
  split at h
  · rename_i s ss _ hp
    split at h
    · rename_i i v Rb t S hu
      obtain ⟨rfl, hR, -⟩ := Unroll.unitHead_spec hu
      have hs : rdNL (t :: S) ⊆ N := fun x hx => hN (by
        rw [hp]
        simp only [rdNL, rdNS_unit, rdNL_append, rdNL_replayable hR, List.nil_append, List.mem_append] at hx ⊢
        exact .inl hx)
      have hss := rdNL_tail (hp ▸ hN)
      split at h
      · cases h
      · split at h
        · rename_i g _
          obtain ⟨n0, h0, rfl⟩ := Walk.map_ok h
          have hc : Cursor.Conts (fun q' => rdNL q'.todo ⊆ N) n0 := by
            split at h0
            · have hlt : sizeOf (Cursor.start g (t :: S) p.signals).todo < k := by
                have hle := sizeOf_append_rightR Rb (t :: S)
                show sizeOf (t :: S) < k
                rw [← hn, hp]
                have h1 : sizeOf (Rb ++ t :: S) < sizeOf (Unroll.unit i v (Rb ++ t :: S)) := by
                  unfold Unroll.unit
                  simp only [Statement.loop.sizeOf_spec]
                  omega
                have h2 : sizeOf (Unroll.unit i v (Rb ++ t :: S)) <
                    sizeOf (Unroll.unit i v (Rb ++ t :: S) :: ss) := by
                  simp only [List.cons.sizeOf_spec]
                  omega
                omega
              exact ih _ hlt hs h0 rfl
            · exact resolveCut_rdR (q := Cursor.start g S p.signals) hs h0
          cases n0 with
          | finish => trivial
          | emitGroup e es k =>
            intro vs x hx
            obtain ⟨c, hc', hx⟩ := Expr.bind_ok hx
            have hct := hc vs c hc'
            unfold Unroll.exitAt at hx
            split at hx
            · cases hx
              intro m hm
              simp only [rdNL, rdNS_unit, rdNL_append, rdNL_replayable hR, List.nil_append, List.mem_append] at hm
              rcases hm with hm | hm
              · exact hct hm
              · exact hss hm
            · cases hx
        · cases h
    · exact cutAfter_rdR hN h
  · exact cutAfter_rdR hN h

/-- Round 94. **The continuation's read names, program step**: every continuation of the
program's next cut at cursor `p` reads only through names `p.todo` reads through. -/
theorem program_next_rdR {ctx : Worker} {layout : Addr → Option Frontend.SignalRegion.Reading}
    {lib : Ops.Library} (p : Cursor) (σ : DistState) :
    Cursor.Conts (fun q' => rdNL q'.todo ⊆ rdNL p.todo) ((Unroll.program ctx layout lib).next (.ok p) σ) := by
  show Cursor.Conts _ (((Except.ok p : Except String Cursor) >>= fun p =>
      (Unroll.walk ctx layout p lib).run (p.frame σ) >>= fun fr =>
        Unroll.cutIn ctx layout (Nested.resume p fr.2) fr.1).toOption.getD .finish)
  simp only [bind, Except.bind]
  cases hr : (Unroll.walk ctx layout p lib).run (p.frame σ) with
  | error e => trivial
  | ok fr =>
    dsimp only
    cases hc : Unroll.cutIn ctx layout (Nested.resume p fr.2) fr.1 with
    | error e => trivial
    | ok n => exact cutIn_rdR (walk_restR layout p (fun _ h => h) (p.frame σ) fr.1 fr.2 hr) hc

end VeriTile.Bench.DeepEP.GeneratedK23
