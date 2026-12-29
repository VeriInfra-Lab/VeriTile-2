import VeriTile.TileLang.Scale.UnifiedLaunch
import VeriTile.TileLang.Scale.BoundDynamic
import VeriTile.TileLang.Scale.MemCutMeta
import VeriTile.TileLang.Ops.GemmSupportConservative
import bench.tilelang.deepep_v1.GeneratedK28Correct

/-! UNSIGNED (#2804): K28 DC:312 and DC:333 on the generated launch.

The local proof in #3051 maintains paired writes to `slot_indices[j]` and `topk_ranks[j]`
for `j < count heads`. Each tile clears all eight `values` and writes `recv_value[j,k]`
before the add for these `j` and `k < 8`. The optional weight arm uses the same paired
prefix. The two later allocations have separate region labels. These facts recover the
reads in the ordered projection even under arbitrary local allocation oracles.

On a generated run those pairs would also have to supply the indices for both payload
loads. Cut resolution reads only lexical indices, so neither load has such a step. We
prove the obstruction for arbitrary nonterminal cursors. No hypothesis that supplies
a payload, rank/slot pair, exchange or successful wait is added. There is no transfer
of the projection to a completed generated token here. -/
namespace VeriTile.Bench.K28Transfer
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Scale VeriTile.TileLang.Exec
open UnifiedLaunch

/-- The two source operands use a memory read for both the remote rank and ring slot. -/
inductive Payload where
  | hidden
  | weight
  deriving DecidableEq

def Payload.source : Payload → Value
  | .hidden => .index `channel_x_buffers [.atIndex (.ident `responsible_channel),
      .atIndex (.index `topk_ranks [.atIndex (.ident `j)]),
      .atIndex (.index `slot_indices [.atIndex (.ident `j)]),
      .atIndex (.binary .add (.binary .mul (.ident `i) (.integer 8)) (.ident `k))]
  | .weight => .index `channel_topk_weights_buffers [.atIndex (.ident `responsible_channel),
      .atIndex (.index `topk_ranks [.atIndex (.ident `i)]),
      .atIndex (.index `slot_indices [.atIndex (.ident `i)]), .atIndex (.ident `lane_id)]

def Payload.dst : Payload → Value
  | .hidden => .index `recv_value [.atIndex (.ident `j), .atIndex (.ident `k)]
  | .weight => .index `weight [.atIndex (.integer 0)]

def Payload.args (p : Payload) : List Argument :=
  [.pos p.source, .pos p.dst, .keyword `nc (.boolean Bool.true)]

def Payload.site (p : Payload) : Statement := .invoke `T.ld p.args

/-- This diagnostic is independent of bindings and the memory contents. -/
theorem source_refused (p : Payload) (q : Cursor) :
    q.memCell p.source = .error "expected scalar cell indices" := by
  cases p <;> rfl

/-- Even an int32 destination could not repair the source operand. -/
theorem payload_refused (p : Payload) (q : Cursor) (a : Agent) (n : Next (Except String Cursor)) :
    q.resolveLd a p.args ≠ .ok n := by
  intro h
  obtain ⟨src, _, _, _, _, _, _, _, _, hs, hr, _⟩ := Cursor.resolveLd_spec h
  change some p.source = some src at hs
  cases Option.some.inj hs
  rw [source_refused] at hr
  cases hr

/-- The stopped statement can be inside any number of resumed serial-loop scopes. -/
inductive AtLoad (p : Payload) (signals : List Name) : List Statement → Prop
  | here (ss : List Statement) : AtLoad p signals (p.site :: ss)
  | scope {s i v rb t ts} (ss : List Statement)
      (hu : Unroll.unitHead? signals s = some (i, v, rb, t, ts))
      (inner : AtLoad p signals (t :: ts)) : AtLoad p signals (s :: ss)

private theorem at_resolved {p : Payload} {signals : List Name} {t : Statement} {ts : List Statement}
    (h : AtLoad p signals (t :: ts)) (hn : Unroll.unitHead? signals t = none) :
    t = p.site := by
  cases h with
  | here => rfl
  | scope _ hu _ => rw [hn] at hu; cases hu

private theorem reject {p : Payload} {signals : List Name} {code : List Statement}
    (atLoad : AtLoad p signals code) (slot : CutSlot) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (q : Cursor)
    (ht : q.terminal = none) (hs : q.signals = signals) (hc : q.todo = code)
    (f : Expr.Frame) (n : Next (Except String Cursor)) :
    cutInWith slot ctx layout q f ≠ .ok n := by
  induction atLoad generalizing q f n with
  | here ss =>
    obtain ⟨names, fixed, floats, todo, sigs, pending, terminal⟩ := q
    dsimp only at ht hs hc
    subst terminal sigs todo
    have hb : Cursor.site signals p.site = Bool.true := by cases p <;> rfl
    have hunit := Unroll.unitHead_site hb
    have hr : (Cursor.mk names fixed floats (p.site :: ss) signals pending none).rest =
        p.site :: ss := by simp [Cursor.rest, hb]
    rw [cutInWith]
    dsimp only
    split
    · rename_i _ _ _ _ _ hu
      rw [hunit] at hu
      cases hu
    · simp only [cutAfterWith, hr]
      exact payload_refused p _ _ _
  | @scope s i v rb t ts ss hu inner ih =>
    obtain ⟨names, fixed, floats, todo, sigs, pending, terminal⟩ := q
    dsimp only at ht hs hc
    subst terminal sigs todo
    rw [cutInWith]
    dsimp only
    split
    · rename_i _ _ _ _ _ hu'
      rw [hu] at hu'
      cases hu'
      split
      · nofun
      split
      · rename_i g hg
        cases h : Unroll.unitHead? signals t with
        | none =>
          have he := at_resolved inner h
          subst t
          cases he' : resolveCut slot (Cursor.start g ts signals) p.site ctx.agent layout with
          | error => nofun
          | ok n' => exact False.elim (payload_refused p _ _ n' he')
        | some x =>
          cases he' : cutInWith slot ctx layout (Cursor.start g (t :: ts) signals) g with
          | error => nofun
          | ok n' => exact False.elim (ih _ rfl rfl rfl g n' he')
      · nofun
    · rename_i hu'
      rw [hu] at hu'
      cases hu'

theorem refuses_stop {p : Payload} (slot : CutSlot) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (q : Cursor)
    (ht : q.terminal = none) (r : List Statement) (h : AtLoad p q.signals r) (f : Expr.Frame) :
    checkWith slot ctx layout q r f ≠ .ok () := by
  unfold checkWith
  cases he : cutInWith slot ctx layout (Nested.resume q r) f with
  | ok n => exact False.elim (reject h slot ctx layout (Nested.resume q r) ht rfl rfl f n he)
  | error => nofun


/-! The cut check is a necessary condition on a committed segment. In particular, the
`.finish` default in `programWith.next` on a failed cut cannot turn this into a return. -/

section
open CursorWhile

private abbrev Check := List Statement → Expr.Frame → Except String Unit

private def Checked (chk : Check) (w : Walk) : Prop :=
  ∀ f g r, w.run f = .ok (g, r) → chk r g = .ok ()

private theorem leaf {chk : Check} (r : List Statement) : Checked chk (.leaf (chk r) r) := by
  intro f g t h
  simp only [Walk.leaf] at h
  cases he : chk r f with
  | error => rw [he] at h; cases h
  | ok _ => rw [he] at h; cases h; exact he

private theorem seq {chk : Check} (a : Fx) {w : Walk} (ok : Checked chk w) :
    Checked chk (.seq a w) := by
  intro f g r h
  obtain ⟨x, _, hx⟩ := Expr.bind_ok h
  exact ok x g r hx

private theorem choose {α : Type} {chk : Check} {φ : Expr.Frame → Except String α}
    {reads : Expr.Frame → Set Addr} {k : α → Walk}
    (ok : ∀ v, Checked chk (k v)) : Checked chk (.cond φ reads k) := by
  intro f g r h
  obtain ⟨x, _, hx⟩ := Expr.bind_ok h
  exact ok x f g r hx

private theorem nope {chk : Check} (e : String) : Checked chk (.fail e) := by
  intro f g r h
  cases h

variable (ctx : Worker) (signals : List Name) (chk : Check) (lib : Ops.Library)

private theorem dyn {i : Name} {body : List Statement} {w k : Walk} {rest : List Statement}
    (ok : Checked chk k) (vs : List Nat) :
    Checked chk (Unroll.dynK ctx signals chk i body w rest k vs) := by
  induction vs with
  | nil => exact ok
  | cons v vs ih =>
    intro f g r h
    rw [Unroll.dynK] at h
    simp only [Unroll.scopeW] at h
    obtain ⟨⟨z, zs⟩, _, hr⟩ := Expr.bind_ok h
    cases zs with
    | nil => exact ih _ _ _ hr
    | cons t ts =>
      simp only [Unroll.iterCont] at hr
      split at hr
      · obtain ⟨x, _, hx⟩ := Expr.bind_ok hr
        exact leaf _ _ _ _ hx
      · cases hr

private def KOk (chk : Check) (k : Option Walk) := ∀ w, k = some w → Checked chk w

private theorem list_ok {onWhile : WhileHandler}
    (hw : ∀ b c test body after k, KOk chk b → KOk chk c → Checked chk k →
      Checked chk (onWhile b c test body after k))
    (b c : Option Walk) (hb : KOk chk b) (hc : KOk chk c)
    (ss after : List Statement) (k : Walk) (hk : Checked chk k) :
    Checked chk (walkLWith ctx signals chk lib onWhile b c ss after k) := by
  cases ss with
  | nil => exact hk
  | cons s ss =>
    rw [walkLWith]
    have ht := list_ok hw b c hb hc ss after k hk
    cases s
    case breakLoop =>
      cases h : b with
      | none => exact nope _
      | some w => exact hb _ h
    case continueLoop =>
      cases h : c with
      | none => exact nope _
      | some w => exact hc _ h
    case branch t yes no =>
      simp only [walkSWith]
      split
      · exact leaf _
      split
      · refine choose fun x => ?_
        cases x with
        | boolean a =>
          cases a
          · exact list_ok hw b c hb hc no _ _ ht
          · exact list_ok hw b c hb hc yes _ _ ht
        | _ => exact nope _
      · exact seq _ ht
    case whileLoop t body =>
      simp only [walkSWith]
      split
      · exact hw _ _ _ _ _ _ hb hc ht
      · exact seq _ ht
    case loop =>
      simp only [walkSWith]
      split
      · exact leaf _
      split
      · exact choose fun vs => dyn ctx signals chk ht vs
      split
      · exact nope _
      · exact seq _ ht
    all_goals
      simp only [walkSWith]
      split
      · exact leaf _
      split
      · exact nope _
      · exact seq _ ht
termination_by sizeOf ss
decreasing_by all_goals subst_vars; simp_wf <;> omega

private theorem loop_ok :
    ∀ fuel b c test body after k, KOk chk b → KOk chk c → Checked chk k →
      Checked chk (walkWhile ctx signals chk lib fuel b c test body after k)
  | 0, _, _, _, _, _, _, _, _, hk => by
    refine choose fun x => ?_
    cases x with
    | boolean v => cases v; exact hk; exact nope _
    | _ => exact nope _
  | fuel + 1, b, c, t, body, after, k, hb, hc, hk => by
    have ih := loop_ok fuel
    have next := ih b c t body after k hb hc hk
    refine choose fun x => ?_
    cases x with
    | boolean v =>
      cases v
      · exact hk
      · exact list_ok ctx signals chk lib ih (some k) (some _)
          (fun _ h => by cases h; exact hk)
          (fun _ h => by cases h; exact next)
          body _ _ next
    | _ => exact nope _

private theorem walk_checked (slot : CutSlot) (layout : Addr → Option Frontend.SignalRegion.Reading)
    (fuel : Nat) (p : Cursor) :
    Checked (checkWith slot ctx layout p) (walkWith slot ctx layout fuel p lib) := by
  exact seq _ (list_ok ctx p.signals _ lib (loop_ok ctx p.signals _ lib fuel)
    none none (fun _ h => by cases h) (fun _ h => by cases h) p.todo [] _ (leaf []))

end


/-- In a committed S4 segment at a nonterminal PC, the walk returns a remainder which
cannot stop at DC:312 or DC:333, including inside nested unrolled serial loops. -/
theorem segment_excludes_payload (slot : CutSlot) (ctx : Worker)
    (layout : Addr → Option Frontend.SignalRegion.Reading) (fuel : Nat) (lib : Ops.Library)
    {q : Cursor} (ht : q.terminal = none) {σ τ : DistState}
    (h : ((programWith slot ctx layout fuel lib).segment (.ok q)).run σ = some τ) :
    ∃ g r, (walkWith slot ctx layout fuel q lib).run (q.frame σ) = .ok (g, r) ∧
      g.memory = τ ∧ ∀ p, ¬ AtLoad p q.signals r := by
  change ((Prod.fst <$> (walkWith slot ctx layout fuel q lib).run (q.frame σ)).toOption.map
      Expr.Frame.memory) = some τ at h
  cases hr : (walkWith slot ctx layout fuel q lib).run (q.frame σ) with
  | error => rw [hr] at h; cases h
  | ok out =>
    obtain ⟨g, r⟩ := out
    rw [hr] at h
    cases h
    refine ⟨g, r, rfl, rfl, fun p hp => ?_⟩
    exact refuses_stop slot ctx layout q ht r hp g (walk_checked ctx lib slot layout fuel q _ _ _ hr)

/-- All finite generated runs, on every actor selected by the launch, satisfy the
same cut exclusion at a scheduled ready segment. The P9/P16 integer/dimension bindings,
allocation oracles, memory, number of preceding steps and other actors cannot remedy it.
Reachability and the presence of a fault at this PC remain open. -/
theorem generated_run_excludes_payload
    {slot : CutSlot} {plan : Ops.FillPlan} {env : VeriTile.Dist.Launch Unit}
    {σ : DistState} {threads : Agent → Option ScaleArgs} {a : ScaleArgs}
    {outer signals : List Name} {body code : List Statement} {allocs : Option (List Allocation)}
    {dims : List (Name × Expr.Scalar)} {fl : Option Expr.Floats} {fuel ℓ : Nat}
    (hb : launchBody outer body = .ok (allocs, code))
    (ha : threads a.threadAgent = some a)
    {s final : Config (Except String Cursor)} {cs : Schedule} {q : Cursor}
    (hpc : s.pc a.threadAgent = some (.ready (.ok q))) (ht : q.terminal = none)
    (run : Run (bindLaunchDims threads dims
      (rewrittenLaunchAt ℓ fuel plan env σ threads outer body signals fl slot))
        s (.agent a.threadAgent :: cs) final) :
    ∃ g r,
      (walkWith slot (Nested.entry allocs a).worker a.signalRegion fuel q
        (Ops.threadLibraryAt a.worker.mode a.worker.support a.worker.rounding plan)).run
          (q.frame s.mem) = .ok (g, r) ∧
      ∀ p, ¬ AtLoad p q.signals r := by
  cases run with
  | cons step _ =>
    cases step with
    | fire pc => rw [hpc] at pc; cases pc
    | segment pc code _ _ success =>
      rw [hpc] at pc
      cases pc
      rw [code, bindLaunchDims_program, rewrittenLaunchAt_program hb ha] at success
      obtain ⟨g, r, hw, _, hi⟩ := segment_excludes_payload _ _ _ _ _ ht success
      exact ⟨g, r, hw, hi⟩


/-! ## Pin the cut to the generated receiver

The controls below check both generated sites after the `weight` scalar rewrite.
They instantiate two ranks, four CTAs and a reduction lane
(thread 32 in CTA 1). They check allocation dispatch individually in a launch frame.
They do not assume that a full run reaches any particular line.
-/

private def args : Bindings :=
  [(`num_ranks, .integer 2), (`num_max_send_tokens, .integer 4), (`num_recv_buffer_tokens, .integer 4),
   (`hidden, .integer 8), (`num_topk, .integer 2), (`num_sms, .integer 4)]

private def raw := dropRankTensor References.CombinePatched.programP1
private def memory : DistState :=
  ⟨2, fun _ => VeriTile.Triton.MemCell.of .int (0 : Int), (DistState.single default).context⟩

private inductive BindMode | frame | all | strings

private def start (m : BindMode) : Except String (Worker × Cursor) := do
  let p ← match m with | .all => raw.bind args | _ => pure raw
  let pts ← Alloc.parts p
  let cs ← Exec.captures raw args
  let ds ← Exec.dtypeCaptures raw args
  let body := match m with
    | .strings => Params.statements (ds.map fun (n, s) => (n, Value.string s)) pts.body
    | _ => pts.body
  let (allocs, code) ← launchBody (pts.host ++ pts.binders) body
  let a0 : ScaleArgs :=
    { rank := 0, numRanks := 2, cta := ⟨0, [1]⟩, grid := [4], binders := pts.binders,
      threads := [768, 1, 1], threadCoord := [32, 0, 0], tensors := [], allocs := [],
      consts := cs, support := Ops.supportConservative }
  let a := Nested.entry allocs a0
  let q ← generatedStart a memory code [] none
  return (a.worker, (q.bindConsts a.boundConsts).bindConsts
    (raw.launchDims [(`num_tokens, 4), (`num_recv_tokens, 4)]))

private def verify (m : BindMode) (errors : List (Name × String)) : Bool :=
  match start m with
  | .error _ => Bool.false
  | .ok (w, q) =>
    let bad := w.allocs.filterMap fun al =>
      match Exec.allocate w.storage w.cta (q.frame memory) al w.tid w.consts with
      | .error e => some (al.name, e)
      | .ok _ => none
    Macro.anyNestedList (· == Payload.hidden.site) q.todo &&
    Macro.anyNestedList (· == Payload.weight.site) q.todo &&
    w.allocs.length == 24 && bad == errors

#guard verify .frame [(`recv_value, "unsupported tensor dtype")]
#guard verify .all [(`warp_channel_head_idx, "shape needs specialization"),
  (`warp_retired, "shape needs specialization")]
#guard verify .strings []

private def probe (d : VeriTile.Triton.TileDType) : Cursor :=
  let recv : Expr.Region :=
    ⟨⟨.local ⟨0, [1]⟩ 32, ⟨"recv_value"⟩, 0⟩, Expr.denseAxes [2, 8], d, Bool.false⟩
  let weight : Expr.Region :=
    ⟨⟨.local ⟨0, [1]⟩ 32, ⟨"weight"⟩, 0⟩, Expr.denseAxes [1], d, Bool.false⟩
  Cursor.start ⟨memory, [(`j, .integer 0), (`k, .integer 0),
    (`recv_value, .region recv), (`weight, .region weight)], [], none⟩ []

-- The dtype refusal is independent of the source-index refusal. The same coordinates
-- on int32 controls pass the destination check.
example : (probe .bf16).memCell Payload.hidden.dst = .error "expected one int32 cell" := by
  simp only [Cursor.memCell, Payload.dst, Expr.subscripts, Expr.eval]
  rfl
example : (probe .fp32).memCell Payload.weight.dst = .error "expected one int32 cell" := by
  simp only [Cursor.memCell, Payload.dst, Expr.subscripts, Expr.eval]
  rfl
example : ((probe .int).memCell Payload.hidden.dst).toOption.isSome = Bool.true := by
  simp only [Cursor.memCell, Payload.dst, Expr.subscripts, Expr.eval]
  rfl
example : ((probe .int).memCell Payload.weight.dst).toOption.isSome = Bool.true := by
  simp only [Cursor.memCell, Payload.dst, Expr.subscripts, Expr.eval]
  rfl

-- There is an actual demand in the projection whenever a nonempty compacted row
-- meets a nonempty tile loop. In particular the exclusion is not a zero-trip check.
theorem projected_needs_payload (heads : List Int) (tiles : Nat) (weights : Bool)
    (hp : 0 < K28Local.count heads) (ht : 0 < tiles) :
    K28Local.Access.wr (.recv 0 0) ∈ K28Local.accesses heads tiles weights := by
  unfold K28Local.accesses
  refine List.mem_append_right _ (List.mem_append_left _ ?_)
  refine List.mem_flatMap.mpr ⟨0, List.mem_range.mpr ht, ?_⟩
  unfold K28Local.tile
  refine List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ ?_))
  refine List.mem_flatMap.mpr ⟨0, List.mem_range.mpr hp, ?_⟩
  exact List.mem_flatMap.mpr ⟨0, List.mem_range.mpr (by decide), by simp⟩

example : K28Local.Access.wr (.recv 0 0) ∈ K28Local.accesses [-1, 6] 1 Bool.true :=
  projected_needs_payload _ _ _ (by decide) (by decide)

-- A serial-loop remainder around a real site satisfies the stopping predicate.
example : AtLoad .hidden [] [Unroll.unit `k 0 [Payload.hidden.site]] := by
  apply AtLoad.scope (i := `k) (v := 0) (rb := []) (t := Payload.hidden.site) (ts := [])
  · exact Unroll.unit_stop (v := 0) (t := Payload.hidden.site) (Rb := []) (by decide) rfl rfl rfl
  · exact .here []

#axiomsClean projected_needs_payload
#axiomsClean source_refused
#axiomsClean payload_refused
#axiomsClean refuses_stop
#axiomsClean segment_excludes_payload
#axiomsClean generated_run_excludes_payload

end VeriTile.Bench.K28Transfer
