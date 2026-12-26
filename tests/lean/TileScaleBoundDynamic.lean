import VeriTile.TileLang.Scale.BoundDynamic
import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.Meta.StatementAudit
import bench.tilelang.deepep_v1.intranode.References.GetDispatchLayout

/-! #2804 P16 tests: the `T.dynamic` dimensions in the start frame (`Program.launchDims`,
`ScaleArgs.toExecFrameDyn`, `Scale.bindLaunchDims`).

- **K22.** The quoted K22 reference (`GetDispatchLayout.program`) has one `T.dynamic` dimension,
  `num_tokens` (`DL:75`). On K22-shaped arguments whose captures are the `K22Consts` values (no
  `num_tokens`, as `Exec.captures` gives them), a launch value `num_tokens = 64` looks up to `64` on
  the dynamic frame, the captures and `bx` keep their values, and `bindLaunchDims` over
  `Scale.threadLaunch` starts the participant there.
- **Control.** On P9's bound frame `toExecFrameBound`, `num_tokens` is unbound
  (`k22Bound_num_tokens_unbound`).
- **Mutations.** A value outside `[0, 2^31)`, a missing value and a name that is not a `T.dynamic`
  dimension are not bound; an assignment to a dimension is refused (it is fixed). -/

namespace VeriTile.Tests.TileScaleBoundDynamic
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Scale
open VeriTile.Bench.References

/-- The K22 reference declares exactly one `T.dynamic` dimension. -/
theorem k22_dynamicDims : GetDispatchLayout.program.dynamicDims = [`num_tokens] := by decide

/-- The launch value of `num_tokens`. -/
def vals : List (Name × Int) := [(`num_tokens, 64)]

def dims : List (Name × Expr.Scalar) := GetDispatchLayout.program.launchDims vals

theorem dims_eq : dims = [(`num_tokens, .integer 64)] := rfl

/-- The capture values of `K22Consts` (`DL:69–71`), plus two factory arguments; no `num_tokens`. -/
def k22Captures : List (Name × Expr.Scalar) :=
  [(`threads, .integer 256), (`experts_per_sm, .integer 4), (`ranks_per_sm, .integer 8),
    (`num_experts, .integer 32), (`num_ranks, .integer 8)]

/-- K22-shaped arguments: one rank, grid `[2]` with binder `bx`, CTA 1, thread 5 of 256. -/
def args : ScaleArgs :=
  { rank := 0, numRanks := 1, cta := ⟨0, [1]⟩, grid := [2], binders := [`bx],
    threads := [256, 1, 1], threadCoord := [5, 0, 0], support := Ops.supportConservative,
    consts := k22Captures }

def state1 : DistState := DistState.single default

#guard args.valid

theorem toExecFrameDyn_ok : ∃ g, args.toExecFrameDyn dims state1 none = .ok g := ⟨_, rfl⟩

/-- **P16 on K22.** On the dynamic frame `num_tokens` looks up to its launch value, while `threads`
and `bx` keep their P9 bindings. -/
theorem dyn_frame {g : Expr.Frame} (hg : args.toExecFrameDyn dims state1 none = .ok g) :
    g.names.lookup `num_tokens = some (.integer 64) ∧
      g.names.lookup `threads = some (.integer 256) ∧ g.names.lookup `bx = some (.integer 1) := by
  obtain ⟨f, hf, -⟩ := toExecFrameDyn_spec hg
  obtain ⟨e, he, -⟩ := toExecFrameBound_spec hf
  refine ⟨?_, ?_, ?_⟩
  · exact toExecFrameDyn_lookup_dim hg (by decide) rfl rfl
      (Program.launchDims_lookup (by rw [k22_dynamicDims]; simp) rfl (by decide) (by decide))
  · exact toExecFrameDyn_lookup_of_some hf hg
      (toExecFrameBound_lookup_const hf (v := 256) (by decide) rfl rfl rfl)
  · exact toExecFrameDyn_lookup_of_some hf hg (toExecFrameBound_lookup_of_some he hf
      (ScaleArgs.toExecFrame_lookup_binder he (i := 0) (by decide)))

/-- Control: P9's bound frame leaves `num_tokens` unbound. -/
theorem bound_num_tokens_unbound :
    (args.toExecFrameBound state1 none).map (fun g => g.names.lookup `num_tokens) = .ok none := rfl

/-- The launch's only participant. -/
noncomputable def participants : Agent → Option ScaleArgs := fun t =>
  if t = args.threadAgent then some args else none

theorem participants_self : participants args.threadAgent = some args := if_pos rfl

/-- The launch: `bindLaunchDims` over `Scale.threadLaunch` starts the participant at the dynamic
frame, where `num_tokens` is `64`. -/
theorem launch_start (env : Dist.Launch Unit) (body : List Statement) {p : Cursor}
    (hp : args.initialCursor state1 body [] none = .ok p) :
    ∃ g, args.toExecFrameDyn dims state1 none = .ok g ∧
      (bindLaunchDims participants dims (threadLaunch env state1 participants body [])).start
          args.threadAgent = some (.ok ((p.bindConsts args.boundConsts).bindConsts dims)) ∧
      ((p.bindConsts args.boundConsts).bindConsts dims).names.lookup `num_tokens =
        some (.integer 64) := by
  obtain ⟨g, hg, hs, hn, -⟩ := bindLaunchDims_start_frame
    (L := threadLaunch env state1 participants body []) participants_self
    (threadLaunch_start participants_self) hp
  exact ⟨g, hg, hs, by rw [hn]; exact (dyn_frame hg).1⟩

/-! ## Mutations and controls -/

/-- The names and integer values of launch dimensions, for the `#guard`s (`Expr.Scalar` has no `BEq`). -/
def ints (ds : List (Name × Expr.Scalar)) : List (Name × Option Int) :=
  ds.map fun | (n, .integer v) => (n, some v) | (n, _) => (n, none)

/-- A direct kernel declaring `M` by `T.const` and `a, b` by `T.dynamic`. -/
def toy : Program :=
  { mode := .tileScale, layouts := [], jit := none,
    definition := .direct ⟨`k, [],
      [.assign (.variable `M) (.call `T.const [.pos (.string "M")]),
       .assign (.unpack [`a, `b]) (.call `T.dynamic [.pos (.string "a, b")])]⟩ }

-- An assignment to `num_tokens` is refused on the dynamic frame: it is fixed.
#guard match args.toExecFrameDyn dims state1 none with
  | .ok g => g.fixed.contains `num_tokens && g.fixed.contains `threads
  | .error _ => Bool.false

-- A value outside `[0, 2^31)` is not bound.
#guard ints (GetDispatchLayout.program.launchDims [(`num_tokens, 2^31)]) == []
#guard ints (GetDispatchLayout.program.launchDims [(`num_tokens, -1)]) == []
#guard ints (GetDispatchLayout.program.launchDims [(`num_tokens, 2^31 - 1)]) ==
  [(`num_tokens, some (2^31 - 1))]
-- A missing value is not bound, and the frame read of `num_tokens` stays unbound.
#guard ints (GetDispatchLayout.program.launchDims []) == []
#guard match args.toExecFrameDyn (GetDispatchLayout.program.launchDims []) state1 none with
  | .ok g => (g.names.lookup `num_tokens).isNone
  | .error _ => Bool.false
-- A value for a name that is not a `T.dynamic` dimension (`num_topk` is a factory argument) is
-- not bound.
#guard ints (GetDispatchLayout.program.launchDims [(`num_topk, 8), (`num_tokens, 64)]) ==
  [(`num_tokens, some 64)]
-- `T.const` is not `T.dynamic`; an unpacking `T.dynamic` declares each name.
#guard toy.dynamicDims == [`a, `b]

/-- With no dimensions the launch is P9's. -/
theorem launch_nil (env : Dist.Launch Unit) (body : List Statement) :
    bindLaunchDims participants [] (threadLaunch env state1 participants body []) =
      bindLaunch participants (threadLaunch env state1 participants body []) :=
  bindLaunchDims_nil _ _

#axiomsClean k22_dynamicDims
#axiomsClean dims_eq
#axiomsClean dyn_frame
#axiomsClean bound_num_tokens_unbound
#axiomsClean launch_start
#axiomsClean launch_nil
#axiomsClean VeriTile.TileLang.Scale.toExecFrameDyn_lookup_dim
#axiomsClean VeriTile.TileLang.Scale.toExecFrameDyn_lookup_of_some
#axiomsClean VeriTile.TileLang.Program.launchDims_lookup
#axiomsClean VeriTile.TileLang.Scale.bindLaunchDims_start_frame
#axiomsClean VeriTile.TileLang.Scale.bindLaunchDims_nil
#axiomsClean VeriTile.TileLang.Scale.Cursor.bindLaunchDims_scoped

end VeriTile.Tests.TileScaleBoundDynamic
