-- Source: tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b testing/python/distributed/primitives/comm/test_put_get.py:35-49
-- Licence: MIT
-- Changes: transcribed to Lean, one factory projection without host test driver
import VeriTile.TileLang
import VeriTile.TileLang.Scale.Comm
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! #2683 Step 2B. Source projection of `test_put_get.py`, `_kernel_get_block.main`
(`tile-ai/tilescale@71e71457d40ed6e6a2dad297936bfdbff21d104b`, lines 35–49).

The verbatim `tilescale { ... }` quotation of `_kernel_get_block` stops at `T.fence_sys()`
because `T.fence_sys` is not in the frozen `syntacticCall` allowlist (`FrozenDefinitions.tsv`).
Following `#2580` / `#2582`:
- `run_cmd` checks the exact parser refusal on the verbatim quotation and verifies that
  dropping `T.fence_sys()` alone allows the quotation to parse;
- `controlProgram` is that parser-and-admission control only (it does not replace the
  verbatim source);
- `program` restores `.invoke `T.fence_sys []` to `controlProgram`'s kernel body, yielding
  the exact typed `Program` AST of `_kernel_get_block` on which E-TS5 `checkNoncoherentLoads`
  and the §5.5 primitive lowerings (`Rows.TileScale.«get_block»`, `Rows.TileScale.«fence_sys»`)
  are checked directly.

The AST comparison is in `bench/tilelang/p2p/check_sources.py`. -/

namespace VeriTile.Bench.TileScaleP2P.References.P2PGetBlock
open Lean VeriTile.TileLang VeriTile.TileLang.Scale
open VeriTile.Dist VeriTile.Dist.Primitive

-- Checked verbatim parser refusal (#2580 / #2582): `T.fence_sys` is outside the frozen
-- `syntacticCall .tileScale` allowlist, and is the sole parser obstruction in `_kernel_get_block`.
run_cmd do
  let text := r#"def program : Program := tilescale {
  def _kernel_get_block(M, num_rank, block_M, threads): {
    @T.prim_func def main(dst: T.Tensor((M), "float32"), src: T.Tensor((M), "float32")): {
      with T.Kernel(T.ceildiv(M, block_M), threads=threads) as (bx): {
        rank = T.alloc_local([1], "uint64");
        rank[0] = T.get_rank();
        T.get_block(src=T.address_of(src[bx * block_M]), dst=T.address_of(dst[bx * block_M]), size=block_M, src_pe=rank[0] ^ 1);
        T.fence_sys()
      }
    };
    return main
  }
}"#
  let env ← Lean.getEnv
  match Lean.Parser.runParserCategory env `command text with
  | .ok _ => throwError "unexpected acceptance of T.fence_sys outside frozen syntacticCall"
  | .error msg =>
    unless msg == "<input>:13:0: outside the VeriTile.TileLang.Mode.tileScale call grammar: T.fence_sys" do
      throwError "unexpected diagnostic: {msg}"
  -- Parser control only: removing `T.fence_sys()` alone allows the quotation to parse.
  let control := text.replace ";\n        T.fence_sys()" ""
  if let .error msg := Lean.Parser.runParserCategory env `command control then
    throwError "fence_sys removal parser control failed: {msg}"

/-- Parser-and-admission control only: `_kernel_get_block` without the trailing `T.fence_sys()`.
Does not replace the verbatim source; used to check admission of the remaining body and to
construct the exact verbatim AST `program` by appending `.invoke `T.fence_sys []`. -/
def controlProgram : Program := tilescale {
  def _kernel_get_block(M, num_rank, block_M, threads): {
    @T.prim_func def main(dst: T.Tensor((M), "float32"), src: T.Tensor((M), "float32")): {
      with T.Kernel(T.ceildiv(M, block_M), threads=threads) as (bx): {
        rank = T.alloc_local([1], "uint64");
        rank[0] = T.get_rank();
        T.get_block(src=T.address_of(src[bx * block_M]), dst=T.address_of(dst[bx * block_M]), size=block_M, src_pe=rank[0] ^ 1)
      }
    };
    return main
  }
}

/-- Helper that appends a trailing statement inside the sole `T.Kernel` body of a factory `Program`. -/
private def appendToKernelBody (p : Program) (extra : Statement) : Program :=
  match p.definition with
  | .factory outer macros prim ret =>
    let body' := prim.body.map fun
      | .kernel grid binders stmts => .kernel grid binders (stmts ++ [extra])
      | s => s
    { p with definition := .factory outer macros { prim with body := body' } ret }
  | .direct _ => p

/-- Exact typed `Program` AST of `_kernel_get_block` from `test_put_get.py:35-49`,
restoring `.invoke `T.fence_sys []` at the end of the `T.Kernel` body of `controlProgram`. -/
def program : Program :=
  appendToKernelBody controlProgram (.invoke `T.fence_sys [])

/-- The parser/admission control passes full `Program.accepted` and E-TS5 `checkNoncoherentLoads`. -/
theorem controlProgram_accepted :
    controlProgram.accepted = Bool.true ∧
    controlProgram.noncoherentLoadsAccepted = Bool.true ∧
    controlProgram.noncoherentViolations = [] ∧
    controlProgram.checkNoncoherentLoads = .ok () := by
  decide +kernel

/-- The exact verbatim AST `program` passes the E-TS5 noncoherent-load check (`checkNoncoherentLoads`),
while `Program.accepted` remains `false` solely because `T.fence_sys` is outside the frozen
`syntacticCall` / `tileScaleOp` admission tables. -/
theorem program_noncoherent_and_admission_boundary :
    program.noncoherentLoadsAccepted = Bool.true ∧
    program.noncoherentViolations = [] ∧
    program.checkNoncoherentLoads = .ok () ∧
    program.accepted = Bool.false := by
  decide +kernel

/-! ## AST inspection and §5.5 primitive lowering -/

/-- Fuel-bounded structural traversal of statement-level `(callee, args)` invocations. -/
def collectStmtFuel : Nat → Statement → List (Name × List Argument)
  | 0, _ => []
  | fuel + 1, s =>
    match s with
    | .invoke f as => [(f, as)]
    | .branch _ yes no => yes.flatMap (collectStmtFuel fuel) ++ no.flatMap (collectStmtFuel fuel)
    | .loop _ _ _ body => body.flatMap (collectStmtFuel fuel)
    | .kernel _ _ body => body.flatMap (collectStmtFuel fuel)
    | .role _ body => body.flatMap (collectStmtFuel fuel)
    | .whileLoop _ body => body.flatMap (collectStmtFuel fuel)
    | _ => []

/-- Extract all statement-level `T.*` calls from a `Program`. -/
def programInvokes : Program → List (Name × List Argument)
  | ⟨_, _, _, .factory _ _ primFunc _⟩ => primFunc.body.flatMap (collectStmtFuel 16)
  | ⟨_, _, _, .direct proc⟩ => proc.body.flatMap (collectStmtFuel 16)

/-- `program` contains the exact statement-level TileScale calls `T.get_block` and `T.fence_sys`. -/
theorem program_calls_shape :
    (programInvokes program).map Prod.fst = [`T.get_block, `T.fence_sys] := by
  decide +kernel

/-- Lower a parsed statement-level TileScale call from `_kernel_get_block` through its
PrimitiveSources §5.5 row (`Rows.TileScale.«get_block»` or `Rows.TileScale.«fence_sys»`). -/
def lowerParsedCall (callee : Name) (x : Args) : Option Instance :=
  match callee with
  | `T.get_block => Rows.TileScale.«get_block».instantiate x
  | `T.fence_sys => Rows.TileScale.«fence_sys».instantiate x
  | _ => none

/-- `T.get_block` lowers via `Rows.TileScale.«get_block»` (`Scale.Comm.copy_lane_eq_ld_st`)
to W1 plain per-cell loads from `x.src` followed by plain stores to `x.dst`. -/
theorem get_block_lowers_to_plain_ld_st (x : Args) (h : x.src.length = x.dst.length) :
    Rows.TileScale.«get_block».instantiate x =
      some (.lanes ((x.src.zip x.dst).map fun (s, d) =>
        [.access .load s .plain, .access .store d .plain])) :=
  (Comm.copy_lane_eq_ld_st Rows.TileScale.«get_block» (by simp [Comm.copyRows]) x h).1

/-- `T.fence_sys` lowers via `Rows.TileScale.«fence_sys»` to W6 `.fence .plain`
(system scope stated, no memory order granted). -/
theorem fence_sys_lowers_to_plain_fence (x : Args) :
    Rows.TileScale.«fence_sys».instantiate x = some (.events [.fence .plain]) :=
  rfl

/-- `T.get_rank` emits no S2/S4 event (`Scale.Comm.get_rank_eq_dl`). -/
theorem get_rank_no_event (x : Args) :
    Rows.TileScale.«get_rank».instantiate x = some (.events []) :=
  (Comm.get_rank_eq_dl x).1.trans (Comm.get_rank_eq_dl x).2

/-- Direct AST-to-§5.5 lowering theorem on `programInvokes program`:
the two calls in `_kernel_get_block` lower in order to W1 plain load-store lanes
(`T.get_block`) and W6 `.fence .plain` (`T.fence_sys`). -/
theorem program_lower_calls (x : Args) (h : x.src.length = x.dst.length) :
    (programInvokes program).map (fun c => lowerParsedCall c.1 x) =
      [some (.lanes ((x.src.zip x.dst).map fun (s, d) =>
          [.access .load s .plain, .access .store d .plain])),
       some (.events [.fence .plain])] := by
  have h1 := get_block_lowers_to_plain_ld_st x h
  have h2 := fence_sys_lowers_to_plain_fence x
  change [lowerParsedCall `T.get_block x, lowerParsedCall `T.fence_sys x] = _
  simp only [lowerParsedCall, h1, h2]

/-- W1 control: no event emitted by `T.get_block` starts or ends a `SyncEdge` on its own. -/
theorem get_block_no_syncEdge (x : Args) (h : x.src.length = x.dst.length)
    {ls : List (List Event)} {lane : List Event} {e : Event}
    (hl : Rows.TileScale.«get_block».instantiate x = some (.lanes ls))
    (hlane : lane ∈ ls) (he : e ∈ lane)
    (reach : ShmemReach) (p : Addr) (a : Agent) (other : Agent × Event) :
    ¬ SyncEdge reach p (a, e) other ∧ ¬ SyncEdge reach p other (a, e) := by
  rw [get_block_lowers_to_plain_ld_st x h] at hl
  cases hl
  obtain ⟨⟨s, d⟩, _, rfl⟩ := List.mem_map.mp hlane
  simp only [List.mem_cons, List.not_mem_nil, or_false] at he
  rcases he with rfl | rfl
  · constructor
    · rintro ⟨_, _, _, hr, _, _⟩
      simp [Event.releaseOf?, AccessKind.writes] at hr
    · exact not_syncEdge_of_plain (c := .word s) (.inr rfl)
  · constructor
    · exact not_syncEdge_of_plain (c := .word d) (.inl rfl)
    · rintro ⟨_, _, _, _, ha, _⟩
      simp [Event.acquireOf?, AccessKind.reads] at ha

/-- W6 control: `T.fence_sys` lowers to `.fence .plain`, which neither starts nor ends a `SyncEdge`. -/
theorem fence_sys_no_syncEdge (reach : ShmemReach) (p : Addr) (a : Agent) (other : Agent × Event) :
    ¬ SyncEdge reach p (a, .fence .plain) other ∧
    ¬ SyncEdge reach p other (a, .fence .plain) := by
  constructor
  · rintro ⟨_, _, _, hr, _, _⟩
    simp [Event.releaseOf?] at hr
  · rintro ⟨_, _, _, _, ha, _⟩
    simp [Event.acquireOf?] at ha

#axiomsClean controlProgram_accepted
#axiomsClean program_noncoherent_and_admission_boundary
#axiomsClean program_calls_shape
#axiomsClean get_block_lowers_to_plain_ld_st
#axiomsClean fence_sys_lowers_to_plain_fence
#axiomsClean get_rank_no_event
#axiomsClean program_lower_calls
#axiomsClean get_block_no_syncEdge
#axiomsClean fence_sys_no_syncEdge

/--
info: Trust assumptions used by program_lower_calls:
  none
-/
#guard_msgs in #print_trust_assumptions program_lower_calls

/--
info: Trust assumptions used by program_noncoherent_and_admission_boundary:
  none
-/
#guard_msgs in #print_trust_assumptions program_noncoherent_and_admission_boundary

end VeriTile.Bench.TileScaleP2P.References.P2PGetBlock
