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

/-- Collect RHS expression calls `place = callee(args)` from a `Statement`. -/
def collectAssignCallsFuel : Nat → Statement → List (Place × Name × List Argument)
  | 0, _ => []
  | fuel + 1, s =>
    match s with
    | .assign dst (.call f as) => [(dst, f, as)]
    | .branch _ yes no => yes.flatMap (collectAssignCallsFuel fuel) ++ no.flatMap (collectAssignCallsFuel fuel)
    | .loop _ _ _ body => body.flatMap (collectAssignCallsFuel fuel)
    | .kernel _ _ body => body.flatMap (collectAssignCallsFuel fuel)
    | .role _ body => body.flatMap (collectAssignCallsFuel fuel)
    | .whileLoop _ body => body.flatMap (collectAssignCallsFuel fuel)
    | _ => []

/-- Extract all RHS expression calls from a `Program`. -/
def programAssignCalls : Program → List (Place × Name × List Argument)
  | ⟨_, _, _, .factory _ _ primFunc _⟩ => primFunc.body.flatMap (collectAssignCallsFuel 16)
  | ⟨_, _, _, .direct proc⟩ => proc.body.flatMap (collectAssignCallsFuel 16)

/-- Look up a keyword argument value by key name in a parsed call's argument list. -/
def kwArg? (key : Name) (args : List Argument) : Option Value :=
  args.findSome? fun
    | .keyword k v => if k == key then some v else none
    | _ => none

/-- Parse `T.address_of(buf[offsetExpr])` from an AST value into `(bufName, offsetExpr)`. -/
def parseAddressOf? : Value → Option (Name × Value)
  | .call `T.address_of [.pos (.index buf [.atIndex offExpr])] => some (buf, offExpr)
  | _ => none

/-- Evaluate a natural-number expression from `_kernel_get_block`'s AST under concrete
rank `pe` (from `rank[0] = T.get_rank()`), CTA index `bx`, and chunk size `block_M`. -/
def evalNatExpr? (pe bx block_M : Nat) : Value → Option Nat
  | .integer n => some n
  | .ident `bx => some bx
  | .ident `block_M => some block_M
  | .index `rank [.atIndex (.integer 0)] => some pe
  | .binary .mul x y => do
    let vx ← evalNatExpr? pe bx block_M x
    let vy ← evalNatExpr? pe bx block_M y
    pure (vx * vy)
  | .binary .add x y => do
    let vx ← evalNatExpr? pe bx block_M x
    let vy ← evalNatExpr? pe bx block_M y
    pure (vx + vy)
  | .binary .xor x y => do
    let vx ← evalNatExpr? pe bx block_M x
    let vy ← evalNatExpr? pe bx block_M y
    pure (vx ^^^ vy)
  | _ => none

/-- Structured summary of `T.get_block`'s four keyword operands extracted directly from the AST. -/
structure ExtractedGetBlock where
  srcBuf : Name
  srcOffset : Value
  dstBuf : Name
  dstOffset : Value
  sizeExpr : Value
  srcPeExpr : Value
  deriving Repr, BEq

/-- Parse `T.get_block(src=T.address_of(src[...]), dst=T.address_of(dst[...]), size=..., src_pe=...)`
straight from a parsed call's keyword arguments. -/
def extractGetBlock? (args : List Argument) : Option ExtractedGetBlock := do
  let srcV ← kwArg? `src args
  let dstV ← kwArg? `dst args
  let sizeExpr ← kwArg? `size args
  let srcPeExpr ← kwArg? `src_pe args
  let (srcBuf, srcOffset) ← parseAddressOf? srcV
  let (dstBuf, dstOffset) ← parseAddressOf? dstV
  pure { srcBuf, srcOffset, dstBuf, dstOffset, sizeExpr, srcPeExpr }

/-- `program` binds `rank[0] = T.get_rank()` as its sole rank query. -/
theorem program_rank_query_exact :
    (programAssignCalls program).filter (fun c => c.2.1 == `T.get_rank) =
      [(.index `rank [.atIndex (.integer 0)], `T.get_rank, [])] :=
  rfl

/-- `program` contains the exact statement-level TileScale calls `T.get_block` and `T.fence_sys`. -/
theorem program_calls_shape :
    (programInvokes program).map Prod.fst = [`T.get_block, `T.fence_sys] := by
  decide +kernel

/-- Exact AST arguments of both statement-level calls in `programInvokes program`:
`T.get_block(src=T.address_of(src[bx * block_M]), dst=T.address_of(dst[bx * block_M]),
size=block_M, src_pe=rank[0] ^ 1)` followed by `T.fence_sys()`. Mutating any keyword
operand (`src`, `dst`, `size`, `src_pe`, buffer names, or `bx * block_M` offset) breaks
this theorem. -/
theorem program_calls_exact :
    programInvokes program =
      [(`T.get_block,
          [.keyword `src (.call `T.address_of
              [.pos (.index `src [.atIndex (.binary .mul (.ident `bx) (.ident `block_M))])]),
           .keyword `dst (.call `T.address_of
              [.pos (.index `dst [.atIndex (.binary .mul (.ident `bx) (.ident `block_M))])]),
           .keyword `size (.ident `block_M),
           .keyword `src_pe (.binary .xor (.index `rank [.atIndex (.integer 0)]) (.integer 1))]),
       (`T.fence_sys, [])] :=
  rfl

/-- Extract the flat region-name string from a simple buffer identifier. -/
def bufRegionName : Name → String
  | .str .anonymous s => s
  | n => n.toString

/-- Lower a parsed statement-level TileScale call `(callee, args)` directly from its AST
arguments under rank `pe`, CTA index `bx`, chunk size `block_M`, and issuing agent `issuer`.
For `T.get_block`, `src`, `dst`, `size`, and `src_pe` are extracted and evaluated straight
from the AST keyword arguments rather than supplied by hand. -/
def lowerParsedCall (call : Name × List Argument) (pe bx block_M : Nat) (issuer : Agent) :
    Option Instance :=
  match call with
  | (`T.get_block, args) => do
    let g ← extractGetBlock? args
    let srcBase ← evalNatExpr? pe bx block_M g.srcOffset
    let dstBase ← evalNatExpr? pe bx block_M g.dstOffset
    let sz ← evalNatExpr? pe bx block_M g.sizeExpr
    let srcPe ← evalNatExpr? pe bx block_M g.srcPeExpr
    let srcRegion := bufRegionName g.srcBuf
    let dstRegion := bufRegionName g.dstBuf
    let srcAddrs := (List.range sz).map fun off => ⟨.global srcPe, srcRegion, srcBase + off⟩
    let dstAddrs := (List.range sz).map fun off => ⟨.global pe, dstRegion, dstBase + off⟩
    Rows.TileScale.«get_block».instantiate
      { issuer := issuer
        cells := []
        src := srcAddrs
        dst := dstAddrs
        word := ⟨.global pe, dstRegion, dstBase⟩
        value := 0 }
  | (`T.fence_sys, []) =>
    Rows.TileScale.«fence_sys».instantiate
      { issuer := issuer
        cells := []
        src := []
        dst := []
        word := ⟨.global pe, "dst", 0⟩
        value := 0 }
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
evaluating `T.get_block`'s keyword arguments (`src`, `dst`, `size = block_M`,
`src_pe = rank[0] ^ 1`) directly from the AST and lowering both calls yields W1 plain
load-store lanes from `⟨.global (pe ^^^ 1), "src", bx * block_M + off⟩` to
`⟨.global pe, "dst", bx * block_M + off⟩` (`off < block_M`), followed by W6 `.fence .plain`. -/
theorem program_lower_calls (pe bx block_M : Nat) (issuer : Agent) :
    (programInvokes program).map (fun c => lowerParsedCall c pe bx block_M issuer) =
      [some (.lanes ((List.range block_M).map fun off =>
          [.access .load ⟨.global (pe ^^^ 1), "src", bx * block_M + off⟩ .plain,
           .access .store ⟨.global pe, "dst", bx * block_M + off⟩ .plain])),
       some (.events [.fence .plain])] := by
  have hlen :
      ((List.range block_M).map fun off =>
        (⟨.global (pe ^^^ 1), "src", bx * block_M + off⟩ : Addr)).length =
      ((List.range block_M).map fun off =>
        (⟨.global pe, "dst", bx * block_M + off⟩ : Addr)).length := by
    simp
  have hgb := get_block_lowers_to_plain_ld_st
    { issuer := issuer
      cells := []
      src := (List.range block_M).map fun off => ⟨.global (pe ^^^ 1), "src", bx * block_M + off⟩
      dst := (List.range block_M).map fun off => ⟨.global pe, "dst", bx * block_M + off⟩
      word := ⟨.global pe, "dst", bx * block_M⟩
      value := 0 } hlen
  have hfs := fence_sys_lowers_to_plain_fence
    { issuer := issuer, cells := [], src := [], dst := [],
      word := ⟨.global pe, "dst", 0⟩, value := 0 }
  change [Rows.TileScale.«get_block».instantiate
      { issuer := issuer
        cells := []
        src := (List.range block_M).map fun off => ⟨.global (pe ^^^ 1), "src", bx * block_M + off⟩
        dst := (List.range block_M).map fun off => ⟨.global pe, "dst", bx * block_M + off⟩
        word := ⟨.global pe, "dst", bx * block_M⟩
        value := 0 },
    Rows.TileScale.«fence_sys».instantiate
      { issuer := issuer, cells := [], src := [], dst := [],
        word := ⟨.global pe, "dst", 0⟩, value := 0 }] = _
  rw [hgb, hfs]
  congr 1
  congr 1
  congr 1
  have hzip : ∀ (l : List Nat) (f g : Nat → Addr) (h : Addr → Addr → List Event),
      ((l.map f).zip (l.map g)).map (fun (s, d) => h s d) = l.map (fun i => h (f i) (g i)) := by
    intro l f g h
    induction l with
    | nil => rfl
    | cons a t ih => simp [ih]
  exact hzip (List.range block_M) _ _ (fun s d => [.access .load s .plain, .access .store d .plain])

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
#axiomsClean program_rank_query_exact
#axiomsClean program_calls_shape
#axiomsClean program_calls_exact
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
