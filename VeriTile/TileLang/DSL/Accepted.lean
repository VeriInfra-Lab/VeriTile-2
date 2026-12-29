import VeriTile.TileLang.DSL.Ast
import VeriTile.TileLang.DSL.Exports
import VeriTile.TileLang.DSL.Transfer
import VeriTile.TileLang.DSL.NoncoherentCheck

/-! Executable admission of a manually constructed or quoted source Program. It checks
the source subset only; type/shape specialization and target-specific contracts
are separate from admission.

The A3.1 signature (#83) covers the shapes of the typed source types in `Ast.lean` and
the exclusion list: `syntacticCall_tileLang_excluded` and `syntacticCall_tileLang_closed`
state which `T.` names the TileLang classifier rejects. That a quotation naming one of
them fails to parse is established by the parser tests in tests/lean/TileLangSyntax.lean,
which run every listed name through the real parser; it is not a signed theorem.
`Program.accepted` is not signed. -/
namespace VeriTile.TileLang
open Lean

def sourceIdentifier : Name → Bool
  | .str .anonymous s => (s.toList.head?.any fun c => c.isAlpha || c == '_') &&
      s.toList.all (fun c => c.isAlphanum || c == '_') &&
      !["if","else","return","import","from","def","for","with","as","True","False","None",
        "lambda","while","yield","pass","class","break","continue","assert","and","or","not",
        "in","T","math","tilelang","global","nonlocal","elif","try","except","finally",
        "async","await","del","is","raise"].contains s
  | _ => false

/-- A name of an explicit WGMMA, TCGen05 or proxy-fence instruction: one of six opcode
prefixes, or one of six exports named below. At tile-ai/tilelang@35850c06:
- `tilelang/language/builtin.py` L540 `warpgroup_arrive`, L549 `warpgroup_commit_batch`,
  L558 `warpgroup_wait` and L872 `wait_wgmma` call the device functions of
  `src/tl_templates/cuda/intrin.h` L70–99, which call CUTLASS `cute::warpgroup_arrive`,
  `warpgroup_commit_batch` and `warpgroup_wait` (`wgmma.fence`, `wgmma.commit_group`,
  `wgmma.wait_group`);
- `tilelang/language/allocate.py` L253 `alloc_tmem` and `builtin.py` L277 `deallocate_tmem`
  are lowered by `src/cuda/transform/lower_shared_tmem.cc` to the device functions of
  `src/tl_templates/cuda/tcgen_05.h` L15–58, `tcgen05.alloc` and `tcgen05.dealloc`.
The method and the names kept are in documents/TileLangSubset.md (Explicit exclusions). -/
def explicitInstruction (field : String) : Bool :=
  ["wgmma", "tcgen05", "ptx_wgmma", "ptx_tcgen05", "fence_proxy", "ptx_fence_proxy"].any
    (fun opcode => field == opcode || field.startsWith (opcode ++ "_")) ||
  ["wait_wgmma", "warpgroup_arrive", "warpgroup_commit_batch", "warpgroup_wait",
   "alloc_tmem", "deallocate_tmem"].contains field

def syntacticCall (mode : Mode) (name : Name) : Bool :=
  match name with
  | .str `T field =>
    let low := explicitInstruction field
    (mode != .tileLang || !low) && (exportedNames.contains field ||
      (mode == .tileScale && (low || ["copy", "atomic_add", "tma_copy", "alloc_shared",
        -- #94 (owner 2026-12-10, item 9.17): the TileScale names of #94, #179 (K22–K28 at
        -- 9ba8a605) and #221 (examples/distributed/allreduce at 71e7145), added in one go
        "ld", "st", "put_warp", "get_warp", "put_block", "get_block",
        "wait_eq", "wait_ne", "wait_ge", "wait_le", "wait_gt", "wait_lt",
        "sync_blocks", "barrier_blocks", "get_rank", "get_num_ranks", "warp_any",
        "multimem_ld_reduce", "multimem_st", "MultimemReduceOp",
        -- #2595 (sub-step 2.1, Q2): distributed uint32 atomic add (comm.py:122 at 71e71457)
        "atom_add"].contains field)))
  | _ => name == `math.ceil || sourceIdentifier name

/-- Signed (#83, A3.1). The exclusion list: the pinned exports that the TileLang
classifier rejects as calls and values, exactly these 27, the exports that satisfy
`explicitInstruction`. The parser applies `syntacticCall` in `validateUnit`; the parse
failures are tested, not proved (tests/lean/TileLangSyntax.lean). -/
theorem syntacticCall_tileLang_excluded :
    exportedNames.filter (fun field => !syntacticCall .tileLang (.str `T field)) =
      ["alloc_tmem", "deallocate_tmem", "fence_proxy_async", "ptx_tcgen05_mma_blockscaled_ss", "ptx_tcgen05_mma_ss",
       "ptx_tcgen05_mma_ts", "ptx_wgmma_rs", "ptx_wgmma_sp_rs", "ptx_wgmma_sp_ss", "ptx_wgmma_ss",
       "tcgen05_after_thread_sync", "tcgen05_before_thread_sync", "tcgen05_cp_warpx4",
       "tcgen05_gemm", "tcgen05_gemm_blockscaled", "tcgen05_gemm_sp", "tcgen05_mma",
       "tcgen05_mma_arrive", "tcgen05_mma_blockscaled", "tcgen05_sf_warp_transpose",
       "wait_wgmma", "warpgroup_arrive", "warpgroup_commit_batch", "warpgroup_wait",
       "wgmma_gemm", "wgmma_gemm_sp", "wgmma_mma"] := by
  decide +kernel

/-- Signed (#83, A3.1). In TileLang mode the classifier accepts as a call name only a
pinned export outside `explicitInstruction`, `math.ceil` or an unqualified source
identifier. It rejects every other qualified name. -/
theorem syntacticCall_tileLang_closed (n : Name) (h : syntacticCall .tileLang n = true) :
    (∃ field, n = .str `T field ∧ exportedNames.contains field = true ∧
      explicitInstruction field = false) ∨
    n = `math.ceil ∨ sourceIdentifier n = true := by
  unfold syntacticCall at h
  split at h
  · rename_i field
    refine .inl ⟨field, rfl, ?_⟩
    revert h
    cases explicitInstruction field <;>
      simp [show (Mode.tileLang == Mode.tileScale) = false from rfl,
        show (Mode.tileLang != Mode.tileLang) = false from rfl]
  · exact .inr (by simpa using h)

def sourceValueName (n : Name) : Bool := sourceIdentifier n || match n with
  | .str base field => (sourceIdentifier base && ["shape", "dtype"].contains field) ||
      (base == `T && ["float16", "float32", "bfloat16", "int32", "int64", "bool"].contains field) ||
      n == `T.GemmWarpPolicy.FullRow
  | _ => false

private def coordinate (bound : List Name) : Value → Bool
  | .ident n => bound.contains n
  | .integer _ => true
  | .binary op x y => [.add, .sub, .mul, .floorDiv, .mod].contains op &&
      coordinate bound x && coordinate bound y
  | .list xs | .tuple xs => xs.attach.all fun ⟨x, _⟩ => coordinate bound x
  | _ => false
termination_by v => sizeOf v
decreasing_by all_goals decreasing_tactic

/-- A syntactic layout helper can only return a layout of its input's shape,
whose index mapping is built from numeric literals and the bound coordinates. -/
def LayoutHelper.valid (h : LayoutHelper) : Bool :=
  sourceIdentifier h.name && h.name != `range && sourceIdentifier h.param &&
  (match h.shape with | .ident n => n == .str h.param "shape" | _ => false) &&
  !h.coordinates.isEmpty && h.coordinates.all sourceIdentifier && h.coordinates.Nodup &&
  coordinate h.coordinates h.mapping

private def fits (args : List Argument) (count : Nat) (keys : List Name := []) : Bool := Id.run do
  let pos := args.takeWhile fun | .pos _ => true | _ => false
  let rest := args.drop pos.length
  let actual := rest.filterMap fun | .keyword k _ => some k | _ => none
  return pos.length == count && actual.length == rest.length && actual.length == keys.length &&
    keys.all actual.contains

/-- Binders of an admitted loop header: one per `T.Parallel` extent, one per
`T.Persistent` domain entry, otherwise one. -/
def loopBinders (iter : Name) (args : List Argument) : Nat :=
  if iter == `T.Parallel then args.length else match iter, args with
    | `T.Persistent, .pos (.list d) :: _ => d.length
    | _, _ => 1

/-- The pinned Python signature of a tile operator or annotation (A3.6, #88): every
parameter in declaration order, how many leading ones are required, and how many
leading ones admission accepts. The rest (`annotations`, `batch`, `mbar`, hardware
hints) parse but are not admitted; in TileLang mode any other keyword fails to parse. -/
structure TileSignature where
  params : List Name
  required : Nat
  admitted : Nat

/-- Signatures at tile-ai/tilelang@35850c06, from the binding the CUDA facade exports. -/
def tileSignature? : Name → Option TileSignature
  -- tilelang/cuda/language/copy_op.py L19; the keywords after `dst` are keyword-only.
  | `T.copy => some ⟨[`src, `dst, `coalesced_width, `disable_tma, `eviction_policy,
      `prefer_instruction, `annotations, `loop_layout], 2, 2⟩
  -- tilelang/cuda/language/gemm_op.py L32
  | `T.gemm => some ⟨[`A, `B, `C, `transpose_A, `transpose_B, `policy, `clear_accum, `mbar,
      `annotations], 3, 7⟩
  -- tilelang/cuda/language/reduce_op.py L24, L45, L61
  | `T.reduce_max | `T.reduce_min | `T.reduce_absmax =>
    some ⟨[`buffer, `out, `dim, `clear, `batch, `nan_propagate, `annotations], 2, 4⟩
  -- tilelang/language/reduce_op.py L239, L271, L443
  | `T.reduce_sum => some ⟨[`buffer, `out, `dim, `clear, `batch, `annotations], 2, 4⟩
  | `T.reduce_abssum => some ⟨[`buffer, `out, `dim, `batch, `annotations], 2, 3⟩
  | `T.finalize_reducer => some ⟨[`reducer, `dst, `batch, `annotations], 1, 2⟩
  -- tilelang/language/scan_op.py L88
  | `T.cumsum => some ⟨[`src, `dst, `dim, `reverse, `annotations], 1, 4⟩
  -- tilelang/language/fill_op.py L11, L48
  | `T.fill => some ⟨[`buffer, `value, `annotations], 2, 2⟩
  | `T.clear => some ⟨[`buffer, `annotations], 1, 1⟩
  -- tilelang/cuda/language/atomic.py L12; tilelang/language/atomic.py L39, L128
  | `T.atomic_add => some ⟨[`dst, `value, `memory_order, `return_prev, `use_tma, `annotations], 2, 2⟩
  | `T.atomic_max | `T.atomic_min => some ⟨[`dst, `value, `memory_order, `return_prev, `annotations], 2, 2⟩
  -- tilelang/language/annotations.py L31, L69
  | `T.use_swizzle => some ⟨[`panel_size, `order, `enable], 1, 3⟩
  | `T.annotate_layout => some ⟨[`layout_map], 1, 1⟩
  | _ => none

/-- Pinned signatures of the synchronization calls (A3.7, #89, syntax only), at
tile-ai/tilelang@35850c06: `tilelang/language/builtin.py` L457 `mbarrier_wait_parity`,
L498 `mbarrier_arrive`, L516 `mbarrier_expect_tx`, L963 `sync_threads`, L973
`named_barrier_arrive`; `tilelang/language/copy_op.py` L232 `tma_copy` (keywords after
`dst` are keyword-only). Admission of `mbarrier_arrive`, `mbarrier_wait_parity` and
`tma_copy` keeps its A3.1 forms; the table adds the parse check and elaboration. -/
def syncSignature? : Name → Option TileSignature
  | `T.mbarrier_wait_parity => some ⟨[`mbarrier, `parity], 2, 2⟩
  | `T.mbarrier_arrive => some ⟨[`mbarrier, `cta_id], 1, 1⟩
  | `T.mbarrier_expect_tx => some ⟨[`mbarrier, `tx], 2, 2⟩
  | `T.sync_threads => some ⟨[`barrier_id, `arrive_count], 0, 2⟩
  | `T.named_barrier_arrive => some ⟨[`barrier_id, `thread_count], 2, 2⟩
  | `T.tma_copy => some ⟨[`src, `dst, `barrier, `cluster_mask, `leader_scope_threads,
      `eviction_policy, `annotations], 2, 3⟩
  | _ => none

/-- Python binding restricted to the admitted parameters: positional operands first,
then distinct keywords for later admitted parameters, with every required one bound. -/
def TileSignature.binds (sig : TileSignature) (args : List Argument) : Bool :=
  let pos := (args.takeWhile fun | .pos _ => true | _ => false).length
  let rest := args.drop pos
  let keys := rest.filterMap fun | .keyword k _ => some k | _ => none
  let allowed := sig.params.take sig.admitted
  keys.length == rest.length && keys.Nodup && pos ≤ allowed.length &&
    keys.all (allowed.drop pos).contains && ((sig.params.take sig.required).drop pos).all keys.contains

-- Use only after binding succeeds, so a parameter has at most one source.
private def scaleArg? (args : List Argument) (key : Name) (index : Nat) : Option Value :=
  match args[index]? with
  | some (.pos v) => some v
  | _ => args.findSome? fun
    | .keyword k v => if k == key then some v else none
    | _ => none

-- comm.py:88–98. A literal nc=True has no slot for an order or scope.
-- Pattern-match directly (rather than `BEq Value`) so `decide +kernel` reduces on `nc=True`.
private def ncDefaultsOK (args : List Argument) : Bool :=
  match scaleArg? args `nc 5 with
  | some (.boolean true) =>
    (match scaleArg? args `scope 2 with | none | some (.string "gpu") => true | _ => false) &&
    (match scaleArg? args `sem 3 with | none | some (.string "weak") => true | _ => false)
  | _ => true

-- comm.py:122 at 71e71457. Returns the previous uint32 value; admitted in both
-- statement and expression contexts in TileScale mode (#2595 sub-step 2.1).
private def atomAddSig : TileSignature := ⟨[`target, `value, `scope, `sem], 2, 4⟩

/-- TileScale statement admission at 71e71457 (#1606, #2595 sub-step 2.1). In addition
to the fixed tile forms, admit ld/st, atom_add, the six comparison waits, block/warp
puts and gets, block barriers, sync_warp, multimem_st and peer copy. Wait scope and
semantics and copy peers are keyword-only. Rank, thread, address, warp-value and
atom_add forms are admitted in expression context. E-TS5 still checks the whole
program. This is source admission only, independent of TileLang's signatures. -/
private def tileScaleOp (n : Name) (args : List Argument) : Bool :=
  match n with
  | `T.ld => TileSignature.binds ⟨[`src, `value, `scope, `sem, `na, `nc, `src_pe], 2, 7⟩ args &&
      ncDefaultsOK args
  | `T.st => TileSignature.binds ⟨[`dst, `value, `scope, `sem, `na, `dst_pe], 2, 6⟩ args
  | `T.atom_add => atomAddSig.binds args
  | `T.wait_eq | `T.wait_ne | `T.wait_ge | `T.wait_le | `T.wait_gt | `T.wait_lt =>
      TileSignature.binds ⟨[`value, `expected, `peer, `scope, `semantics], 2, 5⟩ args &&
      (args.drop 3).all fun | .keyword .. => true | _ => false
  -- sync.py:154-174 at 71e71457; builtin.py:981-997 at 9ba8a605.
  | `T.barrier_blocks | `T.sync_blocks => TileSignature.binds ⟨[`barrier], 1, 1⟩ args
  -- builtin.py:1015-1019 at 71e71457; builtin.py:1082-1084 at 9ba8a605.
  | `T.sync_warp => TileSignature.binds ⟨[`mask], 0, 1⟩ args
  | `T.put_block => TileSignature.binds ⟨[`src, `dst, `size, `dst_pe], 3, 4⟩ args
  | `T.put_warp => TileSignature.binds
      ⟨[`src, `dst, `size, `dst_pe, `unroll_factor, `enable_aggressive_vectorize], 3, 6⟩ args
  -- comm.py:31-66 at 71e71457.
  | `T.get_block => TileSignature.binds ⟨[`src, `dst, `size, `src_pe], 3, 4⟩ args
  | `T.get_warp => TileSignature.binds
      ⟨[`src, `dst, `size, `src_pe, `unroll_factor, `enable_aggressive_vectorize], 3, 6⟩ args
  | `T.multimem_st => TileSignature.binds ⟨[`src, `dst], 2, 2⟩ args
  | `T.copy => [[], [`src_pe], [`dst_pe], [`src_pe, `dst_pe]].any (fun keys => fits args 2 keys)
  | `T.clear | `T.use_swizzle | `T.annotate_layout => fits args 1
  | `T.fill => fits args 2
  | `T.atomic_add => fits args 2 || fits args 2 [`dst_pe]
  | `T.reduce_sum => fits args 3 || fits args 2 [`dim]
  | `T.reduce_max => fits args 2 [`dim, `clear]
  | `T.gemm => [[], [`policy], [`transpose_A], [`transpose_B], [`transpose_B, `policy]].any (fun keys => fits args 3 keys)
  | _ => false

private inductive Context where | expression | statement | iterator | prelude
  deriving BEq, Inhabited

private structure LocalCall where
  name : Name
  arity : Nat
  asValue : Bool
  asStatement : Bool

private abbrev Helpers := List LocalCall

private def callAllowed (mode : Mode) (ctx : Context) (helpers : Helpers) (n : Name) (args : List Argument) : Bool :=
  if ctx == .iterator then match n with
    | `T.Parallel => fits args 1 || fits args 2
    | `T.Pipelined => fits args 1 || fits args 2 || fits args 1 [`num_stages] || fits args 2 [`num_stages]
    -- A3.5 (#87): the remaining loop forms of `tilelang/language/loop.py` at the pin.
    | `T.Serial | `T.serial | `range => fits args 1 || fits args 2 || fits args 3
    | `T.Vectorized | `T.vectorized => fits args 1 || fits args 2
    | `T.Persistent => (fits args 3 || fits args 4 || fits args 3 [`group_size]) &&
        args.head?.any fun | .pos (.list d) => !d.isEmpty | _ => false
    | _ => false
  else if ctx == .statement then match n with
    | `T.tma_copy => fits args 2 [`barrier] ||
        (mode == .tileScale && fits args 2 [`barrier, `leader_thread_extent])
    | `T.mbarrier_arrive => fits args 0 [`mbarrier]
    | `T.mbarrier_wait_parity => fits args 0 [`mbarrier, `parity]
    -- A3.7 (#89), syntax only: the whole-block barrier, or both `barrier_id` and
    -- `arrive_count`; one operand alone has no documented reading.
    | `T.sync_threads => (syncSignature? n).any (·.binds args) && (args.length == 0 || args.length == 2)
    | `T.named_barrier_arrive | `T.mbarrier_expect_tx => (syncSignature? n).any (·.binds args)
    | _ => (if mode == .tileLang then (tileSignature? n).any (·.binds args) else tileScaleOp n args) ||
        helpers.any fun h => h.asStatement && h.name == n && fits args h.arity
  else if ctx == .prelude then match n with
    | `T.ceildiv | `T.min | `T.max | `T.empty => fits args 2
    | `math.ceil | `T.const => fits args 1
    -- Coordinator decision Q1 (a) on #84 (tier A): symbolic dimensions, prelude only.
    | `T.dynamic => fits args 1 || fits args 1 [`dtype]
    | _ => false
  else match n with
    | `T.get_rank | `T.get_num_ranks | `T.get_thread_bindings | `T.get_thread_extents =>
        mode == .tileScale && fits args 0
    | `T.get_thread_binding | `T.get_thread_extent =>
        mode == .tileScale && TileSignature.binds ⟨[`dim], 0, 1⟩ args
    | `T.address_of => mode == .tileScale && match args with
      | [.pos (.index _ coords)] => coords.all fun | .atIndex _ => true | _ => false
      | _ => false
    -- #2595 (sub-step 2.1): TileScale expression-context admissions (TileLang unchanged).
    -- comm.py:122 at 71e71457.
    | `T.atom_add => mode == .tileScale && atomAddSig.binds args
    -- builtin.py:1087-1097 at 9ba8a605.
    | `T.warp_any => mode == .tileScale && TileSignature.binds ⟨[`value, `mask], 1, 2⟩ args
    -- reduce_op.py:331-408 at 71e71457.
    | `T.warp_reduce_sum | `T.warp_reduce_max | `T.warp_reduce_min
    | `T.warp_reduce_bitand | `T.warp_reduce_bitor =>
        mode == .tileScale && TileSignature.binds ⟨[`value], 1, 1⟩ args
    -- builtin.py:699-720 at 71e71457; builtin.py:438-459 at 9ba8a605.
    | `T.shuffle_elect => mode == .tileScale && TileSignature.binds ⟨[`thread_extent], 1, 1⟩ args
    -- TVM ec7f7bd9 / 0215a96c python/tvm/tirx/op.py:668-743.
    | `T.tvm_warp_shuffle =>
        mode == .tileScale && TileSignature.binds ⟨[`mask, `value, `warp_id, `width, `warp_size], 5, 5⟩ args
    | `T.tvm_warp_shuffle_up | `T.tvm_warp_shuffle_down =>
        mode == .tileScale && TileSignature.binds ⟨[`mask, `value, `offset, `width, `warp_size], 5, 5⟩ args
    -- builtin.py:940-974, 1022-1033 at 71e71457.
    | `T.shfl_sync =>
        mode == .tileScale && TileSignature.binds ⟨[`value, `srcLane, `width, `mask], 2, 4⟩ args
    | `T.shfl_down | `T.shfl_up | `T.shfl_xor =>
        mode == .tileScale && TileSignature.binds ⟨[`value, `delta, `width, `mask], 2, 4⟩ args
    | `T.alloc_fragment | `T.alloc_shared => fits args 2 || fits args 1 [`dtype] ||
        (n == `T.alloc_shared && mode == .tileScale && fits args 2 [`scope])
    | `T.ceildiv | `T.max | `T.min | `T.empty | `T.floordiv => fits args 2
    -- #2782: `T.rsqrt` and `T.sqrt` with one operand (pinned `tilelang/language/tir/ir.py:251, 257`).
    | `T.exp2 | `T.const | `T.infinity | `T.alloc_barrier | `T.log2 | `T.erf | `T.rsqrt | `T.sqrt
    | `math.ceil => fits args 1
    | `T.if_then_else => fits args 3
    | _ => helpers.any fun h => h.asValue && n == h.name && fits args h.arity

/-- Unsigned decimal literal: an integer part followed by a fraction, an exponent,
or both. Signs on the entire expression are represented by a separate AST node. -/
private def decimalSpelling (s : String) : Bool := Id.run do
  let chars := s.toList
  let rest ← match chars with
    | '0' :: rest => pure rest
    | c :: rest => if c.isDigit then pure (rest.dropWhile Char.isDigit) else return false
    | [] => return false
  let (fraction, rest) ← match rest with
    | '.' :: c :: rest => if c.isDigit then pure (true, rest.dropWhile Char.isDigit) else return false
    | rest => pure (false, rest)
  match rest with
  | [] => return fraction
  | 'e' :: digits | 'E' :: digits =>
    let digits := match digits with | '+' :: ns | '-' :: ns => ns | ns => ns
    return !digits.isEmpty && digits.all Char.isDigit
  | _ => return false

mutual
private def valueOK (m : Mode) (ctx : Context) (hs : Helpers) : Value → Bool
  | .ident n => sourceValueName n
  | .integer _ | .boolean _ | .string _ => true
  | .decimal s => decimalSpelling s
  | .list xs | .tuple xs => xs.attach.all fun ⟨x, _⟩ => valueOK m ctx hs x
  | .neg x => valueOK m ctx hs x
  | .not x => m == .tileScale && valueOK m ctx hs x
  | .binary op x y => (m == .tileScale || ![Binary.and, .or].contains op) &&
      valueOK m ctx hs x && valueOK m ctx hs y
  | .index n xs => sourceIdentifier n && !xs.isEmpty && xs.attach.all fun ⟨x, _⟩ => indexOK m ctx hs x
  | .conditional a b c => valueOK m ctx hs a && valueOK m ctx hs b && valueOK m ctx hs c
  | .call n xs => callAllowed m ctx hs n xs && xs.attach.all fun ⟨x, _⟩ => argOK m ctx hs x
  | .layout s coords e => ctx != .prelude && !coords.isEmpty && coords.Nodup &&
      coords.all sourceIdentifier && valueOK m ctx hs s && valueOK m ctx hs e
  | .layoutMap n v => ctx != .prelude && sourceIdentifier n && valueOK m ctx hs v
termination_by v => sizeOf v
decreasing_by all_goals decreasing_tactic
private def argOK (m : Mode) (ctx : Context) (hs : Helpers) : Argument → Bool
  | .pos x | .keyword _ x => valueOK m ctx hs x
termination_by a => sizeOf a
decreasing_by all_goals decreasing_tactic
private def indexOK (m : Mode) (ctx : Context) (hs : Helpers) : Index → Bool
  | .atIndex x => valueOK m ctx hs x
  | .slice (some a) (some b) => valueOK m ctx hs a && valueOK m ctx hs b
  | .slice (some x) none | .slice none (some x) => valueOK m ctx hs x
  | .slice none none => true
termination_by i => sizeOf i
decreasing_by all_goals decreasing_tactic
end

private def placeOK (m : Mode) (hs : Helpers) : Place → Bool
  | .variable n => sourceIdentifier n
  | .index n xs => sourceIdentifier n && !xs.isEmpty && xs.all (indexOK m .expression hs)
  | .unpack ns => ns.length ≥ 2 && ns.all sourceIdentifier

private def staticOK (m : Mode) : Statement → Bool
  | .assign (.variable n) x => sourceIdentifier n && valueOK m .prelude [] x
  | .assign (.unpack ns) x => ns.length ≥ 2 && ns.all sourceIdentifier && valueOK m .prelude [] x
  | .annotate n s d => sourceIdentifier n && valueOK m .prelude [] s && valueOK m .prelude [] d
  | .branch cond a b => valueOK m .prelude [] cond &&
      a.attach.all (fun ⟨x, _⟩ => staticOK m x) && b.attach.all (fun ⟨x, _⟩ => staticOK m x)
  | .assertStatic cond _ => valueOK m .prelude [] cond
  | _ => false
termination_by s => sizeOf s
decreasing_by all_goals decreasing_tactic

private def statementOK (m : Mode) (hs : Helpers) (insideKernel : Bool) : Statement → Bool
  | .assign p x => placeOK m hs p && valueOK m .expression hs x
  | .update p op x => [.add, .sub, .div, .mul].contains op && placeOK m hs p &&
      (match p with | .unpack _ => false | _ => true) && valueOK m .expression hs x
  | .invoke n args => callAllowed m .statement hs n args && args.all (argOK m .expression hs)
  | .ret x => !insideKernel && valueOK m .expression hs x
  | .annotate n s d => sourceIdentifier n && valueOK m .expression hs s && valueOK m .expression hs d
  | .branch c a b => valueOK m .expression hs c &&
      a.attach.all (fun ⟨x, _⟩ => statementOK m hs insideKernel x) &&
      b.attach.all (fun ⟨x, _⟩ => statementOK m hs insideKernel x)
  | .loop bs iter args body => !body.isEmpty && bs.all sourceIdentifier && bs.Nodup &&
      callAllowed m .iterator [] iter args && bs.length == loopBinders iter args &&
      args.all (argOK m .expression hs) && body.attach.all fun ⟨x, _⟩ => statementOK m hs insideKernel x
  | .kernel .. => false
  | .role n body => !body.isEmpty && valueOK m .expression hs n &&
      body.attach.all fun ⟨x, _⟩ => statementOK m hs insideKernel x
  | .whileLoop c body => m == .tileScale && valueOK m .expression hs c &&
      !body.isEmpty && body.attach.all fun ⟨x, _⟩ => statementOK m hs insideKernel x
  | .breakLoop | .continueLoop => m == .tileScale
  | .assertStatic .. => false
termination_by s => sizeOf s
decreasing_by all_goals decreasing_tactic

private def ParamName : Parameter → Name
  | .required n | .optional n _ | .tensor n .. | .scalar n _ => n

/-- Admitted scalar `prim_func` parameters (`#2880` Option (a)): `rank: T.int32` or
`rank: "int32"` in TileScale mode only. Any other name, dtype, or mode fails closed. -/
private def scalarParamOK (m : Mode) : Parameter → Bool
  | .scalar `rank (.ident `T.int32) | .scalar `rank (.string "int32") => m == .tileScale
  | _ => false

private def parametersOK (m : Mode) (ps : List Parameter) : Bool :=
  (ps.map ParamName).Nodup && ps.all (fun p => sourceIdentifier (ParamName p)) &&
  (ps.dropWhile (fun | .optional .. => false | _ => true)).all (fun | .optional .. => true | _ => false) &&
  ps.all fun
    | .required _ => true
    | .optional _ x => valueOK m .prelude [] x
    | .tensor _ s d => valueOK m .prelude [] s && valueOK m .prelude [] d
    | p@(.scalar ..) => scalarParamOK m p

private def optionsOK (opts : List JitOption) : Bool :=
  (opts.map fun | .outputs _ => true | .flag .. => false).Nodup &&
  opts.all fun
    | .outputs xs => !xs.isEmpty
    | .flag (.literal key) _ => key == "tl.disable_warp_specialized"
    | .flag (.symbol key) _ => [`tilelang.PassConfigKey.TL_ENABLE_FAST_MATH,
        `tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED].contains key

mutual
/-- A literal string anywhere in an operand. Upstream `alloc_var` reads a string
operand after the dtype as a memory scope, not as an initializer. -/
def Value.mentionsString : Value → Bool
  | .string _ => true
  | .list xs | .tuple xs => Value.anyMentionsString xs
  | .neg x | .not x => x.mentionsString
  | .binary _ x y => x.mentionsString || y.mentionsString
  | .conditional a b c => a.mentionsString || b.mentionsString || c.mentionsString
  | _ => false
def Value.anyMentionsString : List Value → Bool
  | [] => false
  | x :: xs => x.mentionsString || Value.anyMentionsString xs
end

/-- #1323: the `op` and optional `replication` of `T.alloc_reducer(shape, dtype, op=…,
replication=…)` at tile-ai/tilelang@35850c06 (`tilelang/language/allocate.py` L291–352).
Both are keyword-only string literals here: `op` one of the pinned `ReducerOp` values,
default `"sum"`; `replication` the legacy v1 knob `"all"` or `"none"`, which the pin
allows only with `sum`, `max` and `min`. -/
def reducerKeywords? : List Argument → Option (String × Option String)
  | .pos _ :: .pos _ :: keys => do
    let literal (k : Name) : Option (Option String) :=
      match keys.filter (fun | .keyword k' _ => k' == k | _ => false) with
      | [] => some none
      | [.keyword _ (.string s)] => some (some s)
      | _ => none
    let op := (← literal `op).getD "sum"
    let rep ← literal `replication
    guard <| keys.all fun | .keyword k _ => k == `op || k == `replication | _ => false
    guard <| ["sum", "max", "min", "bitand", "bitor", "bitxor"].contains op
    guard <| rep.all fun r => (r == "all" || r == "none") && ["sum", "max", "min"].contains op
    return (op, rep)
  | _ => none

/-- Coordinator decision Q2 (a′) on #85 (tier A): `T.alloc_local` and `T.alloc_var`
only as a top-level statement `name = T.alloc_…(…)` of the launch body; #1323 adds
`T.alloc_reducer` in TileLang mode, whose pin is the one `reducerKeywords?` cites. -/
private def topAllocationOK (m : Mode) (hs : Helpers) : Statement → Bool
  | .assign (.variable n) (.call c args) => sourceIdentifier n && args.all (argOK m .expression hs) &&
    match c with
    | `T.alloc_local => fits args 2 || fits args 1 [`dtype]
    | `T.alloc_var => (fits args 1 || fits args 2 || fits args 1 [`init]) &&
        (args.drop 1).all fun | .pos v | .keyword _ v => !v.mentionsString
    | `T.alloc_reducer => m == .tileLang && (reducerKeywords? args).isSome
    | _ => false
  | _ => false

private def launchOK (m : Mode) (hs : Helpers) : Statement → Bool
  | .kernel args bs body => !body.isEmpty && bs.length ≥ 1 && bs.length ≤ 3 &&
      bs.Nodup && bs.all sourceIdentifier && (fits args bs.length || fits args bs.length [`threads]) &&
      args.all (argOK m .expression hs) &&
      body.all (fun s => topAllocationOK m hs s || statementOK m hs true s)
  | _ => false

mutual
private def callsEmpty : Value → Bool
  | .call n xs => n == `T.empty || xs.attach.any fun ⟨x, _⟩ => argCallsEmpty x
  | .list xs | .tuple xs => xs.attach.any fun ⟨x, _⟩ => callsEmpty x
  | .index _ xs => xs.attach.any fun ⟨x, _⟩ => indexCallsEmpty x
  | .neg x | .not x | .layoutMap _ x => callsEmpty x
  | .binary _ x y | .layout x _ y => callsEmpty x || callsEmpty y
  | .conditional a b c => callsEmpty a || callsEmpty b || callsEmpty c
  | .ident _ | .integer _ | .decimal _ | .string _ | .boolean _ => false
termination_by v => sizeOf v
decreasing_by all_goals decreasing_tactic
private def argCallsEmpty : Argument → Bool
  | .pos x | .keyword _ x => callsEmpty x
termination_by a => sizeOf a
decreasing_by all_goals decreasing_tactic
private def indexCallsEmpty : Index → Bool
  | .atIndex x | .slice (some x) none | .slice none (some x) => callsEmpty x
  | .slice (some a) (some b) => callsEmpty a || callsEmpty b
  | .slice none none => false
termination_by i => sizeOf i
decreasing_by all_goals decreasing_tactic
end

/-- A call of `T.empty` anywhere in a statement, its operands or its nested statements. -/
private def stmtCallsEmpty : Statement → Bool
  | .assign p x | .update p _ x => callsEmpty x || match p with
    | .index _ xs => xs.any indexCallsEmpty
    | _ => false
  | .annotate _ s d => callsEmpty s || callsEmpty d
  | .invoke _ xs => xs.any argCallsEmpty
  | .ret x | .assertStatic x _ => callsEmpty x
  | .branch c a b => callsEmpty c || a.attach.any (fun ⟨x, _⟩ => stmtCallsEmpty x) ||
      b.attach.any (fun ⟨x, _⟩ => stmtCallsEmpty x)
  | .loop _ _ xs body | .kernel xs _ body => xs.any argCallsEmpty ||
      body.attach.any fun ⟨x, _⟩ => stmtCallsEmpty x
  | .role x body | .whileLoop x body => callsEmpty x || body.attach.any fun ⟨x, _⟩ => stmtCallsEmpty x
  | .breakLoop | .continueLoop => false
termination_by s => sizeOf s
decreasing_by all_goals decreasing_tactic

private def directOK (m : Mode) (hs : Helpers) (p : Procedure) : Bool := Id.run do
  let prelude := p.body.takeWhile (staticOK m)
  let [.kernel args bs body, .ret out] := p.body.drop prelude.length | return false
  -- #959: at tile-ai/tilelang@35850c06, `tilelang/language/eager/builder.py` L882–889 returns
  -- only `T.empty` tensors, as a name or a tuple, as many as were created. A duplicate passes
  -- there and fails in `tilelang/jit/abi.py` L28–29 on the TVM-FFI path; the C backend would
  -- compile it. Rejecting duplicates here is a deliberate narrowing.
  let created := prelude.filterMap fun | .assign (.variable n) (.call `T.empty _) => some n | _ => none
  -- #1022: `builder.py` L745–756 makes a bound `T.empty` value an output; `T.Arg` then fails
  -- inside a kernel, loop or `if` frame, and an unbound one is discarded. Admission accepts
  -- `T.empty` only as the whole value of a top-level prelude statement and binds an output name
  -- nowhere else; this also rejects a branch the frontend skips and an unbound tensor.
  let topEmpty : Statement → Bool
    | .assign (.variable _) (.call `T.empty xs) => !xs.any argCallsEmpty
    | s => !stmtCallsEmpty s
  let paramOK : Parameter → Bool
    | .optional _ x => !callsEmpty x
    | .tensor _ sh d => !callsEmpty sh && !callsEmpty d
    | .required _ => true
    | p@(.scalar ..) => scalarParamOK m p
  let some returned := (match out with | .tuple xs => xs | x => [x]).mapM
      (fun (v : Value) => match v with | .ident n => some n | _ => none) | return false
  return launchOK m hs (.kernel args bs body) && valueOK m .expression hs out &&
    returned.Nodup && returned.length == created.length && returned.all created.contains &&
    p.body.all topEmpty && p.params.all paramOK &&
    created.all fun n => (p.body.flatMap assignedNames).count n == 1

/-- Admission checks a complete typed source object, including hand-built ones, for the
selected mode, option, outer shape, helper scope/arity, call signatures and all nested
operands. It does not assert that every admitted construct has executable semantics. -/
def Program.accepted (p : Program) : Bool := Id.run do
  unless p.tmaSourcesAccepted && p.noncoherentLoadsAccepted &&
      (p.layouts.map (·.name)).Nodup && p.layouts.all LayoutHelper.valid &&
      optionsOK (p.jit.getD []) do return false
  let mut hs : Helpers := p.layouts.map fun h => ⟨h.name, 1, true, false⟩
  match p.definition with
  | .direct f =>
    -- #1022: `tilelang/jit/__init__.py` L418 rejects `out_idx` in eager (direct) mode.
    return p.jit.isSome && (p.jit.getD []).all (fun | .outputs _ => false | .flag .. => true) &&
      sourceIdentifier f.name && !(hs.any (·.name == f.name)) &&
      parametersOK p.mode f.params && directOK p.mode hs f
  | .factory f macros primFunc ret =>
    unless f.name != primFunc.name && sourceIdentifier f.name && sourceIdentifier primFunc.name &&
        ret == primFunc.name && parametersOK p.mode f.params &&
        f.params.all (fun | .scalar .. => false | _ => true) &&
        f.body.all (staticOK p.mode) &&
        parametersOK p.mode primFunc.params &&
        primFunc.params.all (fun | .tensor .. => true | q@(.scalar ..) => scalarParamOK p.mode q | _ => false) &&
        !hs.any (fun h => h.name == f.name || h.name == primFunc.name) do return false
    for mac in macros do
      unless sourceIdentifier mac.name && mac.name != `range && mac.name != f.name && mac.name != primFunc.name && !hs.any (·.name == mac.name) &&
          parametersOK p.mode mac.params && mac.params.all (fun | .required _ => true | _ => false) &&
          !mac.body.isEmpty && mac.body.all (statementOK p.mode hs false) do return false
      let returns := mac.body.getLast?.any fun | .ret _ => true | _ => false
      hs := ⟨mac.name, mac.params.length, returns, true⟩ :: hs
    let [launch] := primFunc.body.dropWhile (staticOK p.mode) | return false
    return launchOK p.mode hs launch

/-- Unsigned (#1593). Every admitted `Program` satisfies the E-TS5 noncoherent-load check,
including TileScale programs with admitted `T.ld` calls (#1606). -/
theorem accepted_implies_noncoherentLoadsAccepted (p : Program)
    (h : p.accepted = true) : p.noncoherentLoadsAccepted = true := by
  cases hnc : p.noncoherentLoadsAccepted
  · unfold Program.accepted at h
    simp [hnc] at h
  · rfl

end VeriTile.TileLang
