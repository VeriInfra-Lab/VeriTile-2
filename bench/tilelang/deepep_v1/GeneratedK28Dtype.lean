import bench.tilelang.deepep_v1.GeneratedK28Transfer

/-! UNSIGNED (#2804). The K28 host frame and DC:305 on the P1/P1' generated receiver.

| Premise or limit | Scope |
| --- | --- |
| Frame route | dtype strings specialised by `Params.statements`; the frame route is not proved equal to `p.bind args`. |
| Host bindings | DC:386–394 supplies `dtype="bfloat16"` explicitly. P9/P16 supplies integers and dynamic dimensions. `declareRank` supplies the dropped P1 rank. |
| Storage | Dense, distinct global regions in DC:397–412 order. `x` and DC:383 `recv_x` are BF16. The last five buffers are symmetric. |
| Scope | Allocation dispatch and the generated start only. No Python allocator, memory contents, schedule, wait firing, or completed token is certified. |

The receiver has separate labels for the compacted `topk_ranks` and `slot_indices` prefix,
the per-rank BF16 `recv_value` tile, and the FP32 `values` vector. The local write-before-read
projection remains conditional on its control flow. The later DC:312/333 payload-load cuts
in `K28Transfer.generated_run_excludes_payload` remain in force.
-/
namespace VeriTile.Bench.K28Dtype

open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Scale VeriTile.TileLang.Exec
open UnifiedLaunch K28Transfer

/-- Substitute only the validated factory strings into the unbound P1' kernel body.
In particular `warps` stays a frame reference in allocation shapes. -/
def specialize (p : Program) (args : Bindings) : Except String Alloc.Parts := do
  let ds ← Exec.dtypeCaptures p args
  let pts ← Alloc.parts p
  return { pts with body := Params.statements (ds.map fun (n, s) => (n, Value.string s)) pts.body }

/-- A refusal by the factory validator cannot turn into an admitted body. -/
theorem specialize_refused {p : Program} {args : Bindings} {e : String}
    (h : Exec.dtypeCaptures p args = .error e) : specialize p args = .error e := by
  unfold specialize
  rw [h]
  rfl

/-- Result of specialising the DC:305 record, preserving the symbolic extent. -/
def recv : Allocation :=
  ⟨`recv_value, .local (.list [.ident `num_ranks, .integer 8]) (.string "bfloat16")⟩

/-- At every rank count the specialised record allocates a thread-local BF16 tile.
The memory change is exactly the local allocation oracle, with no initial zero guarantee. -/
theorem allocate_recv (cta : Cta) (tid n : Nat) (f : Expr.Frame)
    (cs : List (Name × Expr.Scalar)) (oracle : Addr → VeriTile.Triton.MemCell)
    (h : cs.lookup `num_ranks = some (.integer (.ofNat n))) :
    let r : Expr.Region :=
      ⟨⟨.local cta tid, ⟨"recv_value"⟩, 0⟩, Expr.denseAxes [n, 8], .bf16, Bool.false⟩
    Exec.allocate (fun k => k.toString (escape := Bool.false)) cta f recv (some tid) cs oracle =
      .ok { f with
        memory := Exec.havocLocalRegion r oracle f.memory,
        names := (`recv_value, .region r) :: f.names, fixed := `recv_value :: f.fixed } := by
  simp only [recv, Exec.allocate, Exec.region, List.mapM, List.mapM.loop, pure, Except.pure,
    bind, Except.bind, h]
  rfl

/-- On an admitted participant, P9/P16 binds integers then dimensions to the unified start. -/
theorem launch_start {ℓ fuel : Nat} {plan : Ops.FillPlan} {env : VeriTile.Dist.Launch Unit}
    {σ : DistState} {threads : Agent → Option ScaleArgs} {outer : List Name}
    {body : List Statement} {signals : List Name} {floats : Option Expr.Floats} {slot : CutSlot}
    {allocs : Option (List Allocation)} {code code1 : List Statement} {a : ScaleArgs}
    (hb : launchBody outer body = .ok (allocs, code))
    (hc : elimContinueL code = .ok code1)
    (hu : ThreadReturn.uniformCheck code1 = .ok ())
    (h : threads a.threadAgent = some a)
    (dims : List (Name × Expr.Scalar)) :
    (bindLaunchDims threads dims
      (rewrittenLaunchAt ℓ fuel plan env σ threads outer body signals floats slot)).start
        a.threadAgent =
      some ((generatedStartAt ℓ (Nested.entry allocs a) σ code signals floats).map fun q =>
        (q.bindConsts a.boundConsts).bindConsts dims) := by
  simp only [bindLaunchDims, rewrittenLaunchAt_start hb hc hu h, h, Option.map_some]

private def raw := dropRankTensor References.CombinePatched.programP1

private def host : Bindings :=
  [(`num_ranks, .integer 2), (`num_max_send_tokens, .integer 4), (`num_recv_buffer_tokens, .integer 8),
   (`hidden, .integer 16), (`num_topk, .integer 2), (`num_sms, .integer 6), (`dtype, .string "bfloat16")]

private def dims := raw.launchDims [(`num_tokens, 6), (`num_recv_tokens, 4)]

private def memory : DistState :=
  ⟨2, fun _ => VeriTile.Triton.MemCell.of .int (0 : Int), (DistState.single default).context⟩

-- DC:397–412 pass recv_src_idx as src_idx and recv_channel_prefix_matrix
-- as channel_prefix_matrix. Keep the two dynamic dimensions distinct.
private def expected : List (Name × List Nat × VeriTile.Triton.TileDType) :=
  [(`x, [6, 16], .bf16), (`topk_weights, [6, 2], .fp32), (`src_idx, [6], .int),
   (`recv_x, [4, 16], .bf16), (`recv_topk_weights, [4, 2], .fp32),
   (`rank_prefix_matrix, [2, 2], .int), (`channel_prefix_matrix, [2, 3], .int),
   (`send_head, [4, 2], .int), (`channel_head_idx, [3, 2], .int),
   (`channel_tail_idx, [3, 2], .int), (`channel_x_buffers, [3, 2, 8, 16], .bf16),
   (`channel_src_idx_buffers, [3, 2, 8], .int), (`channel_topk_weights_buffers, [3, 2, 8, 2], .fp32)]

private def tensors (rank : Nat) (cs : List (Name × Expr.Scalar)) (ds : List (Name × String)) :
    Except String (List (Name × Expr.Scalar)) := do
  let .factory _ _ prim _ := raw.definition | throw "expected a factory"
  let ts ← prim.params.mapM fun p => do
    let .tensor n shape ty := p | throw "expected a tensor parameter after P1'"
    let r ← Exec.regionWithDtypes ⟨.global rank, ⟨n.toString⟩, 0⟩ shape ty (cs ++ dims) ds
    return (n, r)
  unless ts.length == expected.length && (ts.zip expected).all (fun ((n, r), (m, ns, ty)) =>
      n == m && r.axes == Expr.denseAxes ns && r.dtype == ty && !r.int64) do
    throw "DC:123–139 tensor signature differs from the host fixture"
  return ts.map fun (n, r) => (n, .region r)

private inductive Route | frame | all | strings

private def hasInt (q : Cursor) (n : Name) (v : Int) : Bool :=
  match q.names.lookup n with
  | some (.integer x) => x == v && q.fixed.contains n
  | _ => Bool.false

private def checkHost (rank : Nat) (route : Route) : Except String (List (Name × String)) := do
  let cs ← Exec.captures raw host
  let ds ← Exec.dtypeCaptures raw host
  unless ds == [(`dtype, "bfloat16")] do throw "unexpected dtype captures"
  let pts ← match route with
    | .frame => Alloc.parts raw
    | .all => Alloc.parts (← raw.bind host)
    | .strings => specialize raw host
  let a0 : ScaleArgs :=
    { rank, numRanks := 2, cta := ⟨rank, [1]⟩, grid := [6], binders := pts.binders,
      threads := [768, 1, 1], threadCoord := [32, 0, 0], tensors := ← tensors rank cs ds,
      symmetric := fun name => (expected.drop 8).any fun t => name == ⟨t.1.toString⟩,
      allocs := [], consts := cs, support := Ops.supportConservative }
  let (allocs, code) ← launchBody (pts.host ++ pts.binders) (declareRank a0 :: pts.body)
  let a := Nested.entry allocs a0
  unless a.valid && a.allocs.length == 24 do throw "invalid receiver or allocation list"
  let code1 ← elimContinueL code
  ThreadReturn.uniformCheck code1
  let q₀ ← generatedStart a memory code [] none
  let q := (q₀.bindConsts a.boundConsts).bindConsts dims
  unless hasInt q `num_ranks 2 && hasInt q `warps 24 && hasInt q `num_channels 3 &&
      hasInt q `num_tokens 6 && hasInt q `num_recv_tokens 4 do throw "missing P9/P16 bindings"
  unless Macro.anyNestedList (· == Payload.hidden.site) q.todo &&
      Macro.anyNestedList (· == Payload.weight.site) q.todo do throw "missing payload site"
  if let .strings := route then
    unless a.allocs.filter (·.name == `recv_value) == [recv] do throw "DC:305 changed"
  let w := a.worker
  return w.allocs.filterMap fun al =>
    match Exec.allocate w.storage w.cta (q.frame memory) al w.tid w.consts with
    | .error e => some (al.name, e)
    | .ok _ => none

-- A genuine reduction lane (tx=32, bx=1) of each rank, with both payload sites.
-- Check individual allocation dispatch, not reachability in a schedule.
#guard (checkHost 0 .strings).toOption == some []
#guard (checkHost 1 .strings).toOption == some []
#guard (checkHost 0 .frame).toOption == some [(`recv_value, "unsupported tensor dtype")]
#guard (checkHost 0 .all).toOption == some [(`warp_channel_head_idx, "shape needs specialization"),
  (`warp_retired, "shape needs specialization")]
#guard (specialize raw ((`unbound, .string "bfloat16") :: host)).toOption.isNone

#axiomsClean specialize_refused
#axiomsClean allocate_recv
#axiomsClean launch_start

end VeriTile.Bench.K28Dtype
