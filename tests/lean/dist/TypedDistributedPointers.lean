import VeriTile.Dist.Frontend.TritonDist.TypedPointers
import VeriTile.Meta.StatementAudit

namespace VeriTile.Tests.TypedDistributedPointers
open VeriTile VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.TritonDist
open scoped VeriTile.Dist.Frontend.TritonDist

private def abi : CallSignature where
  pointers := [("src", .fp32), ("dst", .fp16), ("flag", .i64)]
  scalars := [("count", .integer)]

private def loop (src dst flag : RegionName) : Body := with_triton_signature abi in triton {
  for i in range(0, count, 1):
      tok = dl.wait(flag, 1, "gpu", "acquire")
      src = dl.consume_token(src, tok)
      peer = dl.consume_token(dl.symm_at(dst, 1), tok)
      x = tl.load(src + i)
      tl.store(peer + i, x)
}

private def inside (b : Body) : List Node := b.nodes.flatMap fun n =>
  match n with | .loop _ _ body => body | _ => []

private def sites (nodes : List Node) := nodes.filterMap fun n =>
  match n with | .site site => some site | _ => none

private def storeDTypes (nodes : List Node) := nodes.flatMap fun n =>
  match n with
  | .code stmts => stmts.filterMap fun st =>
      match st with | .store dt _ _ _ _ => some dt | _ => none
  | _ => []

/-- Both token links point to the actual wait and the peer lookup is still a distinct site. -/
theorem tokenAndPeer : (sites (inside (loop "source" "dest" "signal"))).map
    (fun s => (s.waitSource, s.dest.map (·.dtype))) =
    [(none, some .nat), (some 0, some .ptr), (none, some .ptr), (some 0, some .ptr)] := by rfl

/-- FP32 source data is stored through the FP16 destination, including the peer+token alias. -/
theorem peerStoreDType : storeDTypes (inside (loop "source" "dest" "signal")) = [.fp16] := by rfl

private def direct (dst : RegionName) : Body := with_triton_signature abi in triton {
  tl.store(dl.symm_at(dst, 1), 1.25)
}

theorem directStoreDType : storeDTypes (direct "dest").nodes = [.fp16] := by rfl

/-- error: distributed pointer alias changes its storage dtype -/
#guard_msgs in
example (src dst flag : RegionName) : Body := with_triton_signature abi in triton {
  for i in range(0, count, 1):
      t = dl.wait(flag, 1, "gpu", "acquire")
      src = dl.consume_token(dst, t)
}

/-- error: distributed pointer alias changes its storage dtype -/
#guard_msgs in
example (src dst : RegionName) : Body := with_triton_signature abi in triton {
  src = dl.symm_at(dst, 1)
  tl.store(src, 2.0)
}

/-- error: unsupported control flow rebinds a typed distributed pointer -/
#guard_msgs in
example (src dst flag : RegionName) : Body := with_triton_signature abi in triton {
  t = dl.wait(flag, 1, "gpu", "acquire")
  for i in tl.static_range(2):
      src = dl.consume_token(dst, t)
  tl.store(src, 2.0)
}

/-- error: unsupported control flow rebinds a typed distributed pointer -/
#guard_msgs in
example (src dst flag : RegionName) : Body := with_triton_signature abi in triton {
  t = dl.wait(flag, 1, "gpu", "acquire")
  src := dl.consume_token(dst, t)
  tl.store(src, 2.0)
}

-- The Annex spelling belongs only to the typed source entrypoint.
#check_failure (triton { __fence("acq_rel", "sys") } : Body)

/-- The Annex A spelling retains W2's plain fence at both program points. -/
private def fences : Body := with_triton_signature ({} : CallSignature) in triton {
  __fence("acq_rel", "sys")
  __fence("acq_rel", "sys")
}

theorem weakFence : (sites fences.nodes).map (fun s => match s.call with
    | .extra .membar => Bool.true | _ => Bool.false) = [Bool.true, Bool.true] := by rfl

theorem fenceProjectsPlain {α : Type} (ctx : LanguageExtra.Context α) :
    LanguageExtra.Call.lower ctx .membar = some (.step [.fence .plain]) := rfl

/-- error: __fence: expected the reviewed acq_rel, sys source spelling -/
#guard_msgs in
example : Body := with_triton_signature ({} : CallSignature) in triton { __fence("acquire", "sys") }

private def stepTwice (src : RegionName) : Body :=
    with_triton_signature ({pointers := [("src", .u64)]} : CallSignature) in triton {
  for i in range(2):
      src = dl.symm_at(src + 1, 1)
  result = tl.load(src)
}

private def config : LaunchArgs :=
  {agent := .cta ⟨0, [0]⟩, numRanks := 2, symmetric := fun _ => Bool.true,
   waitReading := .eq, order := fun _ _ => Equiv.refl _, wholeCta := Bool.true}

private def distinctCells : BlockState :=
  { (default : BlockState) with mem := fun region offset =>
    ⟨TileDType.nat, if (ViewName.address config.agent region offset).space == .global 1
      then 100 + offset else offset⟩ }

set_option maxRecDepth 8192 in
set_option maxHeartbeats 6000000 in
/-- A second loop iteration uses the peer pointer produced by the first. -/
theorem peerOffsetReadback :
    (((stepTwice "src").start.prepare config distinctCells).bind fun cut =>
      (cut.evaluated.state.regs .nat [] "result").map (·.data PUnit.unit)) = some 102 := by rfl'

-- D2's input/output split aliases are pointer values, not natural scalars.
private def bareAliasRead (src : RegionName) : Body :=
    with_triton_signature ({pointers := [("src", .u64)]} : CallSignature) in triton {
  in_splits = src
  in_offset = src + 2
  remote_splits = dl.symm_at(in_splits, 1)
  remote_offset = dl.symm_at(in_offset, 1)
  split = tl.load(remote_splits + 1)
  offset = tl.load(remote_offset + 1)
}

set_option maxRecDepth 8192 in
set_option maxHeartbeats 6000000 in
theorem aliasReadback :
    ((bareAliasRead "src").start.prepare config distinctCells).bind (fun cut => do
      let split ← cut.evaluated.state.regs .nat [] "split"
      let offset ← cut.evaluated.state.regs .nat [] "offset"
      return (split.data PUnit.unit, offset.data PUnit.unit)) = some (101, 103) := by rfl'

/-- error: distributed pointer alias changes its storage dtype -/
#guard_msgs in
example (src : RegionName) : Body :=
    with_triton_signature ({pointers := [("src", .u64)]} : CallSignature) in triton {
  in_splits = src
  in_splits = 3
  remote_splits = dl.symm_at(in_splits, 1)
}

/-- error: dl.symm_at: expected a pointer of known storage dtype -/
#guard_msgs in
example (src : RegionName) : Body :=
    with_triton_signature ({pointers := [("src", .u64)]} : CallSignature) in triton {
  in_splits = 3
  remote_splits = dl.symm_at(in_splits, 1)
}

/-! #1097 form 3b: validate a parsed named argument as a call binding, not
as a caller write. The actual argument and the keyword are retained exactly. -/
open Lean Elab Command VeriTile.Triton.DSL in
run_cmd do
  let body ← `(tritonStmt| single_block_prefix_sum_kernel_scan_scan(p, q, r, M, N, num_warps=num_warps))
  let (bindings, prepared) ← liftMacroM <| RawPython.prepareConstants [`num_warps] [body]
  unless bindings.isEmpty && prepared.map (·.raw) == [body.raw] do
    throwError "named helper binding changed during constexpr validation"

/-- error: runtime assignment shadows an integer constexpr -/
#guard_msgs in
open Lean Elab Command VeriTile.Triton.DSL in
run_cmd do
  let body ← `(tritonStmt| num_warps = 3)
  let _ ← liftMacroM <| RawPython.prepareConstants [`num_warps] [body]

/-- error: integer constexpr alias used before its binding -/
#guard_msgs in
open Lean Elab Command VeriTile.Triton.DSL in
run_cmd do
  let call ← `(tritonStmt| single_block_prefix_sum_kernel_scan_scan(p, q, r, M, N, num_warps=later))
  let binding ← `(tritonStmt| later : tl.constexpr = 4)
  let _ ← liftMacroM <| RawPython.prepareConstants [] [call, binding]

-- #1534 §5 item 4 (D3 L126-L135): in a body without a peer address, a plain
-- alias of a pointer parameter is that pointer, also after the parameter's
-- own name is rebound (D3 L131, L133).
private def plainAbi : CallSignature where
  pointers := [("src", .i32), ("dst", .i32), ("other", .i32)]

private def plainAlias (src dst other : RegionName) : Body := with_triton_signature plainAbi in triton {
  r = dl.rank()
  pid = tl.program_id(0)
  x = src
  y = other
  other = dst + 1
  tl.store(other + pid, tl.load(x + pid) + tl.load(y + pid))
}

/-- The alias elaborates as its zero element-offset spelling. -/
theorem plainAliasZero (src dst other : RegionName) : plainAlias src dst other =
    (with_triton_signature plainAbi in triton {
      r = dl.rank()
      pid = tl.program_id(0)
      x = src + 0
      y = other + 0
      other = dst + 1
      tl.store(other + pid, tl.load(x + pid) + tl.load(y + pid))
    } : Body) := rfl

-- An alias of a scalar stays a scalar.
/-- error: tl.load pointer: dtype mismatch -/
#guard_msgs in
example (src dst other : RegionName) : Body := with_triton_signature plainAbi in triton {
  r = dl.rank()
  pid = tl.program_id(0)
  c = pid
  tl.store(dst + pid, tl.load(c + pid))
}

-- A pointer parameter's name rebound to a value is no longer that pointer:
-- `x = g` after `g = tl.load(f + pid)` elaborates as without the alias
-- adapter, whose rewrite the parenthesized spelling never matches.
private def shadowAbi : CallSignature where
  pointers := [("f", .i32), ("g", .i32)]

theorem shadowedAlias (f g : RegionName) :
    (with_triton_signature shadowAbi in triton {
      r = dl.rank()
      pid = tl.program_id(0)
      g = tl.load(f + pid)
      x = g
      tl.store(f + pid, x)
    } : Body) =
    (with_triton_signature shadowAbi in triton {
      r = dl.rank()
      pid = tl.program_id(0)
      g = tl.load(f + pid)
      x = (g)
      tl.store(f + pid, x)
    } : Body) := rfl

#axiomsClean plainAliasZero
#axiomsClean shadowedAlias
-- #1534 refusal 3 (D3 L281-L286, non-repair N1): `alias + n - 1` over a
-- product with the rank count is refused, since a Nat lowering would stop at
-- `alias + 0` where Triton reads `alias - 1`. The int32 cast of `n` wraps only
-- the operand: the `- 1` is unbounded Int and the offset is clamped to Nat, so
-- this matches Triton only for 1 <= n < 2^31 (at `n = 0` it reads `a + 0`).
private def countAbi : CallSignature where
  pointers := [("src", .i32), ("dst", .i32)]
  constexpr := ["E"]

private def countCast (src dst : RegionName) (E : Nat) : Body := with_triton_signature countAbi in triton {
  n = dl.num_ranks() * E
  a = src + n
  tl.store(dst, tl.load(a + (tl.cast(n, tl.int32) - 1)))
}

/-- error: TritonDist: compound program-index subtraction requires an explicit signed cast -/
#guard_msgs in
example (src dst : RegionName) (E : Nat) : Body := with_triton_signature countAbi in triton {
  n = dl.num_ranks() * E
  a = src + n
  tl.store(dst, tl.load(a + n - 1))
}

/-- error: TritonDist: signed program-index type is undetermined after arithmetic or rebinding -/
#guard_msgs in
example (src dst : RegionName) (E : Nat) : Body := with_triton_signature countAbi in triton {
  n = dl.num_ranks() * E
  a = src + n
  tl.store(dst, tl.load(a + (n - 1)))
}

#axiomsClean aliasReadback
#axiomsClean peerOffsetReadback
#axiomsClean tokenAndPeer
#axiomsClean peerStoreDType
#axiomsClean directStoreDType
#axiomsClean weakFence
#axiomsClean fenceProjectsPlain
end VeriTile.Tests.TypedDistributedPointers
