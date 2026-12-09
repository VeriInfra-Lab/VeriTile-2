-- Source: tile-ai/tilelang@35850c06875bcc84751417982bf7b4d662bafdbc examples/warp_specialize/example_warp_specialize_gemm_barrierpipe_stage2.py:5-50
-- Licence: MIT
-- Changes: transcribed to Lean (census root 9, as in tests/lean/TileLangPinnedRoots.lean)
import VeriTile.TileLang

/-! A3.7 (#89), first part: synchronization syntax and typed elaboration, no S2 mapping.
The S2 mapping and the phase object of `T.sync_threads()` wait for the owner's
decision on #89. -/
namespace TileLangSyncTests
open Lean VeriTile.TileLang

/-- tile-ai/tilelang@35850c06875bcc84751417982bf7b4d662bafdbc
examples/warp_specialize/example_warp_specialize_gemm_barrierpipe_stage2.py:5-50 (MIT),
the transcription of census root 9 in `tests/lean/TileLangPinnedRoots.lean`, unchanged. -/
private def barrierpipe : Program := tilelang {
  @tilelang.jit def matmul(A, B, block_M, block_N, block_K, dtype=T.float16, accum_dtype=T.float32): {
    M, N, K = T.const("M, N, K");
    A: T.Tensor((M, K), dtype);
    B: T.Tensor((K, N), dtype);
    C = T.empty((M, N), dtype);
    num_stages = 2;
    mbarrier_list = [128, 128] * num_stages;
    with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=256) as (bx, by): {
      A_shared = T.alloc_shared((num_stages, block_M, block_K), dtype);
      B_shared = T.alloc_shared((num_stages, block_K, block_N), dtype);
      C_local = T.alloc_fragment((block_M, block_N), accum_dtype);
      mbars = T.alloc_barrier(mbarrier_list);
      with T.ws(0): {
        T.clear(C_local)
      };
      for ko in range(T.ceildiv(K, block_K)): {
        with T.ws(1): {
          T.mbarrier_wait_parity(mbarrier=mbars[ko % num_stages + num_stages], parity=ko // num_stages % num_stages ^ 1);
          T.tma_copy(A[by * block_M:(by + 1) * block_M, ko * block_K:(ko + 1) * block_K], A_shared[ko % num_stages, :, :], barrier=mbars[ko % num_stages]);
          T.tma_copy(B[ko * block_K:(ko + 1) * block_K, bx * block_N:(bx + 1) * block_N], B_shared[ko % num_stages, :, :], barrier=mbars[ko % num_stages]);
          T.mbarrier_arrive(mbarrier=mbars[ko % num_stages])
        };
        with T.ws(0): {
          T.mbarrier_wait_parity(mbarrier=mbars[ko % num_stages], parity=ko // num_stages % num_stages);
          T.gemm(A_shared[ko % num_stages, :, :], B_shared[ko % num_stages, :, :], C_local);
          T.mbarrier_arrive(mbarrier=mbars[ko % num_stages + num_stages])
        }
      };
      with T.ws(0): {
        T.copy(C_local, C[by * block_M, bx * block_N])
      }
    };
    return C
  }
}

private def steps? (p : Program) : Option (List (Option Value × SyncOp)) :=
  match p.syncSteps with | .ok s => some s | .error _ => none
private def id (n : Name) : Value := .ident n
private def int (n : Nat) : Value := .integer n
private def slot : Value := .binary .mod (id `ko) (id `num_stages)
private def mbar (v : Value) : Value := .index `mbars [.atIndex v]
private def ws (n : Nat) : Option Value := some (int n)

#guard barrierpipe.accepted

-- The pinned parity `((ko // num_stages) % num_stages) ^ 1` (line 30; the transcription drops
-- the redundant parentheses) stays a source expression, unevaluated.
private def parity : Value := .binary .mod (.binary .floorDiv (id `ko) (id `num_stages)) (id `num_stages)
#guard ((steps? barrierpipe).bind (·[0]?)) ==
  some (ws 1, .mbarrierWaitParity (mbar (.binary .add slot (id `num_stages))) (.binary .xor parity (int 1)))

-- Every call with its role, in source order.
#guard (steps? barrierpipe).map (·.map fun (r, op) => (r, match op with
    | .mbarrierWaitParity .. => "wait" | .tmaCopy .. => "tma" | .mbarrierArrive .. => "arrive" | _ => "other")) ==
  some [(ws 1, "wait"), (ws 1, "tma"), (ws 1, "tma"), (ws 1, "arrive"), (ws 0, "wait"), (ws 0, "arrive")]
#guard ((steps? barrierpipe).bind (·[3]?)) == some (ws 1, .mbarrierArrive (mbar slot))
#guard ((steps? barrierpipe).bind (·[4]?)) == some (ws 0, .mbarrierWaitParity (mbar slot) parity)
#guard ((steps? barrierpipe).bind (·[1]?)).map (fun (_, op) => match op with
    | .tmaCopy _ dst b => dst == .index `A_shared [.atIndex slot, .slice none none, .slice none none] && b == mbar slot
    | _ => false) == some true

-- The calls this part admits, outside any role.
private def calls : Program := tilelang {
  @tilelang.jit def calls(X, Y): {
    Out = T.empty([1], T.float32);
    with T.Kernel(1, threads=256) as b: {
      B = T.alloc_barrier([128, 128]);
      T.sync_threads();
      T.sync_threads(1, 128);
      T.sync_threads(arrive_count=128, barrier_id=2);
      T.named_barrier_arrive(1, 128);
      T.mbarrier_expect_tx(B[0], 4096);
      T.mbarrier_expect_tx(mbarrier=B[1], tx=n)
    }; return Out
  }
}
#guard calls.accepted
#guard steps? calls == some [(none, .blockBarrier), (none, .namedBarrier (int 1) (int 128)),
  (none, .namedBarrier (int 2) (int 128)), (none, .namedArrive (int 1) (int 128)),
  (none, .mbarrierExpectTx (.index `B [.atIndex (int 0)]) (int 4096)),
  (none, .mbarrierExpectTx (.index `B [.atIndex (int 1)]) (id `n))]

-- Nested roles: a call takes the innermost enclosing `T.ws` role, not the outermost.
private def nested : Program := tilelang {
  @tilelang.jit def nested(X, Y): {
    Out = T.empty([1], T.float32);
    with T.Kernel(1, threads=256) as b: {
      with T.ws(1): {
        T.sync_threads();
        with T.ws(0): {
          T.sync_threads()
        }
      }
    }; return Out
  }
}
#guard nested.accepted
#guard steps? nested == some [(ws 1, .blockBarrier), (ws 0, .blockBarrier)]

/-! Parse failures and admission limits. -/

private def eager (device : String) : String :=
  "tilelang { @tilelang.jit def f(X, Y): {Out = T.empty([1], T.float32); " ++
  "with T.Kernel(1, threads=32) as b: {" ++ device ++ "}; return Out} }"

private def checkAdmission (body : String) (expected : Bool) : Elab.Command.CommandElabM Unit := do
  let code := "#guard (" ++ eager body ++ ").accepted == " ++ toString expected
  match Parser.runParserCategory (← getEnv) `command code with
  | .ok stx => Elab.Command.elabCommand stx
  | .error e => throwError "expected a quoted typed program: {e}: {body}"

private def parses (body : String) : Elab.Command.CommandElabM Bool :=
  return (Parser.runParserCategory (← getEnv) `term (eager body)).isOk

run_cmd
  -- A keyword outside the pinned signature is a parse failure.
  for body in ["T.sync_threads(id=1, count=2)", "T.named_barrier_arrive(1, 2, scope=X)",
      "T.mbarrier_expect_tx(B, 1, bytes=2)", "T.mbarrier_arrive(mbarrier=B, cta=0)",
      "T.mbarrier_wait_parity(mbarrier=B, phase=0)", "T.tma_copy(X, Y, barrier=B, mask=1)"] do
    if ← parses body then throwError "unexpected parse: {body}"
  -- One `sync_threads` operand has no documented reading; arity and binding are checked.
  for body in ["T.sync_threads(1)", "T.sync_threads(1, 2, 3)", "T.sync_threads(barrier_id=1)",
      "T.named_barrier_arrive(1)", "T.mbarrier_expect_tx(B)", "T.mbarrier_expect_tx(B, 1, tx=2)",
      "T.mbarrier_arrive(mbarrier=B, cta_id=0)", "Z = T.sync_threads()"] do
    checkAdmission body false
  for body in ["T.sync_threads()", "T.sync_threads(barrier_id=1, arrive_count=32)",
      "T.named_barrier_arrive(thread_count=32, barrier_id=1)", "T.mbarrier_expect_tx(tx=8, mbarrier=B)"] do
    checkAdmission body true

-- Elaboration on its own rejects a call it does not cover.
#guard (Statement.syncOp (.invoke `T.sync_threads [.pos (int 1)])).toBool == false
#guard (Statement.syncOp (.invoke `T.mbarrier_arrive [.keyword `mbarrier (id `B), .keyword `cta_id (int 0)])).toBool == false
#guard (Statement.syncOp (.invoke `T.gemm [])).toBool == false

end TileLangSyncTests
