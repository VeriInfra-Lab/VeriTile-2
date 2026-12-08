import VeriTile.TileLang

/-! A3.5 (#87) loop forms. One fixture uses every admitted loop form through the
public quotation; `Program.loops` elaborates each header to its typed form. -/
namespace TileLangLoopsTests
open Lean VeriTile.TileLang

private def fixture : Program := tilelang {
  @tilelang.jit def loops(n, k, sm): {
    @T.prim_func def main(A: T.Tensor([64], T.int32), B: T.Tensor([64], T.int32)): {
      with T.Kernel(sm, threads=128) as bx: {
        for i in T.Serial(4): { B[i] = A[i] };
        for i in T.serial(0, 8, 2): { B[i] = A[i] };
        for i in range(2, 6): { B[i] = A[i] };
        for i in T.Vectorized(4): { B[i] = A[i] };
        for i in T.vectorized(0, 4): { B[i] = A[i] };
        for i, j in T.Parallel(4, 8): { B[i * 8 + j] = A[i * 8 + j] };
        for ko in T.Pipelined(n, num_stages=k): { B[ko] = A[ko] };
        for x, y in T.Persistent([4, 8], sm, bx): { B[x * 8 + y] = A[x * 8 + y] }
      }
    }; return main
  }
}

private def loops? (p : Program) : Option (List LoopForm) :=
  match p.loops with | .ok ls => some ls | .error _ => none

private def int (n : Nat) : Value := .integer n
private def id (n : Name) : Value := .ident n
private def upTo (i : Name) (stop : Value) : LoopRange := ⟨i, int 0, stop, int 1⟩

#guard fixture.accepted

-- Each form parses, is admitted and elaborates to its schedule.
#guard (loops? fixture).map (·.map (·.schedule)) == some ([.serial, .serial, .serial, .vectorized,
  .vectorized, .parallel, .pipelined (id `k), .persistent (id `sm) (id `bx) (int 8)] : List LoopSchedule)

-- One (start, stop, step) range per binder; Parallel and Persistent bind one name per extent.
#guard (loops? fixture).map (·.map (·.ranges)) == some [
  [upTo `i (int 4)], [⟨`i, int 0, int 8, int 2⟩], [⟨`i, int 2, int 6, int 1⟩], [upTo `i (int 4)],
  [upTo `i (int 4)], [upTo `i (int 4), upTo `j (int 8)], [upTo `ko (id `n)],
  [upTo `x (int 4), upTo `y (int 8)]]

-- `T.Pipelined(n, num_stages=k)` keeps `k` symbolic: the marker holds the source name.
#guard ((loops? fixture).bind (·[6]?)).map (·.schedule) == some (LoopSchedule.pipelined (id `k))

-- The A5.7 hook exists exactly on the `T.Parallel` loop.
#guard (loops? fixture).map (·.map (·.parallelObligation?.isSome)) ==
  some [false, false, false, false, false, true, false, false]
private def nth? (n : Nat) : Option LoopForm := (loops? fixture).bind (·[n]?)
private def body58 : List Statement :=
  [.assign (.index `B [.atIndex (.binary .add (.binary .mul (id `i) (int 8)) (id `j))])
    (.index `A [.atIndex (.binary .add (.binary .mul (id `i) (int 8)) (id `j))])]
#guard (nth? 5).bind (fun l => l.parallelObligation?) ==
  some (ParallelObligation.mk [upTo `i (int 4), upTo `j (int 8)] body58)

-- The A5.8 marker erases to a serial loop over the same ranges and body; others are unchanged.
#guard ((loops? fixture).bind (·[6]?)).map (fun l => l.erasePipelining == {l with schedule := LoopSchedule.serial}) == some true
#guard (loops? fixture).map (·.map (fun l => l.erasePipelining == l)) ==
  some [true, true, true, true, true, true, false, true]

/-! Admission of hand-built headers. -/

private def one : Value := int 1
private def direct (body : List Statement) : Program :=
  ⟨.tileLang, [], some [], .direct ⟨`outer, [],
    [.assign (.variable `O) (.call `T.empty [.pos (.list [one]), .pos (id `T.int32)]),
     .kernel [.pos one] [`b] body, .ret (id `O)]⟩⟩
private def loop (bs : List Name) (iter : Name) (args : List Argument) : Program :=
  direct [.loop bs iter args [.assign (.variable `x) one]]
private def pos (n : Nat) : List Argument := List.replicate n (.pos one)

#guard [1, 2, 3].all fun n => (loop [`i] `T.Serial (pos n)).accepted && (loop [`i] `range (pos n)).accepted
#guard !(loop [`i] `T.Serial (pos 4)).accepted && !(loop [`i] `range (pos 4)).accepted
#guard !(loop [`i] `T.Serial (pos 1 ++ [.keyword `annotations one])).accepted
#guard (loop [`i] `T.Vectorized (pos 2)).accepted && !(loop [`i] `T.Vectorized (pos 3)).accepted
#guard !(loop [`i, `j] `T.Serial (pos 1)).accepted
-- Persistent needs a non-empty domain list and one binder per domain entry.
private def domain (n : Nat) : Argument := .pos (.list (List.replicate n one))
#guard (loop [`x, `y] `T.Persistent [domain 2, .pos one, .pos one]).accepted
#guard (loop [`x, `y] `T.Persistent [domain 2, .pos one, .pos one, .pos one]).accepted
#guard (loop [`x, `y] `T.Persistent [domain 2, .pos one, .pos one, .keyword `group_size one]).accepted
#guard !(loop [`x] `T.Persistent [domain 2, .pos one, .pos one]).accepted
#guard !(loop [`x] `T.Persistent [.pos one, .pos one, .pos one]).accepted
#guard !(loop [`x] `T.Persistent [domain 0, .pos one, .pos one]).accepted
-- LoopForm forms outside A3.5 stay unadmitted.
#guard !(loop [`i] `T.Unroll (pos 1)).accepted && !(loop [`i] `T.unroll (pos 1)).accepted

-- Elaboration rejects headers admission would reject, independently.
private def form? (bs : List Name) (iter : Name) (args : List Argument) : Bool :=
  (Statement.loopForm (.loop bs iter args [])).toBool
#guard !form? [`i] `T.Unroll (pos 1)
#guard !form? [`i] `T.Vectorized (pos 3)
#guard !form? [`x] `T.Persistent [domain 2, .pos one, .pos one]
#guard !form? [`i, `j] `T.Parallel (pos 1)
#guard !form? [`i] `T.Pipelined (pos 1 ++ [.keyword `order one])
#guard form? [`i] `T.Pipelined (pos 2 ++ [.keyword `num_stages one])
-- `T.Pipelined(0, NT)` without `num_stages`, as in examples/linear_attention/example_retention_fwd.py:55.
#guard (loop [`i] `T.Pipelined (pos 2)).accepted
#guard (Statement.loopForm (.loop [`i] `T.Pipelined (pos 2) [])).toOption.map (·.schedule) ==
  some (LoopSchedule.pipelined (int 0))

end TileLangLoopsTests
