import VeriTile.TileLang.Scale.WarpOps
import VeriTile.TileLang.Scale.ThreadReturn

/-! UNSIGNED (#2804 F6b). Warp exchanges in a TileScale thread body: `T.tvm_warp_shuffle`, its
`_up`/`_down` forms, `T.warp_any`, and (#2804 P14) `T.warp_reduce_sum`.

**Lowering at the pins.** TVM `23bce012` (`src/target/source/intrin_rule_cuda.cc`,
`DispatchCUDAShuffle`) lowers `tvm_warp_shuffle(mask, var, lane, width, warp_size)` to
`__shfl_sync(mask, var, lane, width)`, and the `_up`/`_down` forms to `__shfl_up_sync` and
`__shfl_down_sync`; the fifth argument is dropped. TileScale `9ba8a605` (`builtin.py`
`warp_any`, `codegen_cuda.cc`) lowers `T.warp_any(value, mask=-1)` to `__any_sync(mask, value)`.
TileScale `9ba8a605` lowers `T.warp_reduce_sum(value)` (`reduce_op.py:387–400`) to
`tl::warp_reduce_sum(value)` (`codegen_cuda.cc:1741–1742`), whose body (`reduce.h:253–266`)
uses `SumOp` (`reduce.h:24–28`) in five `value = value + __shfl_xor_sync(0xffffffff, value, d)`
steps for `d` = 16, 8, 4, 2, 1: every lane ends with the sum of the 32 operands. Its mask is the
full warp, fixed in the template.
Every lane named in the mask must execute the same call, so the reading needs a converged warp.

**The reading.** At one execution of a site by a converged warp, lane `l` receives
`receive k vals arg l`, where `vals j` is lane `j`'s operand there. Lane `l` evaluates neither
its own operand nor another lane's: the exchanged value comes from the warp-level reading.

**Per-thread form.** The thread cursor has no warp-collective event. A site becomes a read of
this thread's exchange cell `#warp_exchange[i, k]` for site `i` and occurrence `k`, and a
per-site occurrence counter in `#warp_occurrence[i]` counts the executions. That the cells hold
the warp-level values is the named premise `Faithful` (DL-158). Nothing here proves it of a run.

**Convergence (DL-159).** `check` refuses a site under lane-divergent control, after a
lane-divergent exit, or with a mask other than the full warp. Loop bodies are walked until the
loop head reaches a fixpoint (`loopFix`), and a `while` condition is classified on every pass.
Lane dependence is syntactic:
the thread index `t` varies, and `t // K`, `t % K // 32` and `t < K` are warp-uniform when
`32 ∣ K` (`div_warp`, `mod_div_warp`, `lt_warp`). A literal `K` is checked; any other `K` on the
control path to a site is returned as a premise `32 ∣ K ∧ 0 < K` of the launch.

**Source lanes.** A lane whose operand some lane receives must have stored the alloc_var
scalars of that operand before the site, on its own path (`visit`). For a broadcast from the literal
lane `s`, only lane `s` is a source, so on a hand-written body without `zeroDecls` (such as
`k25Dd440CellBody`) the read at K25 `DD:440` is the elected lane's (`T.shuffle_elect(32)` under
DL-152 with `ℓ = s`), not a read before its first store. Note (#2987 F2): on the generated K25/K26
bodies (`DispatchPatched.programP1P2` / `CachedDispatchPatched.programP1`), F14's zero store
(`zeroDecls`, `Scale/Scoped.lean`) writes `total_offset[0]` and `num_tokens_to_recv[0]` on lane 0
regardless of election, so `WarpShuffle.check` passes at `ℓ ≠ 0` (e.g. `ℓ = 7`) as well as
`ℓ = 0`; the `ℓ = 0` dependence on those generated bodies rests on DL-152 alone. -/

namespace VeriTile.TileLang.Scale
open Lean VeriTile.Dist VeriTile.TileLang.Exec

namespace WarpShuffle

/-! ## The warp-level reading -/

/-- `tvm_warp_shuffle` (`idx`), `_up`, `_down`, `T.warp_any`, and `T.warp_reduce_sum` (`sum`). -/
inductive Kind where
  | idx | up | down | any | sum
  deriving DecidableEq, Repr

/-- The lane whose operand lane `l` receives at width 32: `__shfl_sync` takes lane `arg mod 32`;
`__shfl_up_sync`/`__shfl_down_sync` take `l ∓ arg` when it stays inside the warp, else `l`. This
matches PTX `shfl.sync` only for deltas in 0..31 (PTX reads `b[4:0]`, the delta mod 32), so
`parse` refuses every other delta by name (`deltaRefusal`). -/
def srcLane : Kind → Int → Fin 32 → Fin 32
  | .idx, arg, _ => ⟨(arg % 32).toNat, by omega⟩
  | .up, d, l => if h : 0 ≤ d ∧ d ≤ l.val then ⟨l.val - d.toNat, by have := l.isLt; omega⟩ else l
  | .down, d, l => if h : 0 ≤ d ∧ l.val + d < 32 then ⟨l.val + d.toNat, by omega⟩ else l
  | .any, _, l | .sum, _, l => l

/-- What lane `l` of a converged warp receives when lane `j` holds `vals j`. `__any_sync` is
non-zero exactly when some lane's predicate is, read here as `1` or `0`. `warp_reduce_sum` is the
sum of the 32 operands in exact integers: on a run where the int32 sum wraps, `Faithful` fails. -/
def receive (k : Kind) (vals : Fin 32 → Int) (arg : Int) (l : Fin 32) : Int :=
  match k with
  | .any => if (List.finRange 32).any (fun j => vals j != 0) then 1 else 0
  | .sum => ((List.finRange 32).map vals).sum
  | k => vals (srcLane k arg l)

/-- A broadcast from lane `s` gives every lane lane `s`'s operand. -/
theorem receive_broadcast (vals : Fin 32 → Int) {s : Nat} (hs : s < 32) (l : Fin 32) :
    receive .idx vals s l = vals ⟨s, hs⟩ := by
  show vals (srcLane .idx s l) = vals ⟨s, hs⟩
  congr 1
  ext
  simp only [srcLane, Fin.val_mk]
  omega

/-- With one source argument for the warp, every lane receives the same value. -/
theorem receive_idx_uniform (vals : Fin 32 → Int) (arg : Int) (l l' : Fin 32) :
    receive .idx vals arg l = receive .idx vals arg l' := rfl

/-- A vote gives every lane the same value. -/
theorem receive_any_uniform (vals : Fin 32 → Int) (a b : Int) (l l' : Fin 32) :
    receive .any vals a l = receive .any vals b l' := rfl

/-- #2804 P14. A warp sum gives every lane the same value, the sum of the 32 operands. -/
theorem receive_sum (vals : Fin 32 → Int) (a : Int) (l : Fin 32) :
    receive .sum vals a l = ((List.finRange 32).map vals).sum := rfl

theorem receive_any_iff (vals : Fin 32 → Int) (a : Int) (l : Fin 32) :
    receive .any vals a l = 1 ↔ ∃ j, vals j ≠ 0 := by
  simp only [receive]
  split <;> simp_all [List.any_eq_true]

/-- `__shfl_up_sync` by `d ≤ l` gives lane `l` lane `l - d`'s operand. -/
theorem receive_up (vals : Fin 32 → Int) {d : Nat} {l : Fin 32} (h : d ≤ l.val) :
    receive .up vals d l = vals ⟨l.val - d, by have := l.isLt; omega⟩ := by
  show vals (srcLane .up d l) = _
  have h' : (0 : Int) ≤ d ∧ (d : Int) ≤ l.val := by omega
  simp only [srcLane, dif_pos h', Int.toNat_natCast]

/-- `__shfl_down_sync` by `d` with `l + d < 32` gives lane `l` lane `l + d`'s operand. -/
theorem receive_down (vals : Fin 32 → Int) {d : Nat} {l : Fin 32} (h : l.val + d < 32) :
    receive .down vals d l = vals ⟨l.val + d, h⟩ := by
  show vals (srcLane .down d l) = _
  have h' : (0 : Int) ≤ d ∧ (l.val : Int) + d < 32 := by omega
  simp only [srcLane, dif_pos h', Int.toNat_natCast]

/-- `t / K` takes one value on each warp when `32 ∣ K`. -/
theorem div_warp {K w l : Nat} (hK : 32 ∣ K) (hl : l < 32) : (32 * w + l) / K = 32 * w / K := by
  obtain ⟨m, rfl⟩ := hK
  rw [← Nat.div_div_eq_div_mul, ← Nat.div_div_eq_div_mul]
  congr 1
  omega

/-- `t % K / 32` takes one value on each warp when `32 ∣ K`. -/
theorem mod_div_warp {K w l : Nat} (hK : 32 ∣ K) (hl : l < 32) :
    (32 * w + l) % K / 32 = 32 * w % K / 32 := by
  obtain ⟨m, rfl⟩ := hK
  have h1 : (32 * w + l) / 32 = w := by omega
  have h2 : 32 * w / 32 = w := by omega
  have h3 : (32 * w + l) % 32 = l := by omega
  have h4 : 32 * w % 32 = 0 := by omega
  rw [Nat.mod_mul, Nat.mod_mul, h1, h2, h3, h4]
  generalize w % m = r
  omega

/-- `t < K` takes one value on each warp when `32 ∣ K`. -/
theorem lt_warp {K w l : Nat} (hK : 32 ∣ K) (hl : l < 32) : 32 * w + l < K ↔ 32 * w < K := by
  obtain ⟨m, rfl⟩ := hK
  omega

/-! ## Sites -/

/-- The five TileScale warp reductions (`reduce_op.py:387–464`); only `warp_reduce_sum` has a
reading (#2804 P14). -/
def isReduce (c : Name) : Bool :=
  [`T.warp_reduce_sum, `T.warp_reduce_max, `T.warp_reduce_min, `T.warp_reduce_bitand,
    `T.warp_reduce_bitor].contains c

def isExchange (c : Name) : Bool :=
  WarpOps.isShuffle c || c == `T.warp_any || isReduce c

def kindOf : Name → Option Kind
  | `T.tvm_warp_shuffle => some .idx
  | `T.tvm_warp_shuffle_up => some .up
  | `T.tvm_warp_shuffle_down => some .down
  | `T.warp_any => some .any
  | `T.warp_reduce_sum => some .sum
  | _ => none

/-- DL-159: a partial mask leaves lanes out of the exchange. -/
def maskRefusal : String := "warp exchange needs the full warp mask -1"

/-- DL-158: PTX reads an up/down delta mod 32, and `srcLane` reads it only in 0..31. -/
def deltaRefusal : String := "warp shuffle up/down needs a literal delta in 0..31"

/-- #2804 P14: `warp_reduce_max`, `_min`, `_bitand` and `_bitor` have no reading here. -/
def reduceKindRefusal : String := "warp reduction other than warp_reduce_sum has no reading"

/-- #2804 P14: the pinned `warp_reduce_sum(value)` takes exactly one value. -/
def reduceArgsRefusal : String := "warp_reduce_sum takes one value"

/-- #2804 P14: a warp reduction is read only as the whole value of an assignment to a name or to
the F14 cell `x[0]`. -/
def reduceShapeRefusal : String := "warp_reduce_sum is read only as the whole value of an assignment"

def fullMask : Value → Bool
  | .neg (.integer 1) | .integer 4294967295 => Bool.true
  | _ => Bool.false

structure Site where
  kind : Kind
  operand : Value
  /-- The source lane (`idx`) or the delta (`up`, `down`). -/
  arg : Value

def split5 : List Argument → Option (Value × Value × Value × Value × Value)
  | .pos m :: r1 => match r1 with
    | .pos v :: r2 => match r2 with
      | .pos s :: r3 => match r3 with
        | .pos w :: r4 => match r4 with
          | [.pos z] => some (m, v, s, w, z)
          | _ => none
        | _ => none
      | _ => none
    | _ => none
  | _ => none

def parseShuffle (k : Kind) (args : List Argument) : Except String Site := do
  let some (m, v, s, w, z) := split5 args
    | throw "warp shuffle takes mask, value, lane, width and warp size"
  unless fullMask m do throw maskRefusal
  unless (match w, z with | .integer 32, .integer 32 => Bool.true | _, _ => Bool.false) do
    throw "warp shuffle needs width and warp size 32"
  if k != .idx then
    unless (match s with | .integer n => decide (n < 32) | _ => Bool.false) do throw deltaRefusal
  return ⟨k, v, s⟩

/-- The pinned argument lists: `(mask, var, lane, width, warp_size)` and `(value, mask=-1)`. -/
def parse (c : Name) (args : List Argument) : Except String Site := do
  if isReduce c && c != `T.warp_reduce_sum then throw reduceKindRefusal
  let some k := kindOf c | throw "not a warp exchange"
  match k with
  | .sum =>
    match args with
    | [.pos v] | [.keyword `value v] => return ⟨.sum, v, .integer 0⟩
    | _ => throw reduceArgsRefusal
  | .any =>
    match args with
    | [.pos v] => return ⟨.any, v, .integer 0⟩
    | [.pos v, .pos m] | [.pos v, .keyword `mask m] =>
      unless fullMask m do throw maskRefusal
      return ⟨.any, v, .integer 0⟩
    | _ => throw "warp_any takes a value and a mask"
  | k => parseShuffle k args

/-! ## Kernel-reducible `Value` equality -/

mutual
/-- Kernel-reducible structural equality on `Value` (the derived `BEq Value` is `partial`). -/
def valueEq : Value → Value → Bool
  | .ident a, .ident b => a == b
  | .integer a, .integer b => a == b
  | .decimal a, .decimal b => a == b
  | .string a, .string b => a == b
  | .boolean a, .boolean b => a == b
  | .tuple xs, .tuple ys => valueListEq xs ys
  | .list xs, .list ys => valueListEq xs ys
  | .index b1 c1, .index b2 c2 => b1 == b2 && indexListEq c1 c2
  | .neg x, .neg y => valueEq x y
  | .not x, .not y => valueEq x y
  | .binary o1 x1 y1, .binary o2 x2 y2 => o1 == o2 && valueEq x1 x2 && valueEq y1 y2
  | .conditional a1 b1 c1, .conditional a2 b2 c2 =>
    valueEq a1 a2 && valueEq b1 b2 && valueEq c1 c2
  | .call c1 a1, .call c2 a2 => c1 == c2 && argListEq a1 a2
  | .layout s1 cs1 m1, .layout s2 cs2 m2 => valueEq s1 s2 && cs1 == cs2 && valueEq m1 m2
  | .layoutMap b1 l1, .layoutMap b2 l2 => b1 == b2 && valueEq l1 l2
  | _, _ => Bool.false

def valueListEq : List Value → List Value → Bool
  | [], [] => Bool.true
  | x :: xs, y :: ys => valueEq x y && valueListEq xs ys
  | _, _ => Bool.false

def argListEq : List Argument → List Argument → Bool
  | [], [] => Bool.true
  | .pos x :: xs, .pos y :: ys => valueEq x y && argListEq xs ys
  | .keyword k1 x :: xs, .keyword k2 y :: ys => k1 == k2 && valueEq x y && argListEq xs ys
  | _, _ => Bool.false

def indexListEq : List Index → List Index → Bool
  | [], [] => Bool.true
  | .atIndex x :: xs, .atIndex y :: ys => valueEq x y && indexListEq xs ys
  | .slice a1 b1 :: xs, .slice a2 b2 :: ys =>
    (match a1, a2 with | none, none => Bool.true | some x, some y => valueEq x y | _, _ => Bool.false) &&
    (match b1, b2 with | none, none => Bool.true | some x, some y => valueEq x y | _, _ => Bool.false) &&
    indexListEq xs ys
  | _, _ => Bool.false
end

private theorem binary_beq_iff (a b : Binary) : (a == b) = Bool.true ↔ a = b := by
  cases a <;> cases b <;> constructor <;> intro h <;> first | rfl | cases h

mutual
/-- `valueEq` is exact structural equality on `Value` (#2975 review follow-up). -/
theorem valueEq_iff : ∀ a b : Value, valueEq a b = Bool.true ↔ a = b
  | .ident a, .ident b => by simp [valueEq]
  | .integer a, .integer b => by simp [valueEq]
  | .decimal a, .decimal b => by simp [valueEq]
  | .string a, .string b => by simp [valueEq]
  | .boolean a, .boolean b => by simp [valueEq]
  | .tuple xs, .tuple ys => by simp [valueEq, valueListEq_iff xs ys]
  | .list xs, .list ys => by simp [valueEq, valueListEq_iff xs ys]
  | .index b1 c1, .index b2 c2 => by simp [valueEq, indexListEq_iff c1 c2]
  | .neg x, .neg y => by simp [valueEq, valueEq_iff x y]
  | .not x, .not y => by simp [valueEq, valueEq_iff x y]
  | .binary o1 x1 y1, .binary o2 x2 y2 => by
    simp [valueEq, binary_beq_iff o1 o2, valueEq_iff x1 x2, valueEq_iff y1 y2, and_assoc]
  | .conditional a1 b1 c1, .conditional a2 b2 c2 => by
    simp [valueEq, valueEq_iff a1 a2, valueEq_iff b1 b2, valueEq_iff c1 c2, and_assoc]
  | .call c1 a1, .call c2 a2 => by simp [valueEq, argListEq_iff a1 a2]
  | .layout s1 cs1 m1, .layout s2 cs2 m2 => by
    simp [valueEq, valueEq_iff s1 s2, valueEq_iff m1 m2, and_assoc]
  | .layoutMap b1 l1, .layoutMap b2 l2 => by simp [valueEq, valueEq_iff l1 l2]
  | .ident _, .integer _ | .ident _, .decimal _ | .ident _, .string _ | .ident _, .boolean _
  | .ident _, .tuple _ | .ident _, .list _ | .ident _, .index _ _ | .ident _, .neg _
  | .ident _, .not _ | .ident _, .binary _ _ _ | .ident _, .conditional _ _ _
  | .ident _, .call _ _ | .ident _, .layout _ _ _ | .ident _, .layoutMap _ _
  | .integer _, .ident _ | .integer _, .decimal _ | .integer _, .string _ | .integer _, .boolean _
  | .integer _, .tuple _ | .integer _, .list _ | .integer _, .index _ _ | .integer _, .neg _
  | .integer _, .not _ | .integer _, .binary _ _ _ | .integer _, .conditional _ _ _
  | .integer _, .call _ _ | .integer _, .layout _ _ _ | .integer _, .layoutMap _ _
  | .decimal _, .ident _ | .decimal _, .integer _ | .decimal _, .string _ | .decimal _, .boolean _
  | .decimal _, .tuple _ | .decimal _, .list _ | .decimal _, .index _ _ | .decimal _, .neg _
  | .decimal _, .not _ | .decimal _, .binary _ _ _ | .decimal _, .conditional _ _ _
  | .decimal _, .call _ _ | .decimal _, .layout _ _ _ | .decimal _, .layoutMap _ _
  | .string _, .ident _ | .string _, .integer _ | .string _, .decimal _ | .string _, .boolean _
  | .string _, .tuple _ | .string _, .list _ | .string _, .index _ _ | .string _, .neg _
  | .string _, .not _ | .string _, .binary _ _ _ | .string _, .conditional _ _ _
  | .string _, .call _ _ | .string _, .layout _ _ _ | .string _, .layoutMap _ _
  | .boolean _, .ident _ | .boolean _, .integer _ | .boolean _, .decimal _ | .boolean _, .string _
  | .boolean _, .tuple _ | .boolean _, .list _ | .boolean _, .index _ _ | .boolean _, .neg _
  | .boolean _, .not _ | .boolean _, .binary _ _ _ | .boolean _, .conditional _ _ _
  | .boolean _, .call _ _ | .boolean _, .layout _ _ _ | .boolean _, .layoutMap _ _
  | .tuple _, .ident _ | .tuple _, .integer _ | .tuple _, .decimal _ | .tuple _, .string _
  | .tuple _, .boolean _ | .tuple _, .list _ | .tuple _, .index _ _ | .tuple _, .neg _
  | .tuple _, .not _ | .tuple _, .binary _ _ _ | .tuple _, .conditional _ _ _
  | .tuple _, .call _ _ | .tuple _, .layout _ _ _ | .tuple _, .layoutMap _ _
  | .list _, .ident _ | .list _, .integer _ | .list _, .decimal _ | .list _, .string _
  | .list _, .boolean _ | .list _, .tuple _ | .list _, .index _ _ | .list _, .neg _
  | .list _, .not _ | .list _, .binary _ _ _ | .list _, .conditional _ _ _
  | .list _, .call _ _ | .list _, .layout _ _ _ | .list _, .layoutMap _ _
  | .index _ _, .ident _ | .index _ _, .integer _ | .index _ _, .decimal _ | .index _ _, .string _
  | .index _ _, .boolean _ | .index _ _, .tuple _ | .index _ _, .list _ | .index _ _, .neg _
  | .index _ _, .not _ | .index _ _, .binary _ _ _ | .index _ _, .conditional _ _ _
  | .index _ _, .call _ _ | .index _ _, .layout _ _ _ | .index _ _, .layoutMap _ _
  | .neg _, .ident _ | .neg _, .integer _ | .neg _, .decimal _ | .neg _, .string _
  | .neg _, .boolean _ | .neg _, .tuple _ | .neg _, .list _ | .neg _, .index _ _
  | .neg _, .not _ | .neg _, .binary _ _ _ | .neg _, .conditional _ _ _
  | .neg _, .call _ _ | .neg _, .layout _ _ _ | .neg _, .layoutMap _ _
  | .not _, .ident _ | .not _, .integer _ | .not _, .decimal _ | .not _, .string _
  | .not _, .boolean _ | .not _, .tuple _ | .not _, .list _ | .not _, .index _ _
  | .not _, .neg _ | .not _, .binary _ _ _ | .not _, .conditional _ _ _
  | .not _, .call _ _ | .not _, .layout _ _ _ | .not _, .layoutMap _ _
  | .binary _ _ _, .ident _ | .binary _ _ _, .integer _ | .binary _ _ _, .decimal _ | .binary _ _ _, .string _
  | .binary _ _ _, .boolean _ | .binary _ _ _, .tuple _ | .binary _ _ _, .list _ | .binary _ _ _, .index _ _
  | .binary _ _ _, .neg _ | .binary _ _ _, .not _ | .binary _ _ _, .conditional _ _ _
  | .binary _ _ _, .call _ _ | .binary _ _ _, .layout _ _ _ | .binary _ _ _, .layoutMap _ _
  | .conditional _ _ _, .ident _ | .conditional _ _ _, .integer _ | .conditional _ _ _, .decimal _ | .conditional _ _ _, .string _
  | .conditional _ _ _, .boolean _ | .conditional _ _ _, .tuple _ | .conditional _ _ _, .list _ | .conditional _ _ _, .index _ _
  | .conditional _ _ _, .neg _ | .conditional _ _ _, .not _ | .conditional _ _ _, .binary _ _ _
  | .conditional _ _ _, .call _ _ | .conditional _ _ _, .layout _ _ _ | .conditional _ _ _, .layoutMap _ _
  | .call _ _, .ident _ | .call _ _, .integer _ | .call _ _, .decimal _ | .call _ _, .string _
  | .call _ _, .boolean _ | .call _ _, .tuple _ | .call _ _, .list _ | .call _ _, .index _ _
  | .call _ _, .neg _ | .call _ _, .not _ | .call _ _, .binary _ _ _ | .call _ _, .conditional _ _ _
  | .call _ _, .layout _ _ _ | .call _ _, .layoutMap _ _
  | .layout _ _ _, .ident _ | .layout _ _ _, .integer _ | .layout _ _ _, .decimal _ | .layout _ _ _, .string _
  | .layout _ _ _, .boolean _ | .layout _ _ _, .tuple _ | .layout _ _ _, .list _ | .layout _ _ _, .index _ _
  | .layout _ _ _, .neg _ | .layout _ _ _, .not _ | .layout _ _ _, .binary _ _ _ | .layout _ _ _, .conditional _ _ _
  | .layout _ _ _, .call _ _ | .layout _ _ _, .layoutMap _ _
  | .layoutMap _ _, .ident _ | .layoutMap _ _, .integer _ | .layoutMap _ _, .decimal _ | .layoutMap _ _, .string _
  | .layoutMap _ _, .boolean _ | .layoutMap _ _, .tuple _ | .layoutMap _ _, .list _ | .layoutMap _ _, .index _ _
  | .layoutMap _ _, .neg _ | .layoutMap _ _, .not _ | .layoutMap _ _, .binary _ _ _ | .layoutMap _ _, .conditional _ _ _
  | .layoutMap _ _, .call _ _ | .layoutMap _ _, .layout _ _ _ => by simp [valueEq]

theorem valueListEq_iff : ∀ xs ys : List Value, valueListEq xs ys = Bool.true ↔ xs = ys
  | [], [] => by simp [valueListEq]
  | x :: xs, y :: ys => by simp [valueListEq, valueEq_iff x y, valueListEq_iff xs ys]
  | [], _ :: _ | _ :: _, [] => by simp [valueListEq]

theorem argListEq_iff : ∀ xs ys : List Argument, argListEq xs ys = Bool.true ↔ xs = ys
  | [], [] => by simp [argListEq]
  | .pos x :: xs, .pos y :: ys => by simp [argListEq, valueEq_iff x y, argListEq_iff xs ys]
  | .keyword k1 x :: xs, .keyword k2 y :: ys => by
    simp [argListEq, valueEq_iff x y, argListEq_iff xs ys, and_assoc]
  | [], _ :: _ | _ :: _, []
  | .pos _ :: _, .keyword _ _ :: _ | .keyword _ _ :: _, .pos _ :: _ => by simp [argListEq]

theorem indexListEq_iff : ∀ xs ys : List Index, indexListEq xs ys = Bool.true ↔ xs = ys
  | [], [] => by simp [indexListEq]
  | .atIndex x :: xs, .atIndex y :: ys => by simp [indexListEq, valueEq_iff x y, indexListEq_iff xs ys]
  | .slice a1 b1 :: xs, .slice a2 b2 :: ys => by
    cases a1 with
    | none =>
      cases a2 with
      | none =>
        cases b1 with
        | none => cases b2 <;> simp [indexListEq, indexListEq_iff xs ys]
        | some u =>
          cases b2 with
          | none => simp [indexListEq]
          | some v => simp [indexListEq, valueEq_iff u v, indexListEq_iff xs ys]
      | some _ => unfold indexListEq; simp
    | some x =>
      cases a2 with
      | none => unfold indexListEq; simp
      | some y =>
        cases b1 with
        | none => cases b2 <;> simp [indexListEq, valueEq_iff x y, indexListEq_iff xs ys]
        | some u =>
          cases b2 with
          | none => simp [indexListEq]
          | some v =>
            simp [indexListEq, valueEq_iff x y, valueEq_iff u v, indexListEq_iff xs ys, and_assoc]
  | [], _ :: _ | _ :: _, []
  | .atIndex _ :: _, .slice _ _ :: _ | .slice _ _ :: _, .atIndex _ :: _ => by simp [indexListEq]
end

def optValueEq : Option Value → Option Value → Bool
  | none, none => Bool.true
  | some x, some y => valueEq x y
  | _, _ => Bool.false

def valMem (xs : List Value) (v : Value) : Bool :=
  xs.any (valueEq v)

def valEraseDupsAux (seen : List Value) : List Value → List Value
  | [] => []
  | x :: xs => if valMem seen x then valEraseDupsAux seen xs else x :: valEraseDupsAux (x :: seen) xs

def valEraseDups (xs : List Value) : List Value :=
  valEraseDupsAux [] xs

/-! ## Convergence and source-lane check -/

/-- How a value varies over the lanes of a warp. `thr k` is `t % k` of the linear thread index
`t` (`t` itself for `none`). -/
inductive Dep where
  | uni
  | thr (k : Option Value)
  | var

def Dep.beq : Dep → Dep → Bool
  | .uni, .uni => Bool.true
  | .thr a, .thr b => optValueEq a b
  | .var, .var => Bool.true
  | _, _ => Bool.false

instance : BEq Dep := ⟨Dep.beq⟩

def Dep.join : Dep → Dep → Dep
  | .uni, d | d, .uni => d
  | .thr a, .thr b => if optValueEq a b then .thr a else .var
  | _, _ => .var

/-- Calls whose value depends on the lane. -/
def laneCall (c : Name) : Bool :=
  isExchange c || [`T.shuffle_elect, `T.get_thread_binding, `T.get_thread_bindings,
    `T.atom_add, `atom_add, `T.get_lane_idx].contains c

mutual
/-- The value reads memory or calls a lane-dependent function. -/
def reads : Value → Bool
  | .index .. | .layout .. | .layoutMap .. => Bool.true
  | .call c args => laneCall c || readsArgs args
  | .tuple xs | .list xs => readsAll xs
  | .neg x | .not x => reads x
  | .binary _ x y => reads x || reads y
  | .conditional a b c => reads a || reads b || reads c
  | _ => Bool.false
def readsAll : List Value → Bool
  | [] => Bool.false
  | x :: xs => reads x || readsAll xs
def readsArgs : List Argument → Bool
  | [] => Bool.false
  | .pos v :: as | .keyword _ v :: as => reads v || readsArgs as
end

mutual
/-- The value mentions a call satisfying `p`. -/
def mentions (p : Name → Bool) : Value → Bool
  | .call c args => p c || mentionsArgs p args
  | .index _ cs => mentionsIdx p cs
  | .tuple xs | .list xs => mentionsAll p xs
  | .neg x | .not x => mentions p x
  | .binary _ x y => mentions p x || mentions p y
  | .conditional a b c => mentions p a || mentions p b || mentions p c
  | .layout s _ m => mentions p s || mentions p m
  | .layoutMap _ l => mentions p l
  | _ => Bool.false
def mentionsAll (p : Name → Bool) : List Value → Bool
  | [] => Bool.false
  | x :: xs => mentions p x || mentionsAll p xs
def mentionsArgs (p : Name → Bool) : List Argument → Bool
  | [] => Bool.false
  | .pos v :: as | .keyword _ v :: as => mentions p v || mentionsArgs p as
def mentionsIdx (p : Name → Bool) : List Index → Bool
  | [] => Bool.false
  | .atIndex v :: is => mentions p v || mentionsIdx p is
  | .slice a b :: is =>
    (match a with | some v => mentions p v | none => Bool.false) ||
    (match b with | some v => mentions p v | none => Bool.false) || mentionsIdx p is
end

/-- The analysis state carried along a `continue` to the loop head or a `break` to the exit. -/
structure Snap where
  env : List (Name × Dep)
  given : List (Name × List Value)
  stored : List Name

structure St where
  env : List (Name × Dep) := []
  /-- The premises under which a name is warp-uniform. -/
  given : List (Name × List Value) := []
  /-- Premises of the value being classified. -/
  pending : List Value := []
  /-- Expressions `K` with the launch premise `32 ∣ K ∧ 0 < K` that admit a site. -/
  premises : List Value := []
  /-- A lane may have returned under lane-divergent control. -/
  gone : Bool := Bool.false
  /-- A lane may have left the current loop iteration under lane-divergent control. -/
  jumped : Bool := Bool.false
  declared : List Name := []
  stored : List Name := []
  /-- The join of the states at the `continue`s and `break`s of the innermost loop so far. -/
  cont : Option Snap := none
  brk : Option Snap := none

abbrev M := StateT St (Except String)

def need (ps : List Value) : M Unit :=
  modify fun s => {s with pending := s.pending ++ ps.filter (!valMem s.pending ·)}

def depOf (n : Name) : M Dep := do
  let s ← get
  need ((s.given.lookup n).getD [])
  return (s.env.lookup n).getD .uni

/-- `32 ∣ K ∧ 0 < K`: checked for a literal, a premise of the value otherwise. -/
def divides32 : Value → M Bool
  | .integer n => pure (0 < n && n % 32 == 0)
  | k => do need [k]; pure Bool.true

def dep : Value → M Dep
  | .ident n => depOf n
  | .call `T.get_thread_binding [] | .call `T.get_thread_binding [.pos (.integer 0)] => pure (.thr none)
  | .binary .floorDiv a c => do
    match ← dep a, ← dep c with
    | .uni, .uni => pure .uni
    | .thr k, .uni => do
      unless ← divides32 c do return .var
      if let some k := k then unless ← divides32 k do return .var
      pure .uni
    | _, _ => pure .var
  | .binary .lt a c | .binary .ge a c | .binary .gt c a | .binary .le c a => do
    -- `t < K` holds on whole warps when `32 ∣ K` (`lt_warp`).
    match ← dep a, ← dep c with
    | .uni, .uni => pure .uni
    | .thr none, .uni => do return if ← divides32 c then .uni else .var
    | _, _ => pure .var
  | .binary .mod a c => do
    match ← dep a, ← dep c with
    | .uni, .uni => pure .uni
    | .thr none, .uni => pure (.thr (some c))
    | _, _ => pure .var
  | .binary _ x y => do return if (← dep x) == .uni && (← dep y) == .uni then .uni else .var
  | .neg x | .not x => do return if (← dep x) == .uni then .uni else .var
  | v => do
    if reads v then return .var
    for n in Params.valueRefs v do
      unless (← depOf n) == .uni do return .var
    pure .uni

/-- A classification with the premises it rests on. -/
def classify (v : Value) : M (Dep × List Value) := do
  modify fun s => {s with pending := []}
  let d ← dep v
  return (d, (← get).pending)

def classifyArgs (args : List Argument) : M (Dep × List Value) := do
  let mut d := Dep.uni
  let mut ps := []
  for a in args do
    match a with
    | .pos v | .keyword _ v =>
      let (e, qs) ← classify v
      d := d.join e
      ps := ps ++ qs
  pure (d, ps)

/-- The control context: `none` under lane-divergent control, else the premises of its
warp-uniform conditions. -/
abbrev Ctx := Option (List Value)

def Ctx.under (cx : Ctx) : Dep × List Value → Ctx
  | (.uni, ps) => cx.map fun qs => valEraseDups (qs ++ ps)
  | _ => none

def setDep (n : Name) (d : Dep) (ps : List Value := []) : M Unit :=
  modify fun s => {s with env := (n, d) :: s.env.filter (·.1 != n), given := (n, ps) :: s.given.filter (·.1 != n)}

/-- The scalar names an operand reads that some earlier `T.alloc_var` declared. -/
def operandScalars (v : Value) : M (List Name) := do
  let s ← get
  return (Params.valueRefs v).filter s.declared.contains

def divergentRefusal : String := "warp exchange under lane-divergent control"
def exitRefusal : String := "warp exchange after a lane-divergent exit"
def voteRefusal : String := "warp vote outside a while T.warp_any condition has no reading"

def isVote (c : Name) : Bool := c == `T.warp_any || c == `T.warp_all

/-- A vote or a warp reduction that is not a site. -/
def stray (v : Value) : M Unit := do
  if mentions isVote v then throw voteRefusal
  if mentions isReduce v then throw reduceShapeRefusal

def strayArgs (args : List Argument) : M Unit := do
  if mentionsArgs isVote args then throw voteRefusal
  if mentionsArgs isReduce args then throw reduceShapeRefusal

/-- A branch arm that the lowering at this thread decides (F6, `T.shuffle_elect`). -/
def decided (ℓ : Nat) (threads : List Nat) (t : Nat) (c : Value) : Option Bool :=
  if mentions (fun n => n == `T.shuffle_elect || WarpOps.isShuffle n) c then
    match WarpOps.lowerV ℓ threads t c with
    | .ok (.boolean b) => some b
    | .ok (.binary .and _ (.boolean Bool.false)) => some Bool.false
    | _ => none
  else
    match c with
    | .boolean b => some b
    | .binary .and _ (.boolean Bool.false) => some Bool.false
    | _ => none

/-- Check that every scalar in `ns` has been stored before this exchange site. -/
def checkStored (t : Nat) : List Name → M Unit
  | [] => pure ()
  | n :: ns => do
    unless (← get).stored.contains n do
      throw s!"warp exchange source lane {t % 32} reads {n} before its first store"
    checkStored t ns

/-- One site at thread `t`: converged control, a pinned argument list, and source-lane stores.
The premises of the context become launch premises. -/
def visit (t : Nat) (cx : Ctx) (c : Name) (args : List Argument) : M (Dep × List Value) := do
  let s ← get
  if s.gone || s.jumped then throw exitRefusal
  let some ps := cx | throw divergentRefusal
  let x ← parse c args
  modify fun s => {s with premises := s.premises ++ ps.filter (!valMem s.premises ·)}
  -- Lane `t % 32` is a source unless the site is a broadcast from another literal lane.
  let source := match x.kind, x.arg with
    | .idx, .integer n => n % 32 == t % 32
    | _, _ => Bool.true
  if source then
    checkStored t (← operandScalars x.operand)
  match x.kind with
  | .any | .sum => pure (.uni, [])
  | .idx => do
    let (d, qs) ← classify x.arg
    return if d == .uni then (.uni, qs) else (.var, [])
  | _ => pure (.var, [])

def exchangeCall : Value → Option (Name × List Argument)
  | .call c args => if isExchange c then some (c, args) else none
  | _ => none

/-- A name assigned at this thread: a store under divergent control makes it lane-varying. -/
def assignTo (cx : Ctx) (n : Name) : Dep × List Value → M Unit
  | (d, ps) => do
    match cx with
    | some qs => setDep n d (valEraseDups (qs ++ ps))
    | none => setDep n .var
    modify fun s => if s.declared.contains n && !s.stored.contains n then
      {s with stored := n :: s.stored} else s

def joinEnv (a b : List (Name × Dep)) : List (Name × Dep) :=
  ((a.map (·.1)) ++ (b.map (·.1))).eraseDups.map fun n =>
    (n, ((a.lookup n).getD .uni).join ((b.lookup n).getD .uni))

def joinGiven (a b : List (Name × List Value)) : List (Name × List Value) :=
  ((a.map (·.1)) ++ (b.map (·.1))).eraseDups.map fun n =>
    (n, valEraseDups (((a.lookup n).getD []) ++ ((b.lookup n).getD [])))

def St.snap (s : St) : Snap := ⟨s.env, s.given, s.stored⟩

/-- Join two states: the classification is joined and a scalar is stored only if stored in both. -/
def Snap.join (a : Snap) : Option Snap → Snap
  | none => a
  | some b => ⟨joinEnv a.env b.env, joinGiven a.given b.given, a.stored.filter b.stored.contains⟩

/-- The loop head is unchanged by a pass: the same classification and premises for every name,
the same stored scalars, and the same exit flags. -/
def sameHead (a b : St) : Bool :=
  a.gone == b.gone && a.jumped == b.jumped &&
  a.stored.all b.stored.contains && b.stored.all a.stored.contains &&
  (a.env.map (·.1) ++ b.env.map (·.1) ++ a.given.map (·.1) ++ b.given.map (·.1)).all fun n =>
    (a.env.lookup n).getD .uni == (b.env.lookup n).getD .uni &&
    let x := (a.given.lookup n).getD []
    let y := (b.given.lookup n).getD []
    x.all (valMem y) && y.all (valMem x)

/-- shortcut: a loop that needs more passes is refused by name; derive the bound from the body
(2 steps per name, one per premise) if a real site needs more. -/
def loopFuel : Nat := 64

/-- DL-159: walk a loop body from the loop head until the head stops changing. The head is the
join of the entry and every back edge (the end of the body and each `continue`); `head`
classifies the loop condition there on each pass, so a condition or a dependence chain that
becomes lane-varying in a later pass is seen. The `break` states accumulate in `brk`. -/
def loopFix (head : M Ctx) (body : Ctx → M Unit) : Nat → M Unit
  | 0 => throw "warp exchange check found no loop fixpoint"
  | fuel + 1 => do
    let h ← get
    let cx ← head
    modify fun s => {s with cont := none}
    body cx
    let e ← get
    let b := e.snap.join e.cont
    let h' : St := {e with env := joinEnv h.env b.env, given := joinGiven h.given b.given
                           stored := h.stored.filter b.stored.contains, cont := h.cont}
    set h'
    unless sameHead h h' do loopFix head body fuel

/-- The state after a loop: the loop head at its fixpoint joined with every `break` state, with
the declarations, the exit flag and the `break` accumulator of the entry state `s0`. -/
def exitLoop (s0 : St) : M Unit := do
  let s1 ← get
  let x := s1.snap.join s1.brk
  set {s1 with env := x.env, given := x.given, stored := x.stored, declared := s0.declared
               jumped := s0.jumped, brk := s0.brk}

/-- Extract `T.warp_any` arguments when `c` is a `while T.warp_any(...)` condition. -/
private def warpAnyArgs (c : Value) : Option (List Argument) :=
  match exchangeCall c with
  | some (`T.warp_any, args) => some args
  | _ => none

private def strayIf (b : Bool) (c : Value) : M Unit :=
  if b then stray c else pure ()

/-- Head computation for a `while` loop (`T.warp_any` vote or plain condition). -/
def whileHead (t : Nat) (cx : Ctx) (s0 : St) (vote : Option (List Argument)) (c : Value) : M Ctx :=
  match vote with
  | some args => do
    -- Lanes that took a `continue` rejoin at the vote (`__any_sync`); a returned lane does not.
    modify fun s => {s with jumped := s0.jumped}
    let _ ← visit t cx `T.warp_any args
    pure cx
  | none => do return cx.under (← classify c)

/-- #2804 P4 (K25 `DD:440`/`DD:442`, K26 `DD:682`/`DD:684`): an in-place F14 scalar cell shuffle
`x[0] = T.tvm_warp_shuffle*(mask, x[0], ...)`, keeping arbitrary buffer-element stores
`buf[0] = T.tvm_warp_shuffle*(mask, y, ...)` outside the admitted forms (DL-153). -/
private def isSelfCellShuffle (n : Name) (c : Name) (args : List Argument) : Bool :=
  WarpOps.isShuffle c && match args with
    | _ :: .pos (.index m [.atIndex (.integer 0)]) :: _ => m == n
    | _ => Bool.false

private def cellExchangeSite? (n : Name) : List Index → Value → Option (Name × List Argument)
  | [.atIndex (.integer 0)], .call c args =>
    if isSelfCellShuffle n c args || isReduce c then some (c, args) else none
  | _, _ => none

private def walkAssignVar (t : Nat) (cx : Ctx) (n : Name) (v : Value) : M Unit :=
  match exchangeCall v with
  | some (c, args) => do
    if c == `T.warp_any then throw voteRefusal
    assignTo cx n (← visit t cx c args)
  | none => do
    stray v
    match v with
    | .call `T.alloc_var args => do
      setDep n .uni
      let init := args.any fun | .keyword `init _ => Bool.true | _ => Bool.false
      modify fun s => {s with declared := n :: s.declared.filter (· != n)}
      modify fun s => {s with stored := if init then n :: s.stored else s.stored.filter (· != n)}
    | _ => assignTo cx n (← classify v)

private def walkAssignIdx (t : Nat) (cx : Ctx) (n : Name) (cs : List Index) (v : Value) : M Unit :=
  match cellExchangeSite? n cs v with
  | some (c, args) => do assignTo cx n (← visit t cx c args)
  | none => do
    stray v
    assignTo cx n (← classify (.binary .add (.ident n) v))

mutual
/-- Statement/list recursion depth bound for `walkSFuel` / `walkLFuel`. -/
def stmtDepth : Statement → Nat
  | .branch _ y n => 1 + max (listDepth y) (listDepth n)
  | .loop _ _ _ body | .whileLoop _ body | .kernel _ _ body | .role _ body => 1 + listDepth body
  | _ => 1

def listDepth : List Statement → Nat
  | [] => 1
  | s :: ss => 1 + max (stmtDepth s) (listDepth ss)
end

mutual
def walkSFuel : Nat → Nat → List Nat → Nat → Ctx → Statement → M Unit
  | 0, _, _, _, _, _ => pure ()
  | fuel + 1, ℓ, threads, t, cx, s =>
    match s with
    | .assign (.variable n) v => walkAssignVar t cx n v
    -- #2804 P14: `x[0] = T.warp_reduce_sum(v)`, the F14 cell form of an alloc_var scalar `x`.
    | .assign (.index n cs) v => walkAssignIdx t cx n cs v
    | .update dst _ v =>
      match dst with
      | .variable n | .index n _ => do
        stray v
        let (d, ps) ← classify (.binary .add (.ident n) v)
        assignTo cx n (d, ps)
      | .unpack _ => pure ()
    -- #2804 P14: `(a, b) = (x, y)` binds each name to its component, all evaluated first. Any
    -- other unpacking gives every name the class of the whole value (#2804 P7, conservative).
    | .assign (.unpack ns) v => do
      stray v
      match v with
      | .tuple xs =>
        if xs.length = ns.length then
          let ds ← xs.mapM classify
          (ns.zip ds).forM fun (n, d) => assignTo cx n d
        else
          let d ← classify v
          ns.forM fun n => assignTo cx n d
      | _ =>
        let d ← classify v
        ns.forM fun n => assignTo cx n d
    | .ret v => do
      stray v
      if cx.isNone then modify fun s => {s with gone := Bool.true}
    | .invoke c args =>
      if c == `T.ld then do
        strayArgs args
        match args with
        | _ :: .pos (.ident n) :: _ => assignTo cx n (.var, [])
        -- #2804 P12: the F14 cell form `x[0]` of an alloc_var scalar `x` (the generated body).
        | _ :: .pos (.index n [.atIndex (.integer 0)]) :: _ => assignTo cx n (.var, [])
        | _ => pure ()
      else if c == `T.thread_return then do
        if cx.isNone then modify fun s => {s with gone := Bool.true}
      else strayArgs args
    | .branch c y n => do
      stray c
      let cx' := cx.under (← classify c)
      let s0 ← get
      walkLFuel fuel ℓ threads t cx' y
      let sy ← get
      set {sy with env := s0.env, given := s0.given, stored := s0.stored, declared := s0.declared, gone := s0.gone, jumped := s0.jumped}
      walkLFuel fuel ℓ threads t cx' n
      let sn ← get
      let stored := match decided ℓ threads t c with
        | some Bool.true => sy.stored
        | some Bool.false => sn.stored
        | none => sy.stored.filter sn.stored.contains
      set {sn with env := joinEnv sy.env sn.env, given := joinGiven sy.given sn.given, stored, declared := s0.declared, gone := sy.gone || sn.gone, jumped := sy.jumped || sn.jumped}
    | .loop bs _ args body => do
      let cx' := cx.under (← classifyArgs args)
      for b in bs do
        match cx' with
        | some ps => setDep b .uni ps
        | none => setDep b .var
      let s0 ← get
      modify fun s => {s with brk := none}
      loopFix (pure cx') (fun cx' => walkLFuel fuel ℓ threads t cx' body) loopFuel
      exitLoop s0
    | .whileLoop c body => do
      let vote := warpAnyArgs c
      if vote.isSome && Macro.anyNestedList (· matches .breakLoop) body then
        throw "break inside a warp_any loop"
      strayIf vote.isNone c
      let s0 ← get
      modify fun s => {s with brk := none}
      loopFix (whileHead t cx s0 vote c) (fun cx' => walkLFuel fuel ℓ threads t cx' body) loopFuel
      exitLoop s0
    | .continueLoop => do
      modify fun s => {s with cont := some (s.snap.join s.cont)}
      if cx.isNone then modify fun s => {s with jumped := Bool.true}
    | .breakLoop => do
      modify fun s => {s with brk := some (s.snap.join s.brk)}
      if cx.isNone then modify fun s => {s with jumped := Bool.true}
    | .kernel _ bs body => do
      for b in bs do setDep b .uni
      walkLFuel fuel ℓ threads t cx body
    | .role _ body => walkLFuel fuel ℓ threads t cx body
    | .annotate _ _ _ | .assertStatic _ _ => pure ()
termination_by structural fuel => fuel

def walkLFuel : Nat → Nat → List Nat → Nat → Ctx → List Statement → M Unit
  | 0, _, _, _, _, _ => pure ()
  | _ + 1, _, _, _, _, [] => pure ()
  | fuel + 1, ℓ, threads, t, cx, s :: ss => do
    walkSFuel fuel ℓ threads t cx s
    walkLFuel fuel ℓ threads t cx ss
termination_by structural fuel => fuel
end

def walkS (ℓ : Nat) (threads : List Nat) (t : Nat) (cx : Ctx) (s : Statement) : M Unit :=
  walkSFuel (stmtDepth s) ℓ threads t cx s

def walkL (ℓ : Nat) (threads : List Nat) (t : Nat) (cx : Ctx) (ss : List Statement) : M Unit :=
  walkLFuel (listDepth ss) ℓ threads t cx ss

/-! ## Per-thread lowering -/

/-- Not Python identifiers, so no source name collides with them. -/
def exchangeName : Name := .str .anonymous "#warp_exchange"
def occurrenceName : Name := .str .anonymous "#warp_occurrence"

def occurrence (i : Nat) : Value := .index occurrenceName [.atIndex (.integer i)]

/-- This thread's cell for the current occurrence of site `i`. -/
def received (i : Nat) : Value := .index exchangeName [.atIndex (.integer i), .atIndex (occurrence i)]

def advance (i : Nat) : Statement :=
  .assign (.index occurrenceName [.atIndex (.integer i)]) (.binary .add (occurrence i) (.integer 1))

def fresh : StateM Nat Nat := modifyGet fun i => (i, i + 1)

mutual
/-- Number the sites in source order and read each from the exchange cells. A whole-assignment
shuffle and a `while T.warp_any(…)` condition are sites; anything else is left to `WarpOps`. -/
def rewriteS : Statement → StateM Nat (List Statement)
  | s@(.assign p@(.variable _) (.call c _)) => do
    if WarpOps.isShuffle c || isReduce c then
      let i ← fresh
      return [.assign p (received i), advance i]
    else return [s]
  -- #2804 P14 & P4: a warp reduction or in-place F14 scalar cell shuffle into `x[0]`
  -- (K25 `DD:440`/`DD:442`, K26 `DD:682`/`DD:684`, K23 `DD:111`).
  | s@(.assign p@(.index n [.atIndex (.integer 0)]) (.call c args)) => do
    if isSelfCellShuffle n c args || isReduce c then
      let i ← fresh
      return [.assign p (received i), advance i]
    else return [s]
  | .whileLoop (.call `T.warp_any _) body => do
    let i ← fresh
    let b ← rewriteL body
    return [.whileLoop (.binary .ne (received i) (.integer 0)) (advance i :: b), advance i]
  | .branch c y n => do return [.branch c (← rewriteL y) (← rewriteL n)]
  | .loop bs it args body => do return [.loop bs it args (← rewriteL body)]
  | .whileLoop c body => do return [.whileLoop c (← rewriteL body)]
  | .kernel g bs body => do return [.kernel g bs (← rewriteL body)]
  | .role n body => do return [.role n (← rewriteL body)]
  | s => return [s]

def rewriteL : List Statement → StateM Nat (List Statement)
  | [] => return []
  | s :: ss => do return (← rewriteS s) ++ (← rewriteL ss)
end

def rewrite (body : List Statement) : List Statement × Nat := (rewriteL body).run 0

/-- The convergence and source-lane check at linear thread `t` of a block with extents
`threads`, with elected lane `ℓ` (DL-152). On success it returns the number of sites and the
launch premises `32 ∣ K ∧ 0 < K` (DL-159). -/
def check (ℓ : Nat) (threads : List Nat) (t : Nat) (body : List Statement) :
    Except String (Nat × List Value) := do
  let (_, s) ← (walkL ℓ threads t (some []) body).run {}
  if (rewrite body).2 != 0 then
    let [nx, 1, 1] := threads | throw "warp exchange needs a one-dimensional thread block"
    unless 0 < nx ∧ nx % 32 = 0 do throw "warp exchange needs whole warps"
  return ((rewrite body).2, s.premises)

/-- True when `(c, args)` parses as a `T.tvm_warp_shuffle` (`.idx`) call with a literal source lane,
whose source-lane check depends on `t % 32`. -/
def isLitIdxSite (c : Name) (args : List Argument) : Bool :=
  match kindOf c with
  | some .idx =>
    match parse c args with
    | .ok x => match x.kind, x.arg with | .idx, .integer _ => Bool.true | _, _ => Bool.false
    | .error _ => Bool.false
  | _ => Bool.false

mutual
/-- Syntactic sufficiency for `check` independence from thread index `t` and elected lane `ℓ`:
no branch condition mentions `T.shuffle_elect` or a warp shuffle, and no site is a literal-lane
`.idx` shuffle. -/
def threadIndepS : Statement → Bool
  | .assign (.variable _) (.call c args) => !isLitIdxSite c args
  | .assign (.index _ [.atIndex (.integer 0)]) (.call c args) => !isLitIdxSite c args
  | .branch c y n =>
    !mentions (fun k => k == `T.shuffle_elect || WarpOps.isShuffle k) c &&
      threadIndepL y && threadIndepL n
  | .loop _ _ _ body | .whileLoop _ body | .kernel _ _ body | .role _ body =>
    threadIndepL body
  | _ => Bool.true

def threadIndepL : List Statement → Bool
  | [] => Bool.true
  | s :: ss => threadIndepS s && threadIndepL ss
end

private theorem decided_indep {ℓ₁ ℓ₂ t₁ t₂ : Nat} {th₁ th₂ : List Nat} {c : Value}
    (h : mentions (fun k => k == `T.shuffle_elect || WarpOps.isShuffle k) c = Bool.false) :
    decided ℓ₁ th₁ t₁ c = decided ℓ₂ th₂ t₂ c := by
  simp [decided, h]

private theorem m_bind_indep {α β : Type} {a₁ a₂ : M α} {k₁ k₂ : α → M β} {s : St} {r : β × St}
    (ha : ∀ r₁, a₁ s = .ok r₁ → a₂ s = .ok r₁)
    (hk : ∀ x s₁, k₁ x s₁ = .ok r → k₂ x s₁ = .ok r)
    (h : (a₁ >>= k₁) s = .ok r) : (a₂ >>= k₂) s = .ok r := by
  simp only [bind, StateT.bind, Except.bind] at h ⊢
  cases h1 : a₁ s with
  | error e => simp [h1] at h
  | ok p => rw [h1] at h; rw [ha p h1]; exact hk p.1 p.2 h

private theorem checkStored_indep_of_ok {t₁ t₂ : Nat} :
    ∀ {ns : List Name} {s : St} {r : Unit × St},
      checkStored t₁ ns s = .ok r → checkStored t₂ ns s = .ok r
  | [], _, _, h => h
  | n :: ns, s, r, h => by
    unfold checkStored at h ⊢
    simp only [StateT.bind, get, MonadState.get, getThe, MonadStateOf.get, StateT.get,
      bind, Except.bind, pure, Except.pure] at h ⊢
    cases hc : s.stored.contains n
    · simp only [hc, throw, MonadExcept.throw, throwThe, MonadExceptOf.throw] at h
      cases h
    · simp only [hc, ↓reduceIte] at h ⊢
      exact checkStored_indep_of_ok h

private theorem parseShuffle_kind {k : Kind} {args : List Argument} {x : Site}
    (hp : parseShuffle k args = .ok x) : x.kind = k := by
  unfold parseShuffle at hp
  simp only [bind, Except.bind, pure, Except.pure, throw, MonadExcept.throw, throwThe,
    MonadExceptOf.throw] at hp
  cases hs5 : split5 args with
  | none => simp [hs5] at hp
  | some tup =>
    rcases tup with ⟨m, v, s, w, z⟩
    simp only [hs5] at hp
    cases hfm : fullMask m
    · simp [hfm] at hp
    · simp only [hfm, ↓reduceIte] at hp
      cases hwz : (match w, z with | .integer 32, .integer 32 => Bool.true | _, _ => Bool.false)
      · simp [hwz] at hp
      · simp only [hwz, ↓reduceIte] at hp
        cases hne : (k != .idx)
        · simp only [hne, Bool.false_eq_true, ↓reduceIte] at hp
          injection hp with hx; rw [← hx]
        · simp only [hne, ↓reduceIte] at hp
          cases hd : (match s with | .integer n => decide (n < 32) | _ => Bool.false)
          · simp [hd] at hp
          · simp only [hd, ↓reduceIte] at hp
            injection hp with hx; rw [← hx]

private theorem parse_kind_idx {c : Name} {args : List Argument} {x : Site}
    (hp : parse c args = .ok x) (hk : x.kind = .idx) : kindOf c = some .idx := by
  unfold parse at hp
  simp only [bind, Except.bind, pure, Except.pure, throw, MonadExcept.throw, throwThe,
    MonadExceptOf.throw] at hp
  cases hr : (isReduce c && c != `T.warp_reduce_sum)
  · simp only [hr, Bool.false_eq_true, ↓reduceIte] at hp
    cases hkc : kindOf c with
    | none => simp [hkc] at hp
    | some k =>
      simp only [hkc] at hp
      cases k with
      | idx => rfl
      | sum =>
        cases args with
        | cons a1 r1 =>
          cases r1 with
          | nil =>
            cases a1 with
            | pos _ => injection hp with hx; rw [← hx] at hk; cases hk
            | keyword kn _ =>
              by_cases hkn : kn = `value
              · subst hkn; simp at hp; rw [← hp] at hk; cases hk
              · simp [hkn] at hp
          | cons _ _ => simp at hp
        | nil => simp at hp
      | any =>
        cases args with
        | cons a1 r1 =>
          cases a1 with
          | keyword _ _ => simp at hp
          | pos _ =>
            cases r1 with
            | nil => injection hp with hx; rw [← hx] at hk; cases hk
            | cons a2 r2 =>
              cases r2 with
              | cons _ _ => simp at hp
              | nil =>
                cases a2 with
                | pos m =>
                  cases hfm : fullMask m
                  · simp [hfm] at hp
                  · simp [hfm] at hp; rw [← hp] at hk; cases hk
                | keyword kn m =>
                  by_cases hkn : kn = `mask
                  · subst hkn
                    cases hfm : fullMask m
                    · simp [hfm] at hp
                    · simp [hfm] at hp; rw [← hp] at hk; cases hk
                  · simp [hkn] at hp
        | nil => simp at hp
      | up => have h := parseShuffle_kind hp; rw [hk] at h; cases h
      | down => have h := parseShuffle_kind hp; rw [hk] at h; cases h
  · simp only [hr, ↓reduceIte] at hp; cases hp

private theorem parse_not_lit_idx {c : Name} {args : List Argument} {x : Site}
    (hno : isLitIdxSite c args = Bool.false)
    (hp : parse c args = .ok x) (hk : x.kind = .idx) (n : Nat) (ha : x.arg = .integer n) : False := by
  have hkc := parse_kind_idx hp hk
  simp only [isLitIdxSite, hkc, hp, hk, ha] at hno
  cases hno

private theorem stateT_lift_ok_bind {α β : Type} {x : α} {k : α → M β} {s : St} :
    StateT.bind (StateT.lift (Except.ok x)) k s = k x s := rfl

private theorem visit_indep_of_ok {t₁ t₂ : Nat} {cx : Ctx} {c : Name} {args : List Argument}
    {s : St} {r : (Dep × List Value) × St}
    (hno : isLitIdxSite c args = Bool.false)
    (hok : visit t₁ cx c args s = .ok r) :
    visit t₂ cx c args s = .ok r := by
  unfold visit at hok ⊢
  simp only [StateT.bind, get, MonadState.get, getThe, MonadStateOf.get, StateT.get,
    bind, Except.bind, pure, Except.pure] at hok ⊢
  cases hg : (s.gone || s.jumped)
  · simp only [hg, Bool.false_eq_true, ↓reduceIte] at hok ⊢
    cases cx with
    | none =>
      simp only [throw, MonadExcept.throw, throwThe, MonadExceptOf.throw] at hok
      cases hok
    | some ps =>
      cases hp : parse c args with
      | error e =>
        simp only [hp, liftM, monadLift, MonadLiftT.monadLift, MonadLift.monadLift] at hok
        cases hok
      | ok x =>
        simp only [hp, liftM, monadLift, MonadLiftT.monadLift, MonadLift.monadLift] at hok ⊢
        have hsrc : (match x.kind, x.arg with | .idx, .integer n => n % 32 == t₁ % 32 | _, _ => Bool.true) = Bool.true ∧
            (match x.kind, x.arg with | .idx, .integer n => n % 32 == t₂ % 32 | _, _ => Bool.true) = Bool.true := by
          cases hxk : x.kind with
          | idx =>
            cases hxa : x.arg with
            | integer n => exact False.elim (parse_not_lit_idx hno hp hxk n hxa)
            | _ => exact ⟨rfl, rfl⟩
          | _ => exact ⟨rfl, rfl⟩
        refine m_bind_indep (fun _ h0 => h0) (fun _ s0 h0 => ?_) hok
        rw [stateT_lift_ok_bind] at h0 ⊢
        refine m_bind_indep (fun _ h1 => h1) (fun _ s1 h1 => ?_) h0
        rw [hsrc.1] at h1
        rw [hsrc.2]
        simp only [↓reduceIte] at h1 ⊢
        refine m_bind_indep (fun _ ha => ha) (fun ns s2 h2 => ?_) h1
        exact m_bind_indep (fun _ hc => checkStored_indep_of_ok hc) (fun _ _ hk => hk) h2
  · simp only [hg, ↓reduceIte, throw, MonadExcept.throw, throwThe, MonadExceptOf.throw] at hok
    cases hok

private theorem loopFix_indep_of_ok {head₁ head₂ : M Ctx} {body₁ body₂ : Ctx → M Unit}
    (hhead : ∀ s r, head₁ s = .ok r → head₂ s = .ok r)
    (hbody : ∀ cx s r, body₁ cx s = .ok r → body₂ cx s = .ok r) :
    ∀ fuel s r, loopFix head₁ body₁ fuel s = .ok r → loopFix head₂ body₂ fuel s = .ok r
  | 0, _, _, h => by
    simp only [loopFix, throw, MonadExcept.throw, throwThe, MonadExceptOf.throw] at h
    cases h
  | fuel + 1, s, r, h => by
    unfold loopFix at h ⊢
    refine m_bind_indep (fun _ h0 => h0) (fun hSt s1 h1 => ?_) h
    refine m_bind_indep (fun r1 hh => hhead s1 r1 hh) (fun cx s2 h2 => ?_) h1
    refine m_bind_indep (fun _ h0 => h0) (fun _ s3 h3 => ?_) h2
    refine m_bind_indep (fun r3 hb => hbody cx s3 r3 hb) (fun _ s4 h4 => ?_) h3
    refine m_bind_indep (fun _ h0 => h0) (fun eSt s5 h5 => ?_) h4
    refine m_bind_indep (fun _ h0 => h0) (fun _ s6 h6 => ?_) h5
    dsimp only at h6 ⊢
    generalize hsame : sameHead hSt _ = sb at h6 ⊢
    cases sb
    · simp only [Bool.false_eq_true, ↓reduceIte] at h6 ⊢
      exact loopFix_indep_of_ok hhead hbody fuel s6 r h6
    · simp only [↓reduceIte] at h6 ⊢
      exact h6

private theorem whileHead_indep_of_ok {t₁ t₂ : Nat} {cx : Ctx} {s0 : St}
    {vote : Option (List Argument)} {c : Value} {s : St} {r : Ctx × St}
    (h : whileHead t₁ cx s0 vote c s = .ok r) :
    whileHead t₂ cx s0 vote c s = .ok r := by
  unfold whileHead at h ⊢
  cases vote with
  | none => exact h
  | some args =>
    refine m_bind_indep (fun _ h0 => h0) (fun _ _ h1 => ?_) h
    have hno : isLitIdxSite `T.warp_any args = Bool.false := rfl
    exact m_bind_indep (fun _ hv1 => visit_indep_of_ok hno hv1) (fun _ _ hk => hk) h1

private theorem exchangeCall_eq {v : Value} {c : Name} {args : List Argument}
    (he : exchangeCall v = some (c, args)) : v = .call c args := by
  cases v <;> simp [exchangeCall] at he
  rcases he with ⟨_, rfl, rfl⟩
  rfl

private theorem walkAssignVar_indep {t₁ t₂ : Nat} {cx : Ctx}
    {nm : Name} {v : Value} {st : St} {r : Unit × St}
    (hi : threadIndepS (.assign (.variable nm) v) = Bool.true)
    (h : walkAssignVar t₁ cx nm v st = .ok r) :
    walkAssignVar t₂ cx nm v st = .ok r := by
  unfold walkAssignVar at h ⊢
  cases he : exchangeCall v with
  | none => simp only [he] at h ⊢; exact h
  | some ca =>
    rcases ca with ⟨c, args⟩
    have hv := exchangeCall_eq he
    rw [hv] at hi
    simp only [threadIndepS, Bool.not_eq_true'] at hi
    simp only [he] at h ⊢
    cases hc : (c == `T.warp_any)
    · simp only [hc, Bool.false_eq_true, ↓reduceIte] at h ⊢
      refine m_bind_indep (fun _ h0 => h0) (fun _ _ h1 => ?_) h
      exact m_bind_indep (fun _ hv1 => visit_indep_of_ok hi hv1) (fun _ _ hk => hk) h1
    · simp only [hc, ↓reduceIte, bind, StateT.bind, throw, MonadExcept.throw, throwThe,
        MonadExceptOf.throw, Except.bind] at h
      cases h

private theorem cellExchangeSite_eq {n : Name} {cs : List Index} {v : Value} {c : Name} {args : List Argument}
    (h : cellExchangeSite? n cs v = some (c, args)) :
    cs = [.atIndex (.integer 0)] ∧ v = .call c args := by
  cases cs with
  | nil => simp [cellExchangeSite?] at h
  | cons i is =>
    cases is with
    | cons _ _ => simp [cellExchangeSite?] at h
    | nil =>
      cases i with
      | atIndex iv =>
        cases iv with
        | integer k =>
          cases k with
          | succ _ => simp [cellExchangeSite?] at h
          | zero =>
            cases v with
            | call c' args' =>
              simp only [cellExchangeSite?] at h
              cases hok : (isSelfCellShuffle n c' args' || isReduce c')
              · simp [hok] at h
              · simp only [hok, ↓reduceIte, Option.some.injEq, Prod.mk.injEq] at h
                rcases h with ⟨rfl, rfl⟩
                exact ⟨rfl, rfl⟩
            | _ => simp [cellExchangeSite?] at h
        | _ => simp [cellExchangeSite?] at h
      | _ => simp [cellExchangeSite?] at h

private theorem walkAssignIdx_indep {t₁ t₂ : Nat} {cx : Ctx}
    {nm : Name} {cs : List Index} {v : Value} {st : St} {r : Unit × St}
    (hi : threadIndepS (.assign (.index nm cs) v) = Bool.true)
    (h : walkAssignIdx t₁ cx nm cs v st = .ok r) :
    walkAssignIdx t₂ cx nm cs v st = .ok r := by
  unfold walkAssignIdx at h ⊢
  cases hrs : cellExchangeSite? nm cs v with
  | none => simp only [hrs] at h ⊢; exact h
  | some ca =>
    rcases ca with ⟨c, args⟩
    obtain ⟨rfl, rfl⟩ := cellExchangeSite_eq hrs
    simp only [threadIndepS, Bool.not_eq_true'] at hi
    simp only [hrs] at h ⊢
    exact m_bind_indep (fun _ hv1 => visit_indep_of_ok hi hv1) (fun _ _ hk => hk) h

private theorem walkSFuel_branch_indep {fuel ℓ₁ ℓ₂ t₁ t₂ : Nat} {th₁ th₂ : List Nat}
    {c : Value} {y no : List Statement} {cx : Ctx} {st : St} {r : Unit × St}
    (hm : mentions (fun k => k == `T.shuffle_elect || WarpOps.isShuffle k) c = Bool.false)
    (hy : ∀ cx' s' r', walkLFuel fuel ℓ₁ th₁ t₁ cx' y s' = .ok r' → walkLFuel fuel ℓ₂ th₂ t₂ cx' y s' = .ok r')
    (hn : ∀ cx' s' r', walkLFuel fuel ℓ₁ th₁ t₁ cx' no s' = .ok r' → walkLFuel fuel ℓ₂ th₂ t₂ cx' no s' = .ok r')
    (h : walkSFuel (fuel + 1) ℓ₁ th₁ t₁ cx (.branch c y no) st = .ok r) :
    walkSFuel (fuel + 1) ℓ₂ th₂ t₂ cx (.branch c y no) st = .ok r := by
  dsimp only [walkSFuel] at h ⊢
  refine m_bind_indep (fun _ h0 => h0) (fun _ _ h1 => ?_) h
  refine m_bind_indep (fun _ h0 => h0) (fun _ _ h2 => ?_) h1
  refine m_bind_indep (fun _ h0 => h0) (fun _ _ h3 => ?_) h2
  refine m_bind_indep (fun r3 hy0 => hy _ _ r3 hy0) (fun _ _ h4 => ?_) h3
  refine m_bind_indep (fun _ h0 => h0) (fun _ _ h5 => ?_) h4
  refine m_bind_indep (fun _ h0 => h0) (fun _ _ h6 => ?_) h5
  refine m_bind_indep (fun r6 hn0 => hn _ _ r6 hn0) (fun _ _ h7 => ?_) h6
  refine m_bind_indep (fun _ h0 => h0) (fun _ _ h8 => ?_) h7
  rw [decided_indep (ℓ₁ := ℓ₁) (ℓ₂ := ℓ₂) (th₁ := th₁) (th₂ := th₂) (t₁ := t₁) (t₂ := t₂) hm] at h8
  exact h8

private theorem walkSFuel_loop_indep {fuel ℓ₁ ℓ₂ t₁ t₂ : Nat} {th₁ th₂ : List Nat}
    {bs : List Name} {it : Name} {args : List Argument} {body : List Statement}
    {cx : Ctx} {st : St} {r : Unit × St}
    (hb : ∀ cx' s' r', walkLFuel fuel ℓ₁ th₁ t₁ cx' body s' = .ok r' → walkLFuel fuel ℓ₂ th₂ t₂ cx' body s' = .ok r')
    (h : walkSFuel (fuel + 1) ℓ₁ th₁ t₁ cx (.loop bs it args body) st = .ok r) :
    walkSFuel (fuel + 1) ℓ₂ th₂ t₂ cx (.loop bs it args body) st = .ok r := by
  dsimp only [walkSFuel] at h ⊢
  refine m_bind_indep (fun _ h0 => h0) (fun _ _ h1 => ?_) h
  refine m_bind_indep (fun _ h0 => h0) (fun _ _ h2 => ?_) h1
  refine m_bind_indep (fun _ h0 => h0) (fun _ _ h3 => ?_) h2
  refine m_bind_indep (fun _ h0 => h0) (fun _ _ h4 => ?_) h3
  refine m_bind_indep (fun r4 hfix => loopFix_indep_of_ok (fun _ _ h0 => h0)
      (fun cx' s' r' h0 => hb cx' s' r' h0) loopFuel _ r4 hfix)
    (fun _ _ h5 => h5) h4

private theorem walkSFuel_while_indep {fuel ℓ₁ ℓ₂ t₁ t₂ : Nat} {th₁ th₂ : List Nat}
    {c : Value} {body : List Statement} {cx : Ctx} {st : St} {r : Unit × St}
    (hb : ∀ cx' s' r', walkLFuel fuel ℓ₁ th₁ t₁ cx' body s' = .ok r' → walkLFuel fuel ℓ₂ th₂ t₂ cx' body s' = .ok r')
    (h : walkSFuel (fuel + 1) ℓ₁ th₁ t₁ cx (.whileLoop c body) st = .ok r) :
    walkSFuel (fuel + 1) ℓ₂ th₂ t₂ cx (.whileLoop c body) st = .ok r := by
  dsimp only [walkSFuel] at h ⊢
  generalize hvote : warpAnyArgs c = vote at h ⊢
  cases hv : (vote.isSome && Macro.anyNestedList (· matches .breakLoop) body)
  · simp only [hv, Bool.false_eq_true, ↓reduceIte] at h ⊢
    refine m_bind_indep (fun _ h0 => h0) (fun _ _ h0 => ?_) h
    refine m_bind_indep (fun _ h0 => h0) (fun _ _ h1 => ?_) h0
    refine m_bind_indep (fun _ h0 => h0) (fun s0 _ h2 => ?_) h1
    refine m_bind_indep (fun _ h0 => h0) (fun _ _ h3 => ?_) h2
    exact m_bind_indep (fun r3 hfix => loopFix_indep_of_ok
        (fun _ _ hh => whileHead_indep_of_ok hh)
        (fun cx' s' r' h0 => hb cx' s' r' h0) loopFuel _ r3 hfix)
      (fun _ _ h4 => h4) h3
  · simp only [hv, ↓reduceIte, bind, StateT.bind, throw, MonadExcept.throw, throwThe,
      MonadExceptOf.throw, Except.bind] at h
    cases h

private theorem walkFuel_indep_of_ok {ℓ₁ ℓ₂ t₁ t₂ : Nat} {th₁ th₂ : List Nat} :
    ∀ (fuel : Nat),
      (∀ (s : Statement) (cx : Ctx) (st : St) (r : Unit × St),
        threadIndepS s = Bool.true →
        walkSFuel fuel ℓ₁ th₁ t₁ cx s st = .ok r →
        walkSFuel fuel ℓ₂ th₂ t₂ cx s st = .ok r) ∧
      (∀ (ss : List Statement) (cx : Ctx) (st : St) (r : Unit × St),
        threadIndepL ss = Bool.true →
        walkLFuel fuel ℓ₁ th₁ t₁ cx ss st = .ok r →
        walkLFuel fuel ℓ₂ th₂ t₂ cx ss st = .ok r)
  | 0 => ⟨fun _ _ _ _ _ h => h, fun _ _ _ _ _ h => h⟩
  | fuel + 1 =>
    let ih := walkFuel_indep_of_ok fuel
    ⟨fun s cx st r hi h => by
      cases s with
      | assign p v =>
        cases p with
        | «variable» _ => exact walkAssignVar_indep hi h
        | index _ _ => exact walkAssignIdx_indep hi h
        | unpack _ => exact h
      | branch c y no =>
        simp only [threadIndepS, Bool.and_eq_true, Bool.not_eq_true'] at hi
        obtain ⟨⟨hm, hiy⟩, hin⟩ := hi
        exact walkSFuel_branch_indep hm
          (fun cx' s' r' h0 => ih.2 y cx' s' r' hiy h0)
          (fun cx' s' r' h0 => ih.2 no cx' s' r' hin h0) h
      | loop _ _ _ body =>
        simp only [threadIndepS] at hi
        exact walkSFuel_loop_indep (fun cx' s' r' h0 => ih.2 body cx' s' r' hi h0) h
      | whileLoop _ body =>
        simp only [threadIndepS] at hi
        exact walkSFuel_while_indep (fun cx' s' r' h0 => ih.2 body cx' s' r' hi h0) h
      | kernel _ _ body =>
        simp only [threadIndepS] at hi
        dsimp only [walkSFuel] at h ⊢
        exact m_bind_indep (fun _ h0 => h0) (fun _ _ h1 => ih.2 body cx _ r hi h1) h
      | role _ body =>
        simp only [threadIndepS] at hi
        exact ih.2 body cx st r hi h
      | annotate _ _ _ => exact h
      | update _ _ _ => exact h
      | invoke _ _ => exact h
      | ret _ => exact h
      | assertStatic _ _ => exact h
      | continueLoop => exact h
      | breakLoop => exact h,
     fun ss cx st r hi h => by
      cases ss with
      | nil => exact h
      | cons s ss' =>
        simp only [threadIndepL, Bool.and_eq_true] at hi
        dsimp only [walkLFuel] at h ⊢
        exact m_bind_indep (fun r1 hs => ih.1 s cx st r1 hi.1 hs)
          (fun _ s1 hss => ih.2 ss' cx s1 r hi.2 hss) h⟩

/-- UNSIGNED (#2804). When a body satisfies `threadIndepL`, a passing `WarpShuffle.check` holds
for every linear thread index `t₂` and elected lane `ℓ₂` with the same block extents. -/
theorem check_indep_of_ok {ℓ₁ ℓ₂ t₁ t₂ : Nat} {threads : List Nat} {body : List Statement}
    {r : Nat × List Value} (hi : threadIndepL body = Bool.true)
    (hok : check ℓ₁ threads t₁ body = .ok r) :
    check ℓ₂ threads t₂ body = .ok r := by
  simp only [check, walkL, StateT.run, bind, Except.bind] at hok ⊢
  cases hw : walkLFuel (listDepth body) ℓ₁ threads t₁ (some []) body {} with
  | error e => simp [hw] at hok
  | ok p =>
    rw [hw] at hok
    rw [(walkFuel_indep_of_ok (listDepth body)).2 body (some []) {} p hi hw]
    exact hok

/-- Check, then read the sites from the exchange cells, then lower `T.shuffle_elect` (F6).
Each occurrence counter starts at 0. A shuffle the reading does not cover is still refused by
`WarpOps` with the DL-153 message. -/
def lower (ℓ : Nat) (threads : List Nat) (t : Nat) (body : List Statement) :
    Except String (List Statement) := do
  let _ ← check ℓ threads t body
  let (b, n) := rewrite body
  let start := (List.range n).map fun i =>
    Statement.assign (.index occurrenceName [.atIndex (.integer i)]) (.integer 0)
  WarpOps.lowerL ℓ threads t (start ++ b)

/-! ## Thread launch -/

/-- The exchange cells of a thread: `[sites, bound]` values and `[sites]` counters, int32, in
the thread's local space. -/
def bindings (c : Cta) (t sites bound : Nat) : List (Name × Expr.Scalar) :=
  [(exchangeName, .region ⟨⟨.«local» c t, ⟨"#warp_exchange"⟩, 0⟩, Expr.denseAxes [sites, bound], .int, Bool.false⟩),
   (occurrenceName, .region ⟨⟨.«local» c t, ⟨"#warp_occurrence"⟩, 0⟩, Expr.denseAxes [sites], .int, Bool.false⟩)]

/-- DL-158. `cell t i k` is thread `t`'s exchange cell for occurrence `k` of site `i`, and
`operand t i k`/`arg t i k` are the operand and argument thread `t` has there. Every lane of a
warp receives the warp-level value. Linking `operand` and `arg` to a run is not proved. -/
def Faithful (kinds : List Kind) (cell operand arg : Nat → Nat → Nat → Int) : Prop :=
  ∀ w (l : Fin 32) i k (h : i < kinds.length), cell (32 * w + l) i k =
    receive kinds[i] (fun j => operand (32 * w + j) i k) (arg (32 * w + l) i k) l

/-- #2804 P14. The warp-uniform premise of a `T.warp_reduce_sum` site `i`: at every occurrence
`k`, every lane `l` of every warp `w` reads one value, the sum of the 32 lanes' operands. That the
32 lanes reach the site converged, as the full mask of `reduce.h:255` needs, is decided by `check`
(DL-159); that the cells hold this value is not proved of a run. -/
def SumUniform (cell operand : Nat → Nat → Nat → Int) (i : Nat) : Prop :=
  ∀ w (l : Fin 32) k,
    cell (32 * w + l) i k = ((List.finRange 32).map fun j => operand (32 * w + j) i k).sum

/-- #2804 P14. `Faithful` at a `warp_reduce_sum` site is its warp-uniform premise. -/
theorem faithful_sum {kinds : List Kind} {cell operand arg : Nat → Nat → Nat → Int} {i : Nat}
    (hf : Faithful kinds cell operand arg) (h : i < kinds.length) (hk : kinds[i] = .sum) :
    SumUniform cell operand i := by
  intro w l k
  rw [hf w l i k h, hk]
  rfl

/-- `WarpOps.threadLaunch` with warp exchanges read through the cells of `bindings`, `bound`
occurrences per site (DL-158). The agent programs are unchanged. -/
noncomputable def threadLaunch (ℓ bound : Nat) (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (body : List Statement) (signals : List Name)
    (floats : Option Expr.Floats := none) : Dist.Launch (Except String Cursor) :=
  { Scale.threadLaunch env σ threads body signals floats with
    start := fun actor => (threads actor).map fun a =>
      if actor = a.threadAgent then do
        let p ← a.initialCursor σ (← lower ℓ a.threads a.linearThreadIdx body) signals floats
        let xs := bindings a.cta a.linearThreadIdx (rewrite body).2 bound
        return {p with names := xs ++ p.names, fixed := xs.map (·.1) ++ p.fixed}
      else .error "TileScale thread identity mismatch" }

theorem threadLaunch_program (ℓ bound : Nat) (env : Dist.Launch Unit) (σ : DistState)
    (threads : Agent → Option ScaleArgs) (body : List Statement) (signals : List Name)
    (floats : Option Expr.Floats) :
    (threadLaunch ℓ bound env σ threads body signals floats).program =
      (Scale.threadLaunch env σ threads body signals floats).program := rfl

theorem threadLaunch_refused {ℓ bound : Nat} {env : Dist.Launch Unit} {σ : DistState}
    {threads : Agent → Option ScaleArgs} {body : List Statement} {signals : List Name}
    {floats : Option Expr.Floats} {a : ScaleArgs} {e : String} (h : threads a.threadAgent = some a)
    (hb : lower ℓ a.threads a.linearThreadIdx body = .error e) :
    (threadLaunch ℓ bound env σ threads body signals floats).start a.threadAgent = some (.error e) := by
  simp [threadLaunch, h, hb, bind, Except.bind]

/-! ## The generated launch (#2804 P12) -/

/-- Every occurrence an int32 counter `#warp_occurrence[i]` numbers. -/
def occurrenceBound : Nat := 2 ^ 31

/-- #2804 P12. The generated launch has no launch premise: a site whose convergence rests on
`32 ∣ K ∧ 0 < K` for a non-literal `K` (DL-159) is refused. -/
def premiseRefusal : String := "warp exchange needs a launch premise 32 ∣ K ∧ 0 < K the generated launch does not state"

/-- #2804 P12 (DL-158, DL-159). The start of a thread of the generated launch
(`Unroll.threadLaunchLib`). A body with no exchange site starts at `initialCursor` as before.
Otherwise `check` runs and must return no launch premise (`premiseRefusal`), each site reads this thread's exchange cells (`rewrite`), the counters
start at 0, and the cells of `bindings` are bound, as in `threadLaunch`. `T.shuffle_elect` is not
lowered here: it evaluates on `Expr.eval` (#2804 P4). A shuffle that is not a site is kept, and
`Expr.eval` refuses it ("unsupported scalar expression"). Since #2804 P14 a
`T.warp_reduce_sum(v)` assigned whole to a name or to the F14 cell `x[0]` is a site of kind `sum`
(`SumUniform`); in any other position it is refused by `check` (`reduceShapeRefusal`) when the
body has a site, and by `Expr.eval` otherwise. -/
def generatedStart (a : ScaleArgs) (σ : DistState) (body : List Statement) (signals : List Name)
    (floats : Option Expr.Floats := none) : Except String Cursor := do
  let body ← ThreadReturn.elim body []
  if (rewrite body).2 = 0 then a.initialCursor σ body signals floats else do
    let f ← a.toExecFrame σ floats
    -- With `#elect_lane` unbound every `T.shuffle_elect` fails on `Expr.eval`, so `ℓ = 0` decides no reached arm.
    let ℓ := match f.names.lookup Expr.electLaneName with
      | some (.integer i) => i.toNat
      | _ => 0
    let (_, ps) ← check ℓ a.threads a.linearThreadIdx body
    unless ps.isEmpty do throw premiseRefusal
    let (b, n) := rewrite body
    let start := (List.range n).map fun i =>
      Statement.assign (.index occurrenceName [.atIndex (.integer i)]) (.integer 0)
    let p ← a.initialCursor σ (start ++ b) signals floats
    let xs := bindings a.cta a.linearThreadIdx n occurrenceBound
    return {p with names := xs ++ p.names, fixed := xs.map (·.1) ++ p.fixed}

/-- A body with no `T.thread_return()` and no exchange site starts as before. -/
theorem generatedStart_none {a : ScaleArgs} {σ : DistState} {body : List Statement}
    {signals : List Name} {floats : Option Expr.Floats}
    (hr : ThreadReturn.hasReturn body = Bool.false) (h : (rewrite body).2 = 0) :
    generatedStart a σ body signals floats = a.initialCursor σ body signals floats := by
  simp [generatedStart, ThreadReturn.elim_of_not_hasReturn body [] hr, h, bind, Except.bind]

/-- A body with an eliminated body `b` and no exchange site starts at `b`. -/
theorem generatedStart_elim_none {a : ScaleArgs} {σ : DistState} {body b : List Statement}
    {signals : List Name} {floats : Option Expr.Floats}
    (he : ThreadReturn.elim body [] = .ok b) (h : (rewrite b).2 = 0) :
    generatedStart a σ body signals floats = a.initialCursor σ b signals floats := by
  simp [generatedStart, he, h, bind, Except.bind]

/-- The exchange cells are in the thread's own local space. -/
theorem bindings_scoped (c : Cta) (g t sites bound : Nat) :
    Expr.Scoped (.thread c g t) (bindings c t sites bound) := by
  intro n r hm
  simp only [bindings, List.mem_cons, Prod.mk.injEq, Expr.Scalar.region.injEq, List.mem_nil_iff,
    or_false] at hm
  rw [ViewName.visible_iff_accessible]
  rcases hm with ⟨-, rfl⟩ | ⟨-, rfl⟩ <;> simp [Accessible]

end WarpShuffle
end VeriTile.TileLang.Scale
