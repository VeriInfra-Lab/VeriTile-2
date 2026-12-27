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
lane `s`, only lane `s` is a source, so at K25 `DD:440` the read is the elected lane's
(`T.shuffle_elect(32)` under DL-152 with `ℓ = s`), not a read before its first store. -/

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

/-- The pinned argument lists: `(mask, var, lane, width, warp_size)` and `(value, mask=-1)`. -/
def parse (c : Name) (args : List Argument) : Except String Site := do
  if isReduce c && c != `T.warp_reduce_sum then throw reduceKindRefusal
  let some k := kindOf c | throw "not a warp exchange"
  match k, args with
  | .sum, [.pos v] | .sum, [.keyword `value v] => return ⟨.sum, v, .integer 0⟩
  | .sum, _ => throw reduceArgsRefusal
  | .any, [.pos v] => return ⟨.any, v, .integer 0⟩
  | .any, [.pos v, .pos m] | .any, [.pos v, .keyword `mask m] =>
    unless fullMask m do throw maskRefusal
    return ⟨.any, v, .integer 0⟩
  | .any, _ => throw "warp_any takes a value and a mask"
  | k, [.pos m, .pos v, .pos s, .pos w, .pos z] =>
    unless fullMask m do throw maskRefusal
    unless w == .integer 32 && z == .integer 32 do throw "warp shuffle needs width and warp size 32"
    if k != .idx then
      unless (match s with | .integer n => decide (n < 32) | _ => Bool.false) do throw deltaRefusal
    return ⟨k, v, s⟩
  | _, _ => throw "warp shuffle takes mask, value, lane, width and warp size"

/-! ## Convergence and source-lane check -/

/-- How a value varies over the lanes of a warp. `thr k` is `t % k` of the linear thread index
`t` (`t` itself for `none`). -/
inductive Dep where
  | uni
  | thr (k : Option Value)
  | var
  deriving BEq

def Dep.join : Dep → Dep → Dep
  | .uni, d | d, .uni => d
  | .thr a, .thr b => if a == b then .thr a else .var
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
  modify fun s => {s with pending := s.pending ++ ps.filter (!s.pending.contains ·)}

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
  | (.uni, ps) => cx.map fun qs => (qs ++ ps).eraseDups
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
  match WarpOps.lowerV ℓ threads t c with
  | .ok (.boolean b) => some b
  | .ok (.binary .and _ (.boolean Bool.false)) => some Bool.false
  | _ => none

/-- One site at thread `t`: converged control, a pinned argument list, and source-lane stores.
The premises of the context become launch premises. -/
def visit (t : Nat) (cx : Ctx) (c : Name) (args : List Argument) : M (Dep × List Value) := do
  let s ← get
  if s.gone || s.jumped then throw exitRefusal
  let some ps := cx | throw divergentRefusal
  let x ← parse c args
  modify fun s => {s with premises := s.premises ++ ps.filter (!s.premises.contains ·)}
  -- Lane `t % 32` is a source unless the site is a broadcast from another literal lane.
  let source := match x.kind, x.arg with
    | .idx, .integer n => n % 32 == t % 32
    | _, _ => Bool.true
  if source then
    for n in ← operandScalars x.operand do
      unless (← get).stored.contains n do
        throw s!"warp exchange source lane {t % 32} reads {n} before its first store"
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
    | some qs => setDep n d (qs ++ ps).eraseDups
    | none => setDep n .var
    modify fun s => if s.declared.contains n && !s.stored.contains n then
      {s with stored := n :: s.stored} else s

def joinEnv (a b : List (Name × Dep)) : List (Name × Dep) :=
  ((a.map (·.1)) ++ (b.map (·.1))).eraseDups.map fun n =>
    (n, ((a.lookup n).getD .uni).join ((b.lookup n).getD .uni))

def joinGiven (a b : List (Name × List Value)) : List (Name × List Value) :=
  ((a.map (·.1)) ++ (b.map (·.1))).eraseDups.map fun n =>
    (n, (((a.lookup n).getD []) ++ ((b.lookup n).getD [])).eraseDups)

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
    x.all y.contains && y.all x.contains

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

mutual
def walkS (ℓ : Nat) (threads : List Nat) (t : Nat) (cx : Ctx) : Statement → M Unit
  | .assign (.variable n) v => do
    if let some (c, args) := exchangeCall v then
      if c == `T.warp_any then throw voteRefusal
      assignTo cx n (← visit t cx c args)
    else
      stray v
      match v with
      | .call `T.alloc_var args => do
        setDep n .uni
        let init := args.any fun | .keyword `init _ => Bool.true | _ => Bool.false
        modify fun s => {s with declared := n :: s.declared.filter (· != n)}
        modify fun s => {s with stored := if init then n :: s.stored else s.stored.filter (· != n)}
      | _ => assignTo cx n (← classify v)
  -- #2804 P14: `x[0] = T.warp_reduce_sum(v)`, the F14 cell form of an alloc_var scalar `x`.
  | .assign (.index n [.atIndex (.integer 0)]) v@(.call c args) => do
    if isReduce c then
      assignTo cx n (← visit t cx c args)
    else
      stray v
      assignTo cx n (← classify (.binary .add (.ident n) v))
  | .assign (.index n _) v | .update (.variable n) _ v | .update (.index n _) _ v => do
    stray v
    let (d, ps) ← classify (.binary .add (.ident n) v)
    assignTo cx n (d, ps)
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
  | .invoke `T.ld args => do
    strayArgs args
    match args with
    | _ :: .pos (.ident n) :: _ => assignTo cx n (.var, [])
    -- #2804 P12: the F14 cell form `x[0]` of an alloc_var scalar `x` (the generated body).
    | _ :: .pos (.index n [.atIndex (.integer 0)]) :: _ => assignTo cx n (.var, [])
    | _ => pure ()
  | .invoke `T.thread_return _ => do if cx.isNone then modify fun s => {s with gone := Bool.true}
  | .invoke _ args => strayArgs args
  | .branch c y n => do
    stray c
    let cx' := cx.under (← classify c)
    let s0 ← get
    walkL ℓ threads t cx' y
    let sy ← get
    set {sy with env := s0.env, given := s0.given, stored := s0.stored, declared := s0.declared, gone := s0.gone, jumped := s0.jumped}
    walkL ℓ threads t cx' n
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
    loopFix (pure cx') (fun cx' => walkL ℓ threads t cx' body) loopFuel
    exitLoop s0
  | .whileLoop c body => do
    let vote := match exchangeCall c with
      | some (`T.warp_any, args) => some args
      | _ => none
    if vote.isSome && Macro.anyNestedList (· matches .breakLoop) body then
      throw "break inside a warp_any loop"
    if vote.isNone then stray c
    let s0 ← get
    let head : M Ctx := match vote with
      | some args => do
        -- Lanes that took a `continue` rejoin at the vote (`__any_sync`); a returned lane does not.
        modify fun s => {s with jumped := s0.jumped}
        let _ ← visit t cx `T.warp_any args
        pure cx
      | none => do return cx.under (← classify c)
    modify fun s => {s with brk := none}
    loopFix head (fun cx' => walkL ℓ threads t cx' body) loopFuel
    exitLoop s0
  | .continueLoop => do
    modify fun s => {s with cont := some (s.snap.join s.cont)}
    if cx.isNone then modify fun s => {s with jumped := Bool.true}
  | .breakLoop => do
    modify fun s => {s with brk := some (s.snap.join s.brk)}
    if cx.isNone then modify fun s => {s with jumped := Bool.true}
  | .kernel _ bs body => do
    for b in bs do setDep b .uni
    walkL ℓ threads t cx body
  | .role _ body => walkL ℓ threads t cx body
  | _ => pure ()

def walkL (ℓ : Nat) (threads : List Nat) (t : Nat) (cx : Ctx) : List Statement → M Unit
  | [] => pure ()
  | s :: ss => do walkS ℓ threads t cx s; walkL ℓ threads t cx ss
end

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
  -- #2804 P14: a warp reduction into the F14 cell `x[0]`.
  | s@(.assign p@(.index _ [.atIndex (.integer 0)]) (.call c _)) => do
    if isReduce c then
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
