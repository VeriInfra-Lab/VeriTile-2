/- C-I2.2 (#141). A schedule as a readable interleaving, for counterexamples (E.2).

`interleaving` replays a schedule through the explorer's `moves` (`Exhaustive.lean`) and
prints one numbered line per move: the agent, the kind of move (a segment with its
footprint, a group with each event and its cells, or the delivery of a pending transfer),
and the cells it touches. A choice that is not a move at that point ends the trace with a
line that says so. Printing only; nothing here is proved. -/
import VeriTile.Dist.Explore.Exhaustive

namespace VeriTile.Dist.Explore
open VeriTile.Dist

variable {P : Type} {l : Launch P}

def spaceLabel : Space → String
  | .global r => s!"rank{r}"
  | .shared c => s!"r{c.rank}.cta{c.pid}.shared"
  | .fragment c => s!"r{c.rank}.cta{c.pid}.fragment"
  | .local c t => s!"r{c.rank}.cta{c.pid}.t{t}.local"
  | .barrier c => s!"r{c.rank}.cta{c.pid}.barrier"
  | .tmem c => s!"r{c.rank}.cta{c.pid}.tmem"

def addrLabel (p : Addr) : String := s!"{p.region.name}[{p.offset}]@{spaceLabel p.space}"

def addrsLabel (ps : List Addr) : String := "[" ++ ", ".intercalate (ps.map addrLabel) ++ "]"

def counterLabel : Counter → String
  | .word p => addrLabel p
  | .phase c id => s!"phase{id}@r{c.rank}.cta{c.pid}"
  | .rendezvous id => s!"rendezvous{id}"
  | .delivered a => s!"delivered({agentLabel a})"

def modeLabel : Mode → String
  | .plain => "plain"
  | .atomic sc o => s!"atomic {scopeLabel sc} {orderLabel o}"
  | .shmem o => s!"shmem {orderLabel o}"
where
  scopeLabel : Scope → String
    | .cta => "cta" | .gpu => "gpu" | .sys => "sys"
  orderLabel : MemOrder → String
    | .relaxed => "relaxed" | .acquire => "acquire" | .release => "release" | .acqRel => "acq_rel"

def cmpLabel : Cmp → String
  | .eq => "==" | .ne => "!=" | .ge => ">=" | .le => "<=" | .gt => ">" | .lt => "<"

def bumpLabel (b : Bump) : String :=
  s!"{counterLabel b.counter} {match b.op with | .set => "=" | .add => "+="} {b.amount} ({modeLabel b.mode})"

def transferLabel (t : Transfer) : String :=
  s!"{addrsLabel t.src} -> {addrsLabel t.dst}{if t.nbi then " nbi" else ""}" ++
    match t.completion with
    | some b => s!", then {bumpLabel b}"
    | none => ", no completion"

def eventLabel : Event → String
  | .access k p m =>
    s!"{match k with | .load => "load" | .store => "store" | .update => "update"} {addrLabel p} ({modeLabel m})"
  | .fence m => s!"fence ({modeLabel m})"
  | .bump b => s!"bump {bumpLabel b}"
  | .wait c cmp n m => s!"wait {counterLabel c} {cmpLabel cmp} {n} ({modeLabel m})"
  | .initiate t => s!"initiate {transferLabel t}"
  | .complete t => s!"complete {transferLabel t}"

/-- What choice `c` does from `s`: who moves, the kind of move, and the cells. -/
def moveLabel (X : Explorable l) (s : Config P) : Choice → String
  | .agent a =>
    match s.pc a with
    | some (.ready pc) => s!"{agentLabel a} segment {addrsLabel (X.footprint a pc s.mem)}"
    | some (.waiting h t _) =>
      s!"{agentLabel a} group: " ++ "; ".intercalate ((h :: t).map fun x =>
        (if x.actor = a then "" else agentLabel x.actor ++ " ") ++ eventLabel x.event)
    | none => s!"{agentLabel a} has finished"
  | .delivery n =>
    match s.pending.find? (·.start == n) with
    | some o => s!"{agentLabel o.owner} delivery{n}: {transferLabel o.transfer}"
    | none => s!"delivery{n}: no such pending transfer"

def sameChoice : Choice → Choice → Bool
  | .agent a, .agent b => a == b
  | .delivery m, .delivery n => m == n
  | _, _ => false

/-- One numbered line per move of `cs` from `s`, numbering from `i`. -/
def interleavingFrom (X : Explorable l) : Nat → Config P → Schedule → List String
  | _, _, [] => []
  | i, s, c :: cs =>
    let line := s!"{i}. {moveLabel X s c}"
    match (X.moves s).find? (sameChoice ·.1 c) with
    | some ct => line :: interleavingFrom X (i + 1) ct.2 cs
    | none => [line ++ " (not a move here; trace ends)"]

/-- The schedule `cs` from the initial state `σ`, one line per move. -/
def interleaving (X : Explorable l) (σ : DistState) (cs : Schedule) : String :=
  "\n".intercalate (interleavingFrom X 1 (l.initial σ) cs)

end VeriTile.Dist.Explore
