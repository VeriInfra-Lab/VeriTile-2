/- S8.2 (#72). Executable event cuts of documents/dist/LitmusTable.md.
See LitmusResults.md for the cuts, projections, coverage and limits. -/
import VeriTile.Dist.Explore.Reduce
import VeriTile.Dist.HB
import VeriTile.Dist.ScopeCheck
import VeriTile.Dist.Meta.PrintTrustAssumptions
import VeriTile.Meta.StatementAudit

namespace VeriTile.Tests.Dist.Litmus
open VeriTile.Dist VeriTile.Dist.Explore
open VeriTile.Triton (MemCell)

abbrev PC := Nat × Nat
abbrev Op := Agent → PC → Next PC

def nat (v : MemCell) := (v.readAs .nat).getD 999

def issue (e : Event) (d : Nat → AccessValue := fun _ => .noValue)
    (tail : List Event := []) : Op := fun a pc =>
  .emitGroup ⟨a,e,d pc.2⟩ (tail.map fun t => ⟨a,t,.noValue⟩) fun vs =>
    (pc.1 + 1, match vs with | some v :: _ => nat v | _ => pc.2)

def put (p : Addr) (n : Nat) (m : Mode := .plain) :=
  issue (.access .store p m) fun _ => .store (.of .nat n)

def save (p : Addr) (f : Nat → Nat := id) :=
  issue (.access .store p .plain) fun v => .store (.of .nat (f v))

def load (p : Addr) (m : Mode := .plain) := issue (.access .load p m)
def poll (p : Addr) (m : Mode) (cmp : Cmp := .eq) (n := 1) := issue (.wait (.word p) cmp n m)
def signal (p : Addr) (m : Mode) (op : SignalOp := .set) := issue (.bump ⟨.word p,op,1,m⟩)

structure Cut where
  scripts : List (Agent × List Op)
  observe : List Addr
  rosters : List (Counter × List Agent) := []
  reach : ShmemReach := .ownRank
  initial : List (Addr × Nat) := []
  extra : Trace → List Nat := fun _ => []

def writes : CellWrites where
  put := DistState.putCell
  read_same := DistState.cell_putCell
  read_other s _ _ v h := DistState.cell_putCell_ne s h v
  local_frame s p v a := by
    unfold DistState.SameLocal DistState.view
    cases a <;> rfl
  commute s _ _ u v h := DistState.putCell_commute s h u v

def launch (t : Cut) : Launch PC where
  program a := {
    segment := fun _ => ⟨a, some, fun _ => ∅, fun _ => ∅⟩
    next := fun pc _ => match ((t.scripts.lookup a).getD [])[pc.1]? with
      | some e => e a pc
      | none => .finish }
  start a := if a ∈ t.scripts.map Prod.fst then some (0,0) else none
  symm _ := true
  reach := t.reach
  gridRank _ := 1
  abstractInitial _ := 0
  roster c := t.rosters.lookup c
  cells := writes

def explorer (t : Cut) : Explorable (launch t) where
  agents := t.scripts.map Prod.fst
  starts a h := by
    by_contra ne
    simp [launch, ne] at h
  footprint _ _ _ := []
  footprint_iff _ _ _ _ := by simp [launch]

/-! Executable specialization of HB. Every segment is empty. Each barrier
has one round, each counted non-barrier has only adds (b05 or a delivery
count), and no PE barrier shares a cut with a transfer. -/

structure Node where
  index : Nat
  occurrence : Occurrence
  ae : Agent × Event

def events (h : History) := h.zipIdx.filterMap fun (x,i) =>
  x.event?.map fun e => Node.mk i x e

def atomicFor (a b : Agent) (m n : Mode) : Bool :=
  haveI : Decidable (Mode.AtomicFor a b m n) := by
    cases m <;> cases n <;> simp only [Mode.AtomicFor] <;> infer_instance
  decide (Mode.AtomicFor a b m n)

def roundOne (t : Cut) (h : List Node) (x y : Node) (c : Counter) (m : Mode) : Bool :=
  match t.rosters.lookup c, y.ae.2 with
  | some members, .wait _ .ge n _ =>
    let bumps := (h.filter fun z => z.index < y.index &&
      z.ae.2.bump?.any (·.counter == c))
    let arrival := Event.bump ⟨c,.add,1,m⟩
    n == members.length && members.contains y.ae.1 && decide members.Nodup &&
      x.ae.2 == arrival && bumps.all (fun z => z.ae.2 == arrival) &&
      decide ((bumps.map (·.ae.1)).Perm members)
  | _, _ => false

def sync (t : Cut) (h : List Node) (p : Addr) (x y : Node) : Bool := Id.run do
  unless scopeConsistent t.reach [⟨p,x.ae,y.ae⟩] do return false
  let some (c,m) := x.ae.2.releaseOf? | return false
  match c with
  | .phase .. | .rendezvous .. => return roundOne t h x y c m
  | _ =>
    -- In these cuts no payload aliases a signal. Word stores and SET
    -- end a release sequence. A shmem ADD continues only the count.
    let between := h.filter fun z => x.index < z.index && z.index < y.index &&
      z.ae.2.releaseOf?.any (·.1 == c)
    let adds := fun (z : Node) => z.ae.2.bump?.any (fun b => b.op == .add && b.mode != .plain)
    let counts := match y.ae.2 with
      | .wait _ .ge .. | .wait _ .eq .. | .wait _ .gt .. => adds x && between.all adds
      | _ => false
    return counts || between.all fun z => match z.ae.2 with
      | .access .update _ (.atomic ..) | .bump ⟨_,.add,_,.atomic ..⟩ => true
      | _ => false

def quietEdge (t : Cut) (h : List Node) (p : Addr) (x y : Node) : Bool :=
  match x.occurrence with
  | .delivered a transfer _ =>
    transfer.dst.contains p && transfer.completion.any (fun b =>
      b.counter == .delivered a && b.op == .add) &&
    (t.reach == .global || p.space == .global y.ae.1.rankOf) &&
    h.any fun q => x.index < q.index && q.index < y.index &&
      q.ae.1.rankOf == a.rankOf && q.occurrence.program?.isSome &&
      sync {t with reach := .global} h p x q &&
      h.any fun r => q.index < r.index && r.index < y.index &&
        r.occurrence.program? == q.occurrence.program? && sync t h p r y
  | _ => false

def direct (t : Cut) (h : List Node) (p : Addr) (x y : Node) : Bool :=
  (x.occurrence.program?.isSome && x.occurrence.program? == y.occurrence.program?) ||
  (match y.occurrence with | .delivered _ _ i => x.index == i | _ => false) ||
  sync t h p x y || quietEdge t h p x y

def ordered (t : Cut) (h : List Node) (p : Addr) (x y : Node) : Bool := Id.run do
  let mut reached := [x]
  for z in h do
    if z.index > x.index && z.index ≤ y.index && reached.any (direct t h p · z) then
      if z.index == y.index then return true
      reached := z :: reached
  return false

/-- Report the ranks observing races separately (b13). -/
def races (t : Cut) (h : List Node) : List Nat :=
  ((h.filter fun y => h.any fun x => x.index < y.index &&
    x.ae.2.accesses.any fun (k,p,m) => y.ae.2.accesses.any fun (l,q,n) =>
      p == q && (k.writes || l.writes) && !atomicFor x.ae.1 y.ae.1 m n &&
      !ordered t h p x y).map (·.ae.1.rankOf)).eraseDups.mergeSort

structure Result where
  values : List Nat
  laterRanks : List Nat
  deriving Repr, DecidableEq

def init (t : Cut) : DistState :=
  let s := t.initial.foldl (fun state (p,n) => DistState.putCell state p (.of .nat n))
    (DistState.single default)
  s

def schedules (t : Cut) :=
  leaves (explorer t) true 48 ((launch t).initial (init t))

/-- Every cut meets the hypotheses of explore_reduce_complete for
final-state observations. The history checks below are additional tests. -/
theorem reduction (t : Cut) : ReduceSound (launch t) where
  canonical _ _ _ := rfl
  footprints a _ := by
    change Segment.FootprintSound ⟨a, some, fun _ => ∅, fun _ => ∅⟩
    constructor
    · intro s t run; cases run; intro _ _; rfl
    · intro s t run; cases run
      exact ⟨⟨s.view a, (s.setView_view a).symm⟩, fun _ _ _ => rfl⟩
    · intro s t _ same
      refine ⟨rfl, rfl, ?_⟩; intro z run; cases run
      exact ⟨t, rfl, fun _ h => h.elim, same⟩
  localNext _ _ _ _ _ _ := rfl

#axiomsClean reduction
#print_trust_assumptions reduction

def run (t : Cut) : Nat × List Result := Id.run do
  let outputs := schedules t
  let mut results := []
  for (_, final, status) in outputs do
    unless status == .complete do return (0, [])
    let vs := t.observe.map fun p => nat (final.mem.cell p)
    let r : Result := ⟨vs ++ t.extra final.trace, races t (events final.history)⟩
    if !results.contains r then results := r :: results
  return (outputs.length, results)

/-! Event cuts. Scalar inputs are distinct from initial zero and across
lanes. Wait success, old RMW values and outputs come from the machine. -/

def block (r : Nat) (i := 0) : Cta := ⟨r,[i]⟩
def lane (r : Nat) (i := 0) (tid := 0) : Agent := .thread (block r i) (tid / 32) (tid % 32)
def cta (r : Nat) := Agent.cta (block r)
def data (r : Nat) (i := 0) : Addr := ⟨.global r,"data",i⟩
def flag (r : Nat) (i := 0) : Addr := ⟨.global r,"flag",i⟩
def out (r : Nat) (i := 0) : Addr := ⟨.global r,"out",i⟩
def rel := Mode.atomic .sys .release
def acq := Mode.atomic .sys .acquire
def shRel := Mode.shmem .release
def shAcq := Mode.shmem .acquire
def sf := issue (.fence shRel)
def pe := Counter.rendezvous 0
def phase (r : Nat) := Counter.phase (block r) 0
def arrive (c : Counter) (m : Mode := .atomic .cta .release) := issue (.bump ⟨c,.add,1,m⟩)
def leave (c : Counter) (m : Mode := .atomic .cta .acquire) (n := 2) := issue (.wait c .ge n m)
def readOut (p : Addr) (r : Nat) := [load p,save (out r)]

def message (r : Nat) (src dst : Scope) (cmp := Cmp.eq) : Cut where
  scripts := [(lane 0, [put (data r) 42,put (flag r) 1 (.atomic src .release)]),
    (lane r (1-r), [poll (flag r) (.atomic dst .acquire) cmp] ++ readOut (data r) r)]
  initial := [(data r,0),(flag r,0)]
  observe := [out r]

def counter : Cut :=
  let runOne := fun i => (ctaAt i, [
    issue (.access .update (flag 0) (.atomic .gpu .release))
      (fun _ => .update (fun old => .of .nat (nat old + 1))),
    save (out 0 i),
    fun a pc => if pc.2 == 1 then signal (flag 0 1) (.atomic .gpu .release) .set a pc else .finish])
  { scripts := [runOne 0,runOne 1]
    initial := [(flag 0,0),(flag 0 1,0)]
    observe := [out 0 0,out 0 1,flag 0,flag 0 1]
    extra := fun tr => [tr.countP fun (_,e) => e.bump?.any (·.counter == .word (flag 0 1))] }
where ctaAt i := Agent.cta (block 0 i)

def cas (p : Addr) (n : Nat) (m : Mode) :=
  issue (.wait (.word p) .eq n m) (fun _ => .noValue) [.bump ⟨.word p,.set,1-n,m⟩]
def exchange (r peer : Nat) := [cas (flag peer r) 0 rel, cas (flag r peer) 1 acq]
def handshake : Cut :=
  let side := fun r peer =>
    (lane r, [put (data peer) (42+r)] ++ exchange r peer ++ readOut (data r) r)
  { scripts := [side 0 1,side 1 0]
    initial := [(flag 1 0,0),(flag 0 1,0),(data 0,0),(data 1,0)]
    observe := [out 0,out 1] }

def tile (mirror : Bool) (i : Nat) : Cut :=
  let send := lane 0 0 i
  let publish := lane 0 0 32
  let receiver := lane 1 0 32
  let copy := lane 1 0 i
  let first := phase 0
  let second := phase 1
  let notify := if mirror then [put (flag 1) 1 rel] else [sf,signal (flag 1) rel]
  let consume := readOut (data 1 i) 1
  let dest := if mirror then
      [(receiver,[poll (flag 1) acq .ge,arrive second,leave second]),
       (copy,[arrive second,leave second] ++ consume)]
    else [(cta 1,[poll (flag 1) acq] ++ consume)]
  { scripts := [(send,[load (data 0 i),save (data 1 i),arrive first,leave first]),
      (publish,[arrive first,leave first] ++ notify)] ++ dest
    rosters := [(first,[send,publish])] ++ (if mirror then [(second,[receiver,copy])] else [])
    initial := [(flag 1,0),(data 1 i,0),(data 0 i,42+i)]
    observe := [out 1] }

def nc : Cut where
  scripts := [(lane 0,[put (data 1) 42]),(lane 1,readOut (data 1) 1)]
  initial := [(data 1,0)]
  observe := [out 1]

def fences : Cut :=
  let f := issue (.fence .plain)
  let relaxed := Mode.atomic .gpu .relaxed
  { scripts := [(lane 0,[put (data 0) 42, f, put (flag 0) 1 relaxed]),
      (lane 0 1,[poll (flag 0) relaxed .ne 0,f] ++ readOut (data 0) 0)]
    initial := [(data 0,0),(flag 0,0)]
    observe := [out 0] }

def notify (scope : Scope) (early := false) : Cut :=
  let wait := Event.wait (.word (flag 1)) .eq 1 (.atomic scope .acquire)
  let use := if early then
      [load (data 1), fun a pc => .emitGroup ⟨a,wait,.noValue⟩ [] fun _ => (pc.1+1,pc.2),
        save (out 1)]
    else [issue wait] ++ readOut (data 1) 1
  { scripts := [(cta 0,[put (data 1) 42,signal (flag 1) rel]),(cta 1,use)]
    initial := [(flag 1,0),(data 1,0)]
    observe := [out 1] }

def twoAdds : Cut where
  scripts := [(lane 1,[signal (flag 0) shRel .add]), (lane 2,[signal (flag 0) shRel .add]),
    (lane 0,[poll (flag 0) shAcq .ge 2,save (out 0)])]
  initial := [(flag 0,0)]
  observe := [out 0,flag 0]

def host (r : Nat) (m : Mode) : Cut where
  scripts := [(.rank r,[signal (flag 1) .plain]),
    (cta r,[put (data 1) 42]),(lane 1,[poll (flag 1) m] ++ readOut (data 1) 1)]
  initial := [(flag 1,0),(data 1,0)]
  observe := [out 1]

def peerWaits : Cut :=
  let wait := fun r => (lane 0 0 r,
    [poll (flag 0 r) shAcq,arrive (phase 0),leave (phase 0)] ++
    (if r == 1 then [put (out 0) 1] else []))
  { scripts := [(lane 1,[signal (flag 0 1) shRel]), (lane 2,[signal (flag 0 2) shRel]),
      wait 1,wait 2]
    rosters := [(phase 0,[lane 0 0 1,lane 0 0 2])]
    initial := [(flag 0 1,0),(flag 0 2,0)]
    observe := [out 0]
    extra := fun tr =>
      let before := tr.takeWhile (fun (_,e) => e != .access .store (out 0) .plain)
      [before.countP fun (_,e) => match e with | .wait (.word _) .. => true | _ => false] }

def noAcquire : Cut where
  scripts := [(lane 0,[put (data 1) 42,arrive pe rel,leave pe .plain]),
    (lane 1,[arrive pe rel,leave pe .plain] ++ readOut (data 1) 1)]
  rosters := [(pe,[lane 0,lane 1])]
  initial := [(data 1,0)]
  observe := [out 1]

def volatileRead (m : Mode) : Cut where
  scripts := [(lane 0,[put (flag 1) (2^32-8) (.atomic .sys .relaxed)]),
    (lane 1,[poll (flag 1) acq .ne 0,load (flag 1) m,save (out 1) (fun v => 2^32-1-v)])]
  initial := [(flag 1,0)]
  observe := [out 1]

def barrier (reach : ShmemReach) : Cut :=
  let syncAll := [arrive pe shRel,leave pe shAcq 3]
  { scripts := [(cta 0,[put (data 1) 42] ++ syncAll),
      (cta 1,syncAll ++ readOut (data 1) 1),(cta 2,syncAll ++ readOut (data 1) 2)]
    rosters := [(pe,[cta 0,cta 1,cta 2])]
    initial := [(data 1,0)]
    observe := [out 1,out 2]
    reach := reach }

def transfer (s d : Addr) (nbi : Bool) (completion : Bump) :=
  issue (.initiate ⟨[s],[d],nbi,some completion⟩)
def count (r : Nat) : Bump := ⟨.delivered (cta r),.add,1,shRel⟩
def publish : Bump := ⟨.word (flag 1),.set,1,shRel⟩
def quiet := issue (.wait (.delivered (cta 0)) .ge 1 shAcq)

def receive (send : List Op) (m := shAcq) (r := 1) (reach := ShmemReach.ownRank) : Cut where
  scripts := [(cta 0,send),(cta r,[poll (flag r) m] ++ readOut (data 1) r)]
  initial := [(flag r,0),(data 0,42),(data 1,0),(data 0 1,43),(data 1 1,0)]
  observe := [out r]
  reach := reach

def onePut (m := shAcq) := receive [transfer (data 0) (data 1) false publish] m
def twoPuts (fenced : Bool) := receive ([transfer (data 0) (data 1) false (count 0)] ++
  (if fenced then [sf] else []) ++ [transfer (data 0 1) (data 1 1) false publish])
def sendThen (between : List Op) (r := 1) (nbi := true) :=
  [transfer (data 0) (data 1) nbi (count 0)] ++ between ++ [signal (flag r) shRel]

def get : Cut where
  scripts := [(cta 0,[transfer (data 1) (data 0) true (count 0),quiet] ++ readOut (data 0) 0)]
  initial := [(data 1,42),(data 0,0)]
  observe := [out 0]

def tma : Cut :=
  let c := Counter.delivered (cta 0)
  receive [transfer (data 0) (data 1) true ⟨c,.add,1,.plain⟩,
    issue (.wait c .ge 1 .plain),put (flag 1) 1 rel] acq

def joinBlock (r : Nat) := [arrive (phase r),leave (phase r) (.atomic .cta .acquire) 1]

def relay (reach : ShmemReach) : Cut where
  scripts := [(cta 0,sendThen [quiet]),
    (cta 1,[poll (flag 1) shAcq] ++ exchange 1 2 ++ joinBlock 1),
    (cta 2,exchange 2 1 ++ joinBlock 2 ++ [transfer (data 1) (out 2) false (count 2)])]
  rosters := [(phase 1,[cta 1]),(phase 2,[cta 2])]
  initial := [(flag 1,0),(flag 2 1,0),(flag 1 2,0),(data 0,42),(data 1,0)]
  observe := [out 2]
  reach := reach


/-! Pin both the positive leaf count (a stuck path or cutoff sets it to
zero) and the entire deduplicated set of (raw observations, later ranks
in races). No dependence on depth-first traversal order. -/

def check (t : Cut) (n : Nat) (expected : List Result) : Bool :=
  let (size, actual) := run t
  size == n && decide (actual.Perm expected)

-- LIT-a01
#guard check (message 0 .gpu .gpu) 1 [⟨[42],[]⟩]
-- LIT-a02
#guard check (message 0 .cta .gpu) 1 [⟨[42],[0]⟩]
-- LIT-a03
#guard check (message 1 .sys .sys) 1 [⟨[42],[]⟩]
-- LIT-a04
#guard check (message 1 .gpu .gpu) 1 [⟨[42],[1]⟩]
-- LIT-a05
#guard check (counter) 8 [⟨[1, 0, 2, 1, 1],[]⟩, ⟨[0, 1, 2, 1, 1],[]⟩]
-- LIT-a06
#guard check (handshake) 120 [⟨[43, 42],[]⟩]
-- LIT-a07
#guard check (message 1 .sys .sys .ge) 1 [⟨[42],[]⟩]
-- LIT-a08
#guard (List.range 32).all fun i => check (tile true i) 1376 [⟨[42+i],[]⟩]
-- LIT-a09
#guard check (nc) 3 [⟨[0],[0]⟩, ⟨[42],[1]⟩]
-- LIT-a10
#guard check (fences) 1 [⟨[42],[0]⟩]
-- LIT-b01
#guard check (notify .sys) 1 [⟨[42],[]⟩]
-- LIT-b02
#guard check (notify .gpu) 1 [⟨[42],[1]⟩]
-- LIT-b03
#guard (List.range 32).all fun i => check (tile false i) 24 [⟨[42+i],[]⟩]
-- LIT-b04 early
#guard check (notify .sys true) 3 [⟨[0],[0]⟩, ⟨[42],[1]⟩]
-- LIT-b05
#guard check (twoAdds) 2 [⟨[2, 2],[]⟩]
-- LIT-b06
#guard check (receive (sendThen [quiet] 1 false) .plain) 1 [⟨[42],[1]⟩]
-- LIT-b07
#guard check (onePut (.atomic .gpu .acquire)) 1 [⟨[42],[1]⟩]
-- LIT-b08
#guard check (host 0 (.atomic .gpu .acquire)) 5 [⟨[0],[0, 1]⟩, ⟨[42],[1]⟩]
-- LIT-b09
#guard check (host 1 acq) 5 [⟨[0],[1]⟩, ⟨[42],[1]⟩]
-- LIT-b10
#guard check (peerWaits) 60 [⟨[1, 2],[]⟩]
-- LIT-b11
#guard check (noAcquire) 12 [⟨[42],[1]⟩]
-- LIT-b12 pinned
#guard check (volatileRead .plain) 1 [⟨[7],[1]⟩]
-- LIT-b12 port
#guard check (volatileRead (.atomic .gpu .relaxed)) 1 [⟨[7],[1]⟩]
-- LIT-b12 repair
#guard check (volatileRead (.atomic .sys .relaxed)) 1 [⟨[7],[]⟩]
-- LIT-b13 ownRank
#guard check (barrier .ownRank) 1680 [⟨[42, 42],[2]⟩]
-- LIT-b13 global
#guard check (barrier .global) 1680 [⟨[42, 42],[]⟩]
-- LIT-c01
#guard check (onePut) 1 [⟨[42],[]⟩]
-- LIT-c02
#guard check (twoPuts false) 4 [⟨[42],[1]⟩]
-- LIT-c03
#guard check (twoPuts true) 3 [⟨[42],[1]⟩]
-- LIT-c04
#guard check (receive (sendThen [])) 3 [⟨[42],[1]⟩]
-- LIT-c05
#guard check (receive (sendThen [sf])) 4 [⟨[42],[1]⟩]
-- LIT-c06
#guard check (receive (sendThen [quiet])) 1 [⟨[42],[]⟩]
-- LIT-c07
#guard check (get) 1 [⟨[42],[]⟩]
-- LIT-c08 ownRank
#guard check (receive (sendThen [quiet] 2) shAcq 2 .ownRank) 1 [⟨[42],[2]⟩]
-- LIT-c08 global
#guard check (receive (sendThen [quiet] 2) shAcq 2 .global) 1 [⟨[42],[]⟩]
-- LIT-c09
#guard check (tma) 1 [⟨[42],[1]⟩]
-- LIT-c10 ownRank
#guard check (relay .ownRank) 392 [⟨[42],[]⟩]
-- LIT-c10 global
#guard check (relay .global) 392 [⟨[42],[]⟩]

-- Negative controls on the two barrier legs. With the roster removed,
-- the counters still let the waits fire but there is no RoundEdge.
#guard check {tile true 0 with rosters := [(phase 0,[lane 0,lane 0 0 32])]}
  1376 [⟨[42],[1]⟩]
#guard check {tile false 0 with rosters := []} 24 [⟨[42],[1]⟩]

/-! The #57 handoff. Concrete event histories of one element in the
two-lane projection. Empty launch segments are elided. First match each
trace against an actual complete leaf, then prove HB on its event history. -/

def writer := lane 0
def other := lane 0 0 32
def waiter := lane 1 0 32
def reader := lane 1

def issued (a : Agent) (e : Event) (v := AccessValue.noValue) : Occurrence :=
  .issued a ⟨a,e,v⟩
def enter (a : Agent) (r : Nat) :=
  issued a (.bump ⟨phase r,.add,1,.atomic .cta .release⟩)
def exitRound (a : Agent) (r : Nat) :=
  issued a (.wait (phase r) .ge 2 (.atomic .cta .acquire))

def joined : History :=
  [issued writer (.access .load (data 0) .plain),
   issued writer (.access .store (data 1) .plain) (.store (.of .nat 42)),
   enter writer 0, enter other 0, exitRound writer 0, exitRound other 0]

def hB03 : History := joined ++ [
  issued other (.fence shRel),
  issued other (.bump ⟨.word (flag 1),.set,1,rel⟩),
  issued (cta 1) (.wait (.word (flag 1)) .eq 1 acq),
  issued (cta 1) (.access .load (data 1) .plain),
  issued (cta 1) (.access .store (out 1) .plain) (.store (.of .nat 42))]

def hA08 : History := joined ++ [
  issued other (.access .store (flag 1) rel) (.store (.of .nat 1)),
  issued waiter (.wait (.word (flag 1)) .ge 1 acq),
  enter waiter 1, enter reader 1, exitRound waiter 1, exitRound reader 1,
  issued reader (.access .load (data 1) .plain),
  issued reader (.access .store (out 1) .plain) (.store (.of .nat 42))]

def seen (t : Cut) (h : History) : Bool :=
  (schedules t).any fun (_,final,status) =>
    status == .complete && final.trace == h.filterMap Occurrence.event?

#guard seen (tile false 0) hB03
#guard seen (tile true 0) hA08

private theorem po {l : Launch PC} {h : History} {i j : Nat} {p : Addr}
    (a : Agent) (lo : i < j)
    (first : (h[i]? >>= Occurrence.program?) = some a)
    (second : (h[j]? >>= Occurrence.program?) = some a) : HB l h p i j := by
  obtain ⟨x,hx,ex⟩ := Option.bind_eq_some_iff.mp first
  obtain ⟨y,hy,ey⟩ := Option.bind_eq_some_iff.mp second
  exact .single ⟨x,y,hx,hy,lo,.inl ⟨a,ex,ey⟩⟩

private theorem pair {l : Launch PC} {h : History} {i j : Nat} {p : Addr}
    (a b : Agent × Event) (atA : (h[i]? >>= Occurrence.event?) = some a)
    (atB : (h[j]? >>= Occurrence.event?) = some b)
    (adjacent : j = i+1)
    (release : a.2.releaseOf? = some (.word (flag 1),rel))
    (ok : scopeConsistent l.reach [⟨p,a,b⟩] = true) : HB l h p i j := by
  have e := scopeConsistent_sound l.reach [⟨p,a,b⟩] ok ⟨p,a,b⟩ (by simp)
  exact SyncEdge.hb_of_readsFrom e atA atB release
    ⟨by omega,by intro k x lo hi; omega, by simp [Counter.IsBarrier]⟩

private theorem beforePublish (mirror : Bool) (suffix : History) :
    HB (launch (tile mirror 0)) (joined ++ suffix) (data 1) 1 5 := by
  refine .trans (po (j := 2) writer (by decide) rfl rfl) ?_
  refine .single ⟨_,_,rfl,rfl,by decide,.inr (.inl ?_)⟩
  refine ⟨phase 0,writer,other,.atomic .cta .release,.atomic .cta .acquire,
    [writer,other],1,trivial,rfl,by decide,by decide,by decide,rfl,
    by decide,by decide,rfl,rfl,?_,?_,?_⟩
  · intro x hx ae hae bump hb hc
    simp [joined] at hx
    rcases hx with rfl | rfl | rfl | rfl | rfl <;>
      simp [issued,enter,exitRound,Occurrence.event?] at hae <;> subst hae <;>
      simp [Event.bump?] at hb <;> subst hb <;> simp
  · simp [joined,issued,enter,exitRound,Occurrence.event?,Event.bump?,writer,other,lane]
  · simp [Mode.Pairs,Scope.covers,MemOrder.releases,MemOrder.acquires,writer,other,lane,
      Agent.cta?]

private theorem afterWait : HB (launch (tile true 0)) hA08 (data 1) 8 11 := by
  refine .single ⟨_,_,rfl,rfl,by decide,.inr (.inl ?_)⟩
  refine ⟨phase 1,waiter,reader,.atomic .cta .release,.atomic .cta .acquire,
    [waiter,reader],1,trivial,rfl,by decide,by decide,by decide,rfl,
    by decide,by decide,rfl,rfl,?_,?_,?_⟩
  · intro x hx ae hae bump hb hc
    simp [hA08,joined] at hx
    rcases hx with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
      simp [issued,enter,exitRound,Occurrence.event?] at hae <;> subst hae <;>
      simp [Event.bump?] at hb <;> subst hb <;> simp [phase,block] at hc ⊢
  · simp [hA08,joined,issued,enter,exitRound,Occurrence.event?,Event.bump?,phase,block,
      waiter,reader,lane]
  · simp [Mode.Pairs,Scope.covers,MemOrder.releases,MemOrder.acquires,waiter,reader,lane,
      Agent.cta?]

/-- The LIT-b03 issuing lane is distinct from the writer. The fence
itself contributes no cross-program HB edge. -/
theorem b03_chain : HB (launch (tile false 0)) hB03 (data 1) 1 9 := by
  refine .trans (beforePublish false _) (.trans (po (j := 7) other (by decide) rfl rfl)
    (.trans ?_ (po (i := 8) (cta 1) (by decide) rfl rfl)))
  exact pair (other,.bump ⟨.word (flag 1),.set,1,rel⟩) (cta 1,.wait (.word (flag 1)) .eq 1 acq)
    rfl rfl rfl rfl (by decide)

/-- LIT-a08 also changes lanes at the receiver, requiring its own RoundEdge. -/
theorem a08_chain : HB (launch (tile true 0)) hA08 (data 1) 1 12 := by
  refine .trans (beforePublish true _) (.trans (po (j := 6) other (by decide) rfl rfl)
    (.trans ?_ (.trans (po (i := 7) waiter (by decide) rfl rfl)
      (.trans afterWait (po reader (by decide) rfl rfl)))))
  exact pair (other,.access .store (flag 1) rel) (waiter,.wait (.word (flag 1)) .ge 1 acq)
    rfl rfl rfl rfl (by decide)

#axiomsClean b03_chain
#axiomsClean a08_chain
#print_trust_assumptions b03_chain
#print_trust_assumptions a08_chain

end VeriTile.Tests.Dist.Litmus
