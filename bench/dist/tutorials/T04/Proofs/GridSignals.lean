import bench.dist.tutorials.T04.Proofs.RoutedLaunch
import bench.dist.tutorials.T04.Proofs.IssuerQuiet
import VeriTile.Staging.Dist.TritonDistProgram

namespace VeriTile.Bench.T04.GridSignals
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
noncomputable section

/-- Instantiate the quoted b1 body with the grid geometry used for the signal
projection. The quiet and its target are retained in the source program. -/
def repaired (c : Bool) (W : Nat) : IssuerQuiet.Program :=
  (if c then IssuerQuiet.all_to_all_combine_b1 else IssuerQuiet.all_to_all_dispatch_b1)
    "send" "src" "dst" "ss" "sd" "splits_src" "splits_dst" "flag" "sum" "recv"
    (if c then 1 else 0) 0 128 W 128 4 (W*1) 16 128

theorem b1_source (c : Bool) (W : Nat) :
    (repaired c W).withoutQuiet = RoutedLaunch.kernel c W 1 4 128 16 128 ∧
    (repaired c W).putsBeforeQuiet = (if c then 1 else 2) := by
  cases c <;> exact ⟨rfl,rfl⟩

private def addressCode (xs : List Stmt) := xs.filter fun st => match st with
  | .assign _ [] name _ => name = "pid" ∨ name = "signal_ptr"
  | _ => Bool.false

/-- From the compiled BF16 body, retain PID and signal-pointer calculation
and the last two complete sites, including their argument code and election. -/
private def tailBody (c : Bool) (W : Nat) : Body :=
  let b := (repaired c W).withoutQuiet
  let initial := match b.nodes.head? with | some (.code xs) => addressCode xs | _ => []
  {b with nodes := .code initial :: b.nodes.drop (if c then 6 else 8)}

private def entry {W} (s p : Fin W) (bank count : Nat) : BlockState :=
  let σ : BlockState := {(default : BlockState) with
    pids := fun k => if k=0 then p.val else 0
    numPids := fun k => if k=0 then W else 1}
  ((σ.setReg "rank" .int [] (Tile.scalar s.val)).setReg "act_pos" .int [] (Tile.scalar bank)).setReg "call_count" .int [] (Tile.scalar count)

private def args {W} (s p : Fin W) : LaunchArgs :=
  {Repaired.args (Repaired.sample Bool.false Bool.false Bool.true) with agent := RoutedLaunch.actor s p, numRanks := W}

/-- Visit the source SET and resume its empty reply to obtain the same CTA's EQ.
The data staging, payload/header, quiet and exit phase are omitted by this projection. -/
def pair (c : Bool) {W} (s p : Fin W) (bank count : Nat) : Option (Emission × Emission) := do
  let a := args s p
  let cut ← (tailBody c W).start.prepare a (entry s p bank count)
  let (set_,k) ← cut.next
  let host ← (k.resume set_ [none]).prepare a cut.evaluated.state
  let (eq,_) ← host.next
  return (set_.head.emission a.agent,eq.head.emission a.agent)

private def codeAt (n : Nat) (b : Body) := match b.nodes[n]? with
  | some (.code ss) => ss
  | _ => []

/-- Interpret the seven scalar assignments for the two elected calls. The
result reports each flag pointer, both count arguments and the remote rank. -/
def operands (c : Bool) {W} (s p : Fin W) (bank count : Nat) :
    Option ((RegionName × Nat) × Int × Nat × (RegionName × Nat) × Int) := do
  let b := tailBody c W
  let σ ← stepStmts (codeAt 0 b ++ codeAt 1 b ++ codeAt 3 b) (entry s p bank count)
  let pub := if c then "__triton_dist_site4_arg" else "__triton_dist_site5_arg"
  let eq := if c then "__triton_dist_site5_arg" else "__triton_dist_site6_arg"
  let address (name : String) := (σ.regs .ptr [] (name ++ "0")).map (·.data PUnit.unit)
  let value (name : String) := (σ.regs .int [] (name ++ "1")).map (·.data PUnit.unit)
  let target ← σ.regs .nat [] (pub ++ "2")
  return (← address pub, ← value pub, target.data PUnit.unit, ← address eq, ← value eq)

open private stepPrefixCode stepPrefixStmt from VeriTile.Dist.Frontend.TritonDist.Segments

set_option maxRecDepth 10000 in
set_option maxHeartbeats 3500000 in
/-- The selected scalar address computation for every CTA from both repaired
BF16 bodies. Rank and PID enter different words and both calls take call_count. -/
theorem grid_operands (c : Bool) {W} (s p : Fin W) (bank count : Nat) :
    operands c s p bank count =
      some ((("flag" : RegionName),bank*W+s.val),(count : Int),p.val,(("flag" : RegionName),bank*W+p.val),(count : Int)) := by
  cases c <;> unfold operands
  all_goals
    dsimp only
    simp only [← stepPrefixCode_eq]
    conv in (_ ++ codeAt 3 _) => change [_,_,_,_,_,_,_]
    simp only [stepPrefixCode,stepPrefixStmt,evalOp]
    change some ((("flag" : RegionName), 0 + ((bank : Int)*W+s.val).toNat + 0), (count : Int), p.val,
      (("flag" : RegionName),0 + ((bank : Int)*W+p.val).toNat), (count : Int)) = _
    have offset (j : Nat) : ((bank : Int)*W+j).toNat = bank*W+j := by
      rw [← Nat.cast_mul,← Nat.cast_add]
      rfl
    simp only [Nat.zero_add,Nat.add_zero,offset]

def word {W} (bank : Nat) (s p : Fin W) : Addr := ⟨.global p.val,"flag",bank*W + s.val⟩
def elected {W} (s p : Fin W) := Agent.thread ⟨s.val,[p.val]⟩ 0 0
def notify {W} (bank count : Nat) (s p : Fin W) : Emission :=
  ⟨elected s p,.bump ⟨.word (word bank s p),.set,count,.shmem .release⟩,.noValue⟩
def waitFor {W} (bank count : Nat) (s p : Fin W) : Emission :=
  ⟨elected s p,.wait (.word (word bank p s)) .eq count (.shmem .acquire),.noValue⟩

open private operandName from VeriTile.Dist.Frontend.TritonDist.Segments
open private remoteWord from VeriTile.Dist.Frontend.TritonDist.Shmem

private def typed (p : Addr) : Option Frontend.SignalRegion.Reading :=
  if p.region = ("flag" : RegionName) then some (.nvshmem Bool.true) else none

/-- Bind a quoted call's register names to the values computed by its scalar slice. -/
private def context {W} (s p : Fin W) (reg : String) (addr : RegionName × Nat) (value : Int) (peer : Nat) : Shmem.Context where
  issuer := elected s p
  peCount := W
  symmetric := (· = ("flag" : RegionName))
  signalRegion := typed
  evalNat tok := do
    guard ((← operandName tok) = reg ++ "2")
    return peer
  evalSignalWord tok := do
    guard ((← operandName tok) = reg ++ "0")
    return ⟨.global s.val,addr.1,addr.2⟩
  evalSignalValue := some fun tok => do
    guard ((← operandName tok) = reg ++ "1")
    return (← Frontend.SignalRegion.nvOperand value).toNat
  evalByteRange := fun _ _ => none
  collectiveReady := fun _ => Bool.true

private def callAt (n : Option Node) : Option Shmem.Call := do
  let some (.site site) := n | none
  let .shmemThreadZero call := site.call | none
  return call

private def lowerCall (ctx : Shmem.Context) (n : Option Node) : Option Emission := do
  let .event e ← (← callAt n).lower ctx | none
  return ⟨ctx.issuer,e,.noValue⟩

/-- The signed signal-op and signal-wait entries of the repaired BF16 quotation,
with the scalar evaluator supplying their peer, pointer and count registers. -/
def lowered (c : Bool) {W} (s p : Fin W) (bank count : Nat) : Option (Emission × Emission) := do
  let (a,n,peer,b,k) ← operands c s p bank count
  let tail := tailBody c W
  let pub := if c then "__triton_dist_site4_arg" else "__triton_dist_site5_arg"
  let eq := if c then "__triton_dist_site5_arg" else "__triton_dist_site6_arg"
  return (← lowerCall (context s p pub a n peer) tail.nodes[2]?,
          ← lowerCall (context s p eq b k peer) tail.nodes[4]?)

private theorem operand_count (n : Nat) (bound : n < 2^64) :
    (Frontend.SignalRegion.nvOperand n).map BitVec.toNat = some n := by
  change n < 18446744073709551616 at bound
  simp [Frontend.SignalRegion.nvOperand,bound,Nat.mod_eq_of_lt bound]

private theorem lower_set {W} (s p : Fin W) (bank count : Nat) (n : Option Node) (r : String)
    (a b c : Lean.Syntax) (quote_ : callAt n = some (.signalOp a b c .set))
    (aw : operandName a = some (r ++ "0")) (bv : operandName b = some (r ++ "1"))
    (cp : operandName c = some (r ++ "2")) (bound : count < 2^64) :
    lowerCall (context s p r ("flag",bank*W+s.val) count p.val) n = some (notify bank count s p) := by
  obtain ⟨bits,got,num⟩ := Option.map_eq_some_iff.mp (operand_count count bound)
  simp [lowerCall,quote_,Shmem.Call.lower,context,aw,bv,cp,p.isLt,remoteWord,elected,
    Agent.rankOf,symmAt,typed,got,num,notify,word]

private theorem lower_eq {W} (s p : Fin W) (bank count : Nat) (n : Option Node) (r : String)
    (a b : Lean.Syntax) (quote_ : callAt n = some (.signalWait a b .eq))
    (aw : operandName a = some (r ++ "0")) (bv : operandName b = some (r ++ "1"))
    (bound : count < 2^64) :
    lowerCall (context s p r ("flag",bank*W+p.val) count p.val) n = some (waitFor bank count s p) := by
  obtain ⟨bits,got,num⟩ := Option.map_eq_some_iff.mp (operand_count count bound)
  simp [lowerCall,quote_,Shmem.Call.lower,context,aw,bv,remoteWord,elected,Agent.rankOf,
    symmAt,typed,got,num,waitFor,word]

set_option maxRecDepth 10000 in
set_option maxHeartbeats 3500000 in
/-- At every route on every nonempty grid, the repaired source SET writes the
peer's sender-indexed word. The same CTA's EQ reads its own peer-indexed word. -/
theorem grid_pair (c : Bool) {W} (s p : Fin W) (bank count : Nat) (bound : count < 2^64) :
    lowered c s p bank count = some (notify bank count s p,waitFor bank count s p) := by
  unfold lowered
  rw [grid_operands]
  cases c <;> simp only [bind,Option.bind_some,pure]
  all_goals
    rw [lower_set s p bank count _ _ _ _ _ rfl rfl rfl rfl bound,
        lower_eq s p bank count _ _ _ _ rfl rfl rfl bound]
    rfl

/-- A physical signal word determines the bank, sender and receiver. In
particular the diagonal grid routes have their own words. -/
theorem word_eq {W} {b k : Nat} {s p x y : Fin W} :
    word b s p = word k x y ↔ b = k ∧ s = x ∧ p = y := by
  constructor
  · intro eq
    have route := congrArg Addr.offset eq
    change b*W+s.val = k*W+x.val at route
    have pos : 0<W := Nat.zero_lt_of_lt s.isLt
    have decode (n : Nat) (i : Fin W) : (n*W+i.val)/W = n := by
      rw [Nat.mul_comm n W,Nat.mul_add_div pos,Nat.div_eq_of_lt i.isLt,Nat.add_zero]
    have bank : b = k := by rw [←decode b s,route,decode]
    subst k
    have same : s = x := Fin.ext (Nat.add_left_cancel route)
    have rank := congrArg Addr.space eq
    exact ⟨rfl,same,Fin.ext (Space.global.inj rank)⟩
  · rintro ⟨rfl,rfl,rfl⟩; rfl

/-- The signed event rule admits a wait on the current machine word. -/
def canWait {P} (l : Launch P) (s : Machine) (e : Emission) :=
  ∃ m os reply, Fire l s e m os reply

private theorem wait_iff {P W} (l : Launch P) (m : Machine) (b n : Nat) (s p : Fin W) :
    canWait l m (waitFor b n p s) ↔ (m.mem.cell (word b s p)).readAs .nat = some n := by
  constructor
  · rintro ⟨_,_,_,f⟩
    cases f with | wait _ _ _ _ _ old at_ enabled =>
      change old = n at enabled; subst old; exact at_
  · intro read
    exact ⟨_,_,_,Fire.wait _ _ _ _ _ n read rfl⟩

open private bumpMem from VeriTile.Dist.Exec

/-- If the observed slot starts different from this round's count, after
one signed SET from any grid route its reciprocal EQ can fire exactly when
the bank, sender, receiver and count all match. -/
theorem after_set_iff {P W} (l : Launch P) (m : Machine)
    (b k n v : Nat) (s p x y : Fin W)
    (fresh : (m.mem.cell (word b s p)).readAs .nat ≠ some n)
    {out os ret} (set_ : Fire l m (notify k v x y) out os ret) :
    canWait l {m with mem := out} (waitFor b n p s) ↔ b = k ∧ s = x ∧ p = y ∧ n = v := by
  cases set_ with | bump _ _ old _ =>
    rw [wait_iff]
    change ((l.cells.put m.mem (word k x y) (.of .nat v)).cell (word b s p)).readAs .nat = some n ↔ _
    by_cases eq : word b s p = word k x y
    · obtain ⟨rfl,rfl,rfl⟩ := word_eq.mp eq
      rw [l.cells.read_same]
      change some v = some n ↔ _
      simp [eq_comm]
    · rw [l.cells.read_other _ _ _ _ eq]
      simp only [iff_false_left fresh]
      rintro ⟨rfl,rfl,rfl,_⟩
      exact eq rfl

/-- A SET and its reciprocal EQ, with the same CTA continuing to EQ on a
diagonal route. All data-transfer and quiet sites lie outside this schedule. -/
def launch {W} (b n : Nat) (s p : Fin W) (w : CellWrites) : Launch Nat where
  program a := ⟨fun _ => ⟨a,some,fun _ => ∅,fun _ => ∅⟩,fun pc _ =>
    match pc with
    | 0 => .emitGroup (notify b n s p) [] (fun _ => if s = p then 1 else 2)
    | 1 => .emitGroup (waitFor b n p s) [] (fun _ => 2)
    | _ => .finish⟩
  start a := if a = RoutedLaunch.actor s p then some 0 else if a = RoutedLaunch.actor p s then some 1 else none
  symm := fun r => r == "flag"
  reach := .global
  gridRank := fun _ => 1
  abstractInitial := fun _ => 0
  roster := fun _ => none
  cells := w

private def park (s : Config Nat) (a : Agent) (e : Emission) (k : Nat) : Config Nat :=
  {s with
    history := s.history ++ [.segment a ∅ ∅]
    pc := Function.update s.pc a (some (.waiting e [] (fun _ => k)))}
private def fired (s : Config Nat) (a : Agent) (e : Emission) (k : Nat) (mem : DistState) : Config Nat :=
  {s with
    mem := mem
    history := s.history ++ [.issued a e]
    pc := Function.update s.pc a (some (.ready k))}

private theorem parks {W b n s p w z a at_ e k} (ready : z.pc a = some (.ready at_))
    (src : (((launch (W:=W) b n s p w).program a).next at_ z.mem) = .emitGroup e [] (fun _ => k)) :
    step (launch b n s p w) z (.agent a) (park z a e k) := by
  have turn := step.segment (l := launch b n s p w) (s := z) (a := a) (pc := at_) ready
    rfl rfl (by simp [launch]) rfl
  simpa [park,src,Next.cursor] using turn

/-- All grid coordinates (self routes included) admit a signed execution of
the two selected source events. The EQ fires on the exact word written by the
SET and the adjacent physical cells retain their earlier values. -/
theorem signed_pair {W} (b n : Nat) (s p : Fin W) (w : CellWrites) (mem : DistState) :
    let l := launch b n s p w
    let a := RoutedLaunch.actor s p
    let r := RoutedLaunch.actor p s
    ∃ f, Run l (l.initial mem) [.agent a,.agent a,.agent r,.agent r] f ∧
      f.history = [.segment a ∅ ∅,.issued a (notify b n s p),.segment r ∅ ∅,.issued r (waitFor b n p s)] ∧
      f.mem.cell (word b s p) = .of .nat n ∧ ∀ x, x ≠ word b s p → f.mem.cell x = mem.cell x := by
  dsimp only
  let l := launch b n s p w
  let a := RoutedLaunch.actor s p
  let r := RoutedLaunch.actor p s
  let next := if s = p then 1 else 2
  let m := park (l.initial mem) a (notify b n s p) next
  let t := fired m a (notify b n s p) next (w.put mem (word b s p) (.of .nat n))
  let u := park t r (waitFor b n p s) 2
  refine ⟨fired u r (waitFor b n p s) 2 u.mem,
    .cons (t:=m) (parks (at_:=0) (by simp [launch,Launch.initial]) rfl)
      (.cons (t:=t) ?_ (.cons (t:=u) (parks (at_:=1) ?_ rfl) (.cons ?_ (.nil _)))),
    rfl,w.read_same ..,fun _ h => w.read_other _ _ _ _ h⟩
  · apply step.fire (l:=l) (s:=m) (a:=a) (h:=notify b n s p) (t:=[]) (k:=fun _ => next) (values:=[none])
      (by simp [m,park]) (by simp [notify,elected,a,RoutedLaunch.actor,Agent.within,Agent.cta?])
    apply FireGroup.cons
    · intro kind q mode h
      simp [notify,Event.accesses,Bump.accesses] at h
      obtain ⟨rfl,rfl,rfl⟩ := h
      exact ⟨trivial,Or.inr rfl⟩
    · rintro _ _ _ _ ⟨tx,pos,_⟩; change tx.pending [] > 0 at pos; simp [Transfer.pending] at pos
    · rintro (⟨_,bad,_⟩ | ⟨_,_,bad,_⟩) <;> exact List.not_mem_nil bad
    · exact Fire.bump _ _ 0 (by intro h; cases h)
    · exact .nil _
  · by_cases diag : s = p
    · subst p; simp [t,fired,next,a]
    · have ne : r ≠ a := by
        intro same
        have ranks := congrArg Agent.rankOf same
        exact diag (Fin.ext ranks.symm)
      change Function.update m.pc a _ r = _
      rw [Function.update_of_ne ne]
      change Function.update (l.initial mem).pc a _ r = _
      rw [Function.update_of_ne ne]
      change (if r = a then some 0 else if r = r then some 1 else none).map Cursor.ready = _
      simp [ne]
  · apply step.fire (l:=l) (s:=u) (a:=r) (h:=waitFor b n p s) (t:=[]) (k:=fun _ => 2) (values:=[some (.of .nat n)])
      (by simp [u,park]) (by simp [waitFor,elected,r,RoutedLaunch.actor,Agent.within,Agent.cta?])
    apply FireGroup.cons
    · intro kind q mode h
      simp [waitFor,Event.accesses] at h
      obtain ⟨rfl,rfl,rfl⟩ := h
      exact ⟨trivial,Or.inr rfl⟩
    · rintro _ _ _ _ ⟨tx,pos,_⟩
      change tx.pending [(elected s p,(notify b n s p).event)] > 0 at pos
      simp [Transfer.pending,notify] at pos
    · rintro (⟨_,bad,_⟩ | ⟨_,_,bad,_⟩) <;> exact List.not_mem_nil bad
    · apply Fire.wait (old:=n)
      · change ((w.put mem (word b s p) (.of .nat n)).cell _).readAs .nat = some n
        rw [w.read_same]; rfl
      · rfl
    · exact .nil _

#axiomsClean signed_pair
#print_trust_assumptions signed_pair

#axiomsClean b1_source
#axiomsClean grid_operands
#axiomsClean grid_pair
#axiomsClean word_eq
#axiomsClean after_set_iff
#print_trust_assumptions grid_pair
#print_trust_assumptions after_set_iff

end
end VeriTile.Bench.T04.GridSignals
