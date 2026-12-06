import bench.dist.tutorials.T05.Proofs.WordOutput
import bench.dist.tutorials.T06.Proofs.FinalSchedule
import bench.dist.tutorials.T06.Proofs.Shard
import bench.dist.tutorials.T06.Proofs.FlatShard

/-! Physical input and output views for the final default K13/K14 calls,
after the two-node, two-local-rank context has been constructed. -/
namespace VeriTile.Bench.T06.ShardReaders
open VeriTile VeriTile.Interp VeriTile.Triton VeriTile.Dist VeriTile.Tests.T05Pilot
open VeriTile.Bench.T05.BF16
open private get_same get_other from bench.dist.tutorials.T05.Proofs.WordLoop
noncomputable section
set_option maxRecDepth 25000
set_option maxHeartbeats 2000000

def node (r : Fin 4) : Fin 2 := ⟨r.val / 2,by omega⟩
def other (q : Fin 2) : Fin 2 := ⟨(q.val+1)%2, by omega⟩
def peer (r : Fin 4) : Fin 4 := ⟨r.val%2 + (other (node r)).val*2,by
  have := (other (node r)).isLt; omega⟩
def slot (r : Fin 4) (n : Fin 2) (size j : Nat) : Addr := ⟨.global r,"p2p",n.val*size+j⟩
def output (r : Fin 4) (j : Nat) : Addr := ⟨.global r,"output",j⟩
def offset {rows cols : Nat} (u : Coordinate rows cols) := u.1.val*cols+u.2.val
def index {rows cols : Nat} (u : Coordinate rows cols) : Fin (rows*cols) := ⟨offset u, by
  unfold offset
  calc
    _ < (u.1.val+1)*cols := by rw [Nat.succ_mul]; exact Nat.add_lt_add_left u.2.isLt _
    _ ≤ rows*cols := Nat.mul_le_mul_right cols u.1.isLt⟩

def owner (tma : Bool) {rows cols : Nat} (u : Coordinate rows cols) :=
  if tma then tileIndex u else (offset u / 32768) % 16

private def fromRaw (tma : Bool) (r : Fin 4) (rows cols pid : Nat) (get : RegionName → Nat → Option Word) : State (Option Word) :=
  let init : State (Option Word) := {
    init := fun region k => .mk .bf16 (get region k)
    pids := fun _ => pid
    numPids := fun _ => if tma then Whole.tiles rows cols else 16
    undef := fun d _ _ => FP.Structural.defaultValue d }
  (init.setReg "elems_per_rank" .int [] (fun _ => (rows*cols : Nat))).setReg "begin_idx" .int []
    (fun _ => ((node r).val : Int))

def sourceState (tma : Bool) (r : Fin 4) (rows cols pid : Nat) (s : DistState) : State (Option Word) :=
  fromRaw tma r rows cols pid fun region k => if region = "p2p" ∧ k < 2*(rows*cols) then
    readBF16 (s.cell ⟨.global r,region,k⟩) else none

def execute (tma : Bool) (r : Fin 4) (rows cols pid : Nat) (s : DistState) :=
  let k := if tma then T05.ringAt.mirror "p2p" "output" rows cols (node r).val 2 256 64
    else FinalRead.kernel_ring_reduce_non_tma.mirror "p2p" "output" 2 32768
  interp (FPValue.partialAlgebra .bf16) k (sourceState tma r rows cols pid s)

theorem source_cell (tma : Bool) (r : Fin 4) (rows cols pid : Nat) (s : DistState)
    (q : Fin 2) (j : Fin (rows*cols)) :
    ((sourceState tma r rows cols pid s).read "p2p" (q.val*(rows*cols)+j)).read .bf16 =
      readBF16 (s.cell (slot r q (rows*cols) j)) := by
  let st := sourceState tma r rows cols pid s
  have noWrites (reg : RegionName) (k : Nat) : st.read reg k = st.init reg k := Std.HashMap.getD_empty
  change (st.read _ _).read .bf16 = _
  rw [noWrites]
  have lim : q.val*(rows*cols)+j.val < 2*(rows*cols) := by
    calc
      _ < (q.val+1)*(rows*cols) := by rw [Nat.succ_mul]; exact Nat.add_lt_add_left j.isLt _
      _ ≤ _ := Nat.mul_le_mul_right _ q.isLt
  simp [st,sourceState,fromRaw,slot,FP.Structural.Cell.read,lim,State.setReg]

/-- The default TMA grid executes the actual bound 256×64 source quotation
for any valid output coordinate, including partial row and column tiles.
Only the two contributing physical inputs need be defined for this value. -/
theorem k13_output (r : Fin 4) {rows cols : Nat} (u : Coordinate rows cols) (s : DistState)
    (word : Fin 2 → Word) (placed : ∀ q, readBF16 (s.cell (slot r q (rows*cols) (offset u))) = some (word q)) :
    ∃ f, execute Bool.true r rows cols (owner Bool.true u) s = some f ∧
      (f.read "output" (offset u)).read .bf16 = some (addWords [word (other (node r)),word (node r)]) := by
  let st := sourceState Bool.true r rows cols (owner Bool.true u) s
  let ws (q : Fin 2) (_ : Fin (2*rows) × Fin cols) := word q
  have inputs (q : Fin 2) : (st.read "p2p" ((q.val*rows+u.1.val)*cols+u.2.val)).read .bf16 =
      some (ws q (finProdFinEquiv (node r,u.1),u.2)) := by
    have h := source_cell Bool.true r rows cols (owner Bool.true u) s q (index u)
    change (st.read "p2p" _).read .bf16 = some (word q)
    rw [Nat.add_mul,Nat.mul_assoc,Nat.add_assoc]
    exact h.trans (placed q)
  obtain ⟨f,ran,value⟩ := valid_output_of_placement_from (inputRegion := "p2p") (node r) u st rfl rfl ws inputs
  refine ⟨f,ran,?_⟩
  have order (n : Fin 2) : (senders n).map (fun q => word q) = [word (other n),word n] := by
    fin_cases n <;> rfl
  exact value.trans (congrArg (fun words => some (addWords words)) (order (node r)))

#axiomsClean k13_output
#print_trust_assumptions k13_output
/-- All inputs lie in the two physical slices. A default TMA descriptor may
load padding rows that belong to the next split, so this footprint includes
both complete slices even when only one output tile is active. -/
def reads (r : Fin 4) (size : Nat) : Set Addr :=
  {p | p.space = .global r ∧ p.region = "p2p" ∧ p.offset < 2*size}

def writes (tma : Bool) (r : Fin 4) (rows cols pid : Nat) : Set Addr :=
  {p | ∃ u : Coordinate rows cols, owner tma u = pid ∧ p = output r (offset u)}

private def coords (rows cols : Nat) : List (Coordinate rows cols) :=
  (List.finRange rows).flatMap fun a => (List.finRange cols).map (fun b => (a,b))

private def values (tma : Bool) (r : Fin 4) (rows cols pid : Nat) (s : DistState) :
    Option (Addr → MemCell) := do
  let f ← execute tma r rows cols pid s
  guard ((coords rows cols).all fun u =>
    decide (owner tma u ≠ pid) || ((f.read "output" (offset u)).read .bf16).isSome)
  return fun p => bf16Payload (((f.read "output" p.offset).read .bf16).getD (FP.Value.zero .bf16))

def actor (r : Fin 4) (pid : Nat) := Agent.cta ⟨r,[pid]⟩

def segment (tma : Bool) (r : Fin 4) (rows cols pid : Nat) : Segment :=
  tileAction ⟨r,[pid]⟩ (reads r (rows*cols)) (writes tma r rows cols pid) (values tma r rows cols pid)

private theorem bound_view {s t : DistState} (tma : Bool) (r : Fin 4) (rows cols pid : Nat)
    (agree : DistState.AgreesOn (reads r (rows*cols)) s t) :
    sourceState tma r rows cols pid s = sourceState tma r rows cols pid t := by
  have same : (fun (region : RegionName) (k : Nat) =>
      if region = "p2p" ∧ k < 2*(rows*cols) then readBF16 (s.cell ⟨.global r,region,k⟩) else none) =
      (fun (region : RegionName) (k : Nat) =>
      if region = "p2p" ∧ k < 2*(rows*cols) then readBF16 (t.cell ⟨.global r,region,k⟩) else none) := by
    funext reg k
    split
    next h => rw [agree _ ⟨rfl,h⟩]
    next => rfl
  exact congrArg (fromRaw tma r rows cols pid) same

theorem footprint (tma : Bool) (r : Fin 4) (rows cols pid : Nat) :
    (segment tma r rows cols pid).FootprintSound := by
  apply tileAction_sound
  · intro p h; obtain ⟨u,_,rfl⟩ := h; exact ViewName.visible_global _ _ _ _
  · intro a b agree
    unfold values execute
    rw [bound_view tma r rows cols pid agree]

def launch (tma : Bool) (r : Fin 4) (rows cols pid : Nat) (w : CellWrites) : Launch Unit :=
  { program := fun _ => ⟨fun _ => segment tma r rows cols pid,fun _ _ => .finish⟩
    start := fun a => if a = actor r pid then some () else none
    symm := fun _ => Bool.true
    reach := .global
    gridRank := fun _ => 1
    abstractInitial := fun _ => 0
    roster := fun _ => none
    cells := w }

private def sum (r : Fin 4) {rows cols : Nat} (w : Fin 2 → Fin (rows*cols) → Word)
    (u : Coordinate rows cols) : Word :=
  addWords [w (other (node r)) (index u),w (node r) (index u)]

/-- The per-coordinate proof fixes one deterministic run for every active
output word of this CTA. Invalid output words would make `values` fail. -/
private theorem checked_values (tma : Bool) (r : Fin 4) {rows cols : Nat} (u : Coordinate rows cols)
    (s : DistState) (words : Fin 2 → Fin (rows*cols) → Word)
    (atSource : ∀ v : Coordinate rows cols,
      ∃ f, execute tma r rows cols (owner tma v) s = some f ∧
        (f.read "output" (offset v)).read .bf16 = some (sum r words v)) :
    ∃ val, values tma r rows cols (owner tma u) s = some val ∧
      ∀ v : Coordinate rows cols, owner tma v = owner tma u →
        val (output r (offset v)) = bf16Payload (sum r words v) := by
  obtain ⟨f,ran,_⟩ := atSource u
  have outputWord (v : Coordinate rows cols) (same : owner tma v = owner tma u) :
      (f.read "output" (offset v)).read .bf16 = some (sum r words v) := by
    obtain ⟨g,rg,val⟩ := atSource v
    rw [same,ran] at rg; cases rg; exact val
  have valid : ((coords rows cols).all fun v =>
      decide (owner tma v ≠ owner tma u) || ((f.read "output" (offset v)).read .bf16).isSome) = Bool.true := by
    apply List.all_eq_true.mpr
    intro v _
    by_cases he : owner tma v = owner tma u
    · simp [he,outputWord v he]
    · simp [he]
  unfold values
  rw [ran]
  change ∃ val, (guard _ >>= fun _ : Unit => some _) = some val ∧ _
  rw [show guard _ = (some () : Option Unit) from by unfold guard; exact if_pos valid]
  refine ⟨_,rfl,?_⟩
  intro v same
  simp [output,outputWord v same]

open private paint from tests.lean.dist.Tutorial05K10 in
private theorem physical_step (tma : Bool) (w : CellWrites) (r : Fin 4) {rows cols : Nat}
    (u : Coordinate rows cols) (s : DistState) (words : Fin 2 → Fin (rows*cols) → Word)
    (atSource : ∀ v : Coordinate rows cols,
      ∃ f, execute tma r rows cols (owner tma v) s = some f ∧
        (f.read "output" (offset v)).read .bf16 = some (sum r words v)) :
    let pid := owner tma u
    let l := launch tma r rows cols pid w
    ∃ f, Run l (l.initial s) [.agent (actor r pid)] f ∧ Complete f ∧
      f.history = [.segment (actor r pid) (reads r (rows*cols)) (writes tma r rows cols pid)] ∧
      (∀ v : Coordinate rows cols, owner tma v = pid →
        readBF16 (f.mem.cell (output r (offset v))) = some (sum r words v)) ∧
      ∀ p, p ∉ writes tma r rows cols pid → f.mem.cell p = s.cell p := by
  classical
  dsimp only
  let pid := owner tma u
  let l := launch tma r rows cols pid w
  let a := actor r pid
  let writeSet := writes tma r rows cols pid
  obtain ⟨val,eval,selected⟩ := checked_values tma r u s words atSource
  have run : (segment tma r rows cols pid).run s = some (paint s writeSet val) := by
    simp [segment,tileAction,pid,writeSet,eval]
  have access (p : Addr) (hp : p ∈ reads r (rows*cols) ∪ writeSet) :
      AccessibleAt l.symm a p ∧ ¬ InFlight (l.initial s).trace p := by
    have own : p.space = .global r := by
      rcases hp with hr|hw
      · exact hr.1
      · obtain ⟨_,_,rfl⟩ := hw; rfl
    exact ⟨by simp [AccessibleAt,Accessible,own,a,actor,Agent.rankOf],by
      simp [Machine.trace,Launch.initial,InFlight,Transfer.pending]⟩
  have one := @step.segment Unit l (l.initial s) a () (segment tma r rows cols pid) (paint s writeSet val)
    (by simp [l,launch,a,Launch.initial]) rfl rfl access run
  refine ⟨_,.cons one (.nil _),⟨?_,by simp [Launch.initial]⟩,rfl,?_,?_⟩
  · intro b; by_cases h : b=a <;> simp [h,l,launch,a,Launch.initial,Function.update,Next.cursor]
  · intro v same
    have inSet : output r (offset v) ∈ writeSet := ⟨v,same,rfl⟩
    change readBF16 ((paint s writeSet val).cell _) = _
    simp [paint,inSet,selected v same,read_written_word]
  · intro p outside; change (paint s writeSet val).cell p = _
    simp [paint,show p ∉ writeSet from outside]

#axiomsClean footprint

/-- The flat reader uses all grid-stride tiles of the owner PID and its actual final mask. -/
theorem k14_output (r : Fin 4) {rows cols : Nat} (u : Coordinate rows cols) (s : DistState)
    (word : Fin 2 → Word) (placed : ∀ q, readBF16 (s.cell (slot r q (rows*cols) (offset u))) = some (word q)) :
    ∃ f, execute Bool.false r rows cols (owner Bool.false u) s = some f ∧
      (f.read "output" (offset u)).read .bf16 = some (addWords [word (other (node r)),word (node r)]) := by
  let st := sourceState Bool.false r rows cols (owner Bool.false u) s
  have cell (q : Fin 2) := (source_cell Bool.false r rows cols (owner Bool.false u) s q (index u)).trans (placed q)
  exact FlatShard.flat_output st (node r) (rows*cols) (index u) rfl rfl
    (by simp [st,sourceState,fromRaw,get_same,get_other]) (by simp [st,sourceState,fromRaw,get_same]) _ _
    (by rw [Nat.mul_comm (rows*cols)]; exact cell (other (node r)))
    (by rw [Nat.mul_comm (rows*cols)]; exact cell (node r))

theorem peer_dest (r : Fin 4) (size j : Nat) : Shard.dest (peer r) size j = slot r (other (node r)) size j := by
  fin_cases r <;> rfl

private theorem separate (r : Fin 4) (size : Nat) (i j : Fin size) :
    slot r (node r) size i ≠ Shard.dest (peer r) size j := by
  intro eqn
  have eqv := congrArg Addr.offset eqn
  rw [peer_dest] at eqv
  have hit : (node r).val*size+i.val = (other (node r)).val*size+j.val := eqv
  generalize hn : node r = n at hit
  fin_cases n <;> simp [other] at hit <;> omega

/-- The signed K12 put first delivers every word to this receiver's remote
slice. On that exact memory the selected final CTA runs the source K13/K14
and commits all its outputs. The two launch histories meet at the delivered
memory. This theorem does not introduce a cross-launch happens-before edge. -/
theorem delivered_reader (tma : Bool) (w : CellWrites) (r : Fin 4) {rows cols : Nat}
    (u : Coordinate rows cols) (s : DistState) (remote localWords : Fin (rows*cols) → Word)
    (remoteAt : ∀ j : Fin (rows*cols), readBF16 (s.cell (Shard.source (peer r) (rows*cols) j)) = some (remote j))
    (localAt : ∀ j : Fin (rows*cols), readBF16 (s.cell (slot r (node r) (rows*cols) j)) = some (localWords j)) :
    let size := rows*cols
    let k12 := Shard.launch w (peer r) size
    let pid := owner tma u
    let final := launch tma r rows cols pid w
    ∃ (mid delivered : Config Bool) (f : Config Unit), Run k12 (k12.initial s) [.agent (Shard.sender (peer r)),.agent (Shard.sender (peer r))] mid ∧
      step k12 mid (.delivery 1) delivered ∧ delivered.pending = [] ∧
      delivered.history = mid.history ++ [.delivered (Shard.sender (peer r)) (Shard.packet (peer r) size) 1] ∧
      (∀ p, (∀ j : Fin size, p ≠ Shard.dest (peer r) size j) → delivered.mem.cell p = s.cell p) ∧
      Run final (final.initial delivered.mem) [.agent (actor r pid)] f ∧ Complete f ∧
      f.history = [.segment (actor r pid) (reads r size) (writes tma r rows cols pid)] ∧
      (∀ v : Coordinate rows cols, owner tma v = pid →
        readBF16 (f.mem.cell (output r (offset v))) = some (addWords [remote (index v),localWords (index v)])) ∧
      ∀ p, p ∉ writes tma r rows cols pid → f.mem.cell p = delivered.mem.cell p := by
  dsimp only
  obtain ⟨mid,d,initial,_,step_,copy_,frame_,delivered_,clear⟩ := Shard.run_cells w s (peer r) (rows*cols)
  let words (q : Fin 2) := if q=node r then localWords else remote
  have diff (q : Fin 2) : other q ≠ q := by fin_cases q <;> decide
  have atD (q : Fin 2) (j : Fin (rows*cols)) : readBF16 (d.mem.cell (slot r q (rows*cols) j)) = some (words q j) := by
    by_cases hn : q = node r
    · subst q; rw [frame_ _ (separate r _ j)]; simpa [words] using localAt j
    · have ho : q = other (node r) := by
        have eqv (a b : Fin 2) (h : a ≠ b) : a = other b := by fin_cases a <;> fin_cases b <;> trivial
        exact eqv _ _ hn
      rw [ho,←peer_dest,copy_]; simpa [words,diff] using remoteAt j
  have modes (v : Coordinate rows cols) := fun (q : Fin 2) => atD q (index v)
  have proof_ (v : Coordinate rows cols) : ∃ f, execute tma r rows cols (owner tma v) d.mem = some f ∧
      (f.read "output" (offset v)).read .bf16 = some (sum r words v) := by
    cases tma
    · exact k14_output r v d.mem (fun q => words q (index v)) (modes v)
    · exact k13_output r v d.mem (fun q => words q (index v)) (modes v)
  obtain ⟨f,ran,done_,hist,vals,frame⟩ := physical_step tma w r u d.mem words proof_
  exact ⟨mid,d,f,initial,step_,clear,delivered_,frame_,ran,done_,hist,by simpa [sum,words,diff] using vals,frame⟩

#axiomsClean k14_output
#axiomsClean delivered_reader
#print_trust_assumptions delivered_reader

end
end VeriTile.Bench.T06.ShardReaders
