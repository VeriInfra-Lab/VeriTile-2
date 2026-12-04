import bench.dist.tutorials.T06.Proofs.EpochWords
import bench.dist.tutorials.T06.Proofs.NativeWorld

namespace VeriTile.Bench.T06.NativeWorld
open VeriTile.Triton VeriTile.Dist NativeBank

namespace Interleaving
open Epochs (Command)
abbrev Event := Fin 2 × Command

/-- One qualified host state per physical node. Both control histories on both
nodes view the same memory between source groups. -/
structure World where
  nodes : Fin 2 → Epochs.State
  mem : DistState

def withMemory (s : Epochs.State) (m : DistState) : Epochs.State :=
  {s with invocation := fun e => {s.invocation e with mem := m}}

private def commit (s : World) (n : Fin 2) (u : Epochs.State) : World :=
  ⟨fun k => if k = n then u else withMemory (s.nodes k) (u.invocation 0).mem, (u.invocation 0).mem⟩

noncomputable def initial (w : CellWrites) (m : DistState) : World :=
  ⟨fun n => @Epochs.initial ⟨n⟩ w m,m⟩

/-- A move on one node is the existing qualified host step at that node's
actual PE offset. The other node receives the resulting physical memory and
retains its program and invocation histories. -/
inductive Move (w : CellWrites) : World → Event → World → Prop where
  | localStep {s n c u} (signed : @Epochs.Step ⟨n⟩ w (s.nodes n) c u) : Move w s (n,c) (commit s n u)

inductive Run (w : CellWrites) : World → List Event → World → Prop where
  | nil (s) : Run w s [] s
  | cons {s t f x xs} : Move w s x t → Run w t xs f → Run w s (x::xs) f

def project (n : Fin 2) (xs : List Event) := xs.filterMap (fun (k,c) => if k = n then some c else none)

def updates (w : CellWrites) (m : DistState) : Event → DistState
  | (n,.move _ (.publish r t)) => w.put m (flag n t r) (.of .nat 1)
  | (n,.move _ (.reset r t)) => w.put m (flag n r t) (.of .nat 0)
  | _ => m

private def Coherent (s : World) := ∀ n e, ((s.nodes n).invocation e).mem = s.mem

open private fragment cellCAS phase no_change from bench.dist.tutorials.T06.Proofs.EpochWords
open private enter store from bench.dist.tutorials.T06.Proofs.NativeEpochs
open private arrival returning from bench.dist.tutorials.T06.Proofs.NativeBank

private theorem local_memory {w : CellWrites} {s : World} {n : Fin 2} {c u}
    (consistent : Coherent s) (step : @Epochs.Step ⟨n⟩ w (s.nodes n) c u) :
    ∀ e, (u.invocation e).mem = updates w s.mem (n,c) := by
  letI : NativeSite.Placement := ⟨n⟩
  cases step with
  | enterRank => exact consistent n
  | @runGroup e t cs f _ go form =>
    intro k; rw [Epochs.shared_memory]
    obtain ⟨h,eq,rep⟩ := fragment go
    obtain rfl := List.append_cancel_left (eq.symm.trans form)
    rw [← consistent n e]
    cases t with
    | publish r t => exact (cellCAS rep).2
    | reset r t => exact (cellCAS rep).2
    | arrive u => exact phase (Or.inr ⟨1,_,rfl⟩) rep
    | leave u => exact phase (Or.inl ⟨128,_,rfl⟩) rep
    | finish u => exact no_change rep

private theorem memory_step {w s c t} (coherent : Coherent s) (st : Move w s c t) :
    Coherent t ∧ t.mem = updates w s.mem c := by
  cases st with
  | @localStep n c u signed =>
    have h := local_memory coherent signed
    refine ⟨?_,h 0⟩
    intro k e
    by_cases eq : k = n
    · subst k; simp [commit,h]
    · simp [commit,withMemory,eq]

private theorem run_memory {w s xs f} (run : Run w s xs f) (coherent : Coherent s) :
    Coherent f ∧ f.mem = xs.foldl (updates w) s.mem := by
  induction run with
  | nil => exact ⟨coherent,rfl⟩
  | cons move _ ih =>
    obtain ⟨mid,h⟩ := memory_step coherent move
    simpa [List.foldl_cons,←h] using ih mid

private theorem commute (w : CellWrites) (s : DistState) (c d : Command) :
    updates w (updates w s (1,c)) (0,d) = updates w (updates w s (0,d)) (1,c) := by
  cases c with
  | enter => cases d <;> rfl
  | move e t =>
    cases d with
    | enter => cases t <;> rfl
    | move f u =>
      cases t <;> cases u <;> first | rfl | exact w.commute _ _ _ _ _ (disjoint (by decide : (1 : Fin 2) ≠ 0) _ _ _ _)

private theorem cross (w : CellWrites) (s : DistState) (x : Command) (cs : List Command) :
    cs.foldl (fun m c => updates w m (0,c)) (updates w s (1,x)) =
      updates w (cs.foldl (fun m c => updates w m (0,c)) s) (1,x) := by
  induction cs generalizing s with
  | nil => rfl
  | cons c cs ih => simp only [List.foldl_cons]; rw [commute,ih]

private theorem normal (w : CellWrites) (s : DistState) (xs : List Event) :
    xs.foldl (updates w) s = (project 1 xs).foldl (fun m c => updates w m (1,c))
      ((project 0 xs).foldl (fun m c => updates w m (0,c)) s) := by
  induction xs generalizing s with
  | nil => rfl
  | cons ev xs ih =>
    obtain ⟨n,c⟩ := ev
    fin_cases n
    · simpa [project] using ih (updates w s (0,c))
    · simpa [project,cross] using ih (updates w s (1,c))

/-- Any two actual inter-node executions with the same chronological moves
on each node end in exactly the same DistState, for any CellWrites. -/
theorem same_memory {w m xs ys f g}
    (x : Run w (initial w m) xs f) (y : Run w (initial w m) ys g)
    (one : project 0 xs = project 0 ys) (two : project 1 xs = project 1 ys) : f.mem = g.mem := by
  rw [(run_memory x (fun _ _ => rfl)).2,(run_memory y (fun _ _ => rfl)).2,normal,normal,one,two]

open private Check start atCall advance enabled OK finish Holds step_sound last facts complete_of stop okPrefix okTail slice from bench.dist.tutorials.T06.Proofs.NativeEpochs
open private initialized address from bench.dist.tutorials.T06.Proofs.NativeBankRun

private def Represents (m : Fin 2 → Check) (s : World) := Coherent s ∧
  ∀ n, @Holds ⟨n⟩ s.mem (m n) (s.nodes n)

private theorem outside (w : CellWrites) (m : DistState) (n : Fin 2) (c : Command) (p : Addr)
    (off : ∀ d t, p ≠ flag n d t) : (updates w m (n,c)).cell p = m.cell p := by
  cases c with
  | enter => rfl
  | move e t => cases t <;> first | rfl | exact w.read_other _ _ _ _ (off _ _)

private theorem represented_move {w : CellWrites} {s : World} {model : Fin 2 → Check} (rep : Represents model s)
    (n : Fin 2) (c : Command) (on : enabled (model n) c) :
    ∃ f, Move w s (n,c) f ∧ Represents (Function.update model n (advance (model n) c)) f := by
  obtain ⟨coh,all⟩ := rep
  obtain ⟨u,st,new⟩ := @step_sound ⟨n⟩ w s.mem (model n) (s.nodes n) c (all n) on
  have move : Move w s (n,c) (commit s n u) := .localStep st
  have same := local_memory coh st
  refine ⟨_,move,(memory_step coh move).1,?_⟩
  intro k
  by_cases eq : k = n
  · subst k
    letI : NativeSite.Placement := ⟨n⟩
    simp only [commit,if_true,Function.update_self]
    refine ⟨fun e => ?_,new.2⟩
    obtain ⟨pc,off,bits,_,count,idle,quiet⟩ := new.1 e
    exact ⟨pc,off,bits,fun p _ => congrArg (fun s : DistState => s.cell p) ((same e).trans (same 0).symm),
      count,idle,quiet⟩
  · letI : NativeSite.Placement := ⟨k⟩
    simp only [commit,if_neg eq,Function.update_of_ne eq]
    refine ⟨fun e => ?_,(all k).2⟩
    obtain ⟨pc,off,bits,_,count,idle,quiet⟩ := (all k).1 e
    refine ⟨pc,off,?_,fun _ _ => rfl,count,idle,quiet⟩
    intro q
    change ((u.invocation 0).mem.cell (flag k q.1 q.2)).readAs .nat = _
    rw [same 0,outside w s.mem n c _ (fun d t => disjoint eq _ _ d t),←coh k e]
    exact bits q

private theorem replay {w : CellWrites} {s : World} (cs : List Event) (model : Fin 2 → Check)
    (rep : Represents model s) (ok : ∀ n, OK (model n) (project n cs)) :
    ∃ f, Run w s cs f ∧ Represents (fun n => finish (model n) (project n cs)) f := by
  induction cs generalizing s model with
  | nil => exact ⟨s,.nil _,rep⟩
  | cons x xs ih =>
    obtain ⟨node,c⟩ := x
    obtain ⟨first,rest⟩ := Bool.and_eq_true_iff.mp (by simpa [project,OK] using ok node :
      enabled (model node) c && OK (advance (model node) c) (project node xs))
    obtain ⟨mid,move,m⟩ := represented_move rep node c first
    obtain ⟨f,run,final⟩ := ih _ m (fun n => by
      by_cases eq : n = node
      · subst n; simpa using rest
      · simpa [project,Function.update_of_ne eq,Ne.symm eq] using ok n)
    refine ⟨f,.cons move run,?_⟩
    have order (n : Fin 2) : finish (Function.update model node (advance (model node) c) n) (project n xs)
        = finish (model n) (project n ((node,c)::xs)) := by
      by_cases eq : n = node
      · subst n; simp [finish,project]
      · simp [finish,project,Function.update_of_ne eq,Ne.symm eq]
    simpa only [order] using final

def visitCommands := Epochs.overlapPrefix ++ Epochs.overlapTail

private theorem accepted_visit : OK start visitCommands := by
  have go (m : Check) (xs ys : List Command) (xsok : OK m xs) (ysok : OK (finish m xs) ys) :
      OK m (xs ++ ys) := by
    induction xs generalizing m with
    | nil => exact ysok
    | cons c cs ih =>
      obtain ⟨on,rest⟩ := Bool.and_eq_true_iff.mp xsok
      exact Bool.and_eq_true_iff.mpr ⟨on,ih _ rest ysok⟩
  exact go start _ _ okPrefix okTail

private theorem finish_visit : finish start visitCommands = last := by
  simp only [finish,visitCommands,List.foldl_append,last,stop]

/-- A terminal world has returned all four invocation controls with empty
pending lists. -/
def Terminated (s : World) := ∀ n e, Complete ((s.nodes n).invocation e) ∧
    ((s.nodes n).invocation e).pending = []

set_option maxRecDepth 32000 in
set_option maxHeartbeats 1500000 in
/-- Every shuffle of the two real source visits can run and finish. Both
nodes retain their independent two-call CTA control while each move starts
in the most recent physical memory. -/
theorem any_shuffle {w : CellWrites} {init : DistState} {cs : List Event}
    (zero : ∀ n d s, (init.cell (flag n d s)).readAs .nat = some 0)
    (order : ∀ n, project n cs = visitCommands) :
    ∃ f, Run w (initial w init) cs f ∧ Terminated f ∧
      ∀ n d s, (f.mem.cell (flag n d s)).readAs .nat = some 0 := by
  have valid : Represents (fun _ => start) (initial w init) := by
    refine ⟨fun _ _ => rfl,fun n => ⟨fun _ => @initialized ⟨n⟩ w init (zero n),rfl⟩⟩
  obtain ⟨f,run,coh,states⟩ := replay cs _ valid (fun n => (order n) ▸ accepted_visit)
  have finished (n : Fin 2) : @Holds ⟨n⟩ f.mem last (f.nodes n) := by
    simpa only [order,finish_visit] using states n
  refine ⟨f,run,?_,?_⟩
  · intro n e
    letI : NativeSite.Placement := ⟨n⟩
    exact ⟨@complete_of ⟨n⟩ _ _ (finished n) e,((finished n).1 e).idle⟩
  intro n d s
  letI : NativeSite.Placement := ⟨n⟩
  rw [← coh n 0]
  have bit := ((finished n).1 0).bits (d,s)
  have all := List.all_eq_true.mp (List.all_eq_true.mp facts.2.2.2.2.2.2 d (List.mem_finRange _)) s (List.mem_finRange _)
  exact bit.trans (congrArg some (beq_iff_eq.mp all))

private def entry (initial_ : Fin 2 → Bool) : Command → Fin 2 → Bool
  | .enter r => Function.update initial_ r Bool.true
  | .move .. => initial_

private theorem control_step {w s x f} (h : Move w s x f) (n e : Fin 2) :
    ((f.nodes n).invocation e).history = ((s.nodes n).invocation e).history ++
      (project n [x]).flatMap (@slice ⟨n⟩ e) ∧
    (f.nodes n).entered = (project n [x]).foldl entry (s.nodes n).entered := by
  cases h with
  | @localStep k c u step =>
    by_cases eq : k = n
    · subst k
      letI : NativeSite.Placement := ⟨n⟩
      constructor
      · simpa [commit,project] using Epochs.projection (.cons step (.nil _)) e
      · cases step <;> simp [project,commit,entry,enter,store]
    · simp [commit,withMemory,project,eq,Ne.symm eq]

private theorem control {w s xs f} (run : Run w s xs f) (n e : Fin 2) :
    ((f.nodes n).invocation e).history = ((s.nodes n).invocation e).history ++
      (project n xs).flatMap (@slice ⟨n⟩ e) ∧
    (f.nodes n).entered = (project n xs).foldl entry (s.nodes n).entered := by
  induction run with
  | nil => simp [project]
  | @cons s m x xs f first _ ih =>
    obtain ⟨hist,ent⟩ := control_step first n e
    obtain ⟨tail,entryTail⟩ := ih
    have prefix_ (x' : Event) (xs' : List Event) : project n (x'::xs') = project n [x'] ++ project n xs' := by
      obtain ⟨k,c⟩ := x'; by_cases eq : k=n <;> simp [project,eq]
    rw [prefix_,List.flatMap_append,List.foldl_append,←ent]
    exact ⟨by simpa [hist,List.append_assoc] using tail,entryTail⟩

private theorem config_eq {x y : Config Nat} (mem : x.mem = y.mem) (history : x.history = y.history)
    (doneX : Complete x ∧ x.pending = []) (doneY : Complete y ∧ y.pending = []) : x = y := by
  have pcs : x.pc = y.pc := funext (fun a => (doneX.1.1 a).trans (doneY.1.1 a).symm)
  have pending := doneX.2.trans doneY.2.symm
  cases x with | mk m p =>
    cases y with | mk n q =>
      cases m; cases n; cases mem; cases history; cases pending; cases pcs; rfl

private theorem state_eq {x y : Epochs.State} (inv : x.invocation = y.invocation) (ent : x.entered = y.entered) : x = y := by
  cases x; cases y; cases inv; cases ent; rfl

/-- Equality includes all four invocation configurations, histories, entry
bits, PCs, pending lists and the whole physical DistState. Either serial
order and any intermixed order are admissible. -/
theorem same_terminal {w m xs ys f g} (x : Run w (initial w m) xs f) (y : Run w (initial w m) ys g)
    (doneF : Terminated f) (doneG : Terminated g) (order : ∀ n, project n xs = project n ys) : f = g := by
  have phys := same_memory x y (order 0) (order 1)
  have frm := (run_memory x (fun _ _ => rfl)).1
  have grm := (run_memory y (fun _ _ => rfl)).1
  have nodes : f.nodes = g.nodes := by
    funext n
    have views : (f.nodes n).invocation = (g.nodes n).invocation := by
      funext e
      apply config_eq ((frm n e).trans (phys.trans (grm n e).symm)) _ (doneF n e) (doneG n e)
      rw [(control x n e).1,(control y n e).1,order]
    have enters : (f.nodes n).entered = (g.nodes n).entered := by
      rw [(control x n 0).2,(control y n 0).2,order]
    exact state_eq views enters
  cases f; cases g; cases nodes; cases phys; rfl

private def onNode (n : Fin 2) (cs : List Command) : List Event := cs.map (fun c => (n,c))

def serial := onNode 0 visitCommands ++ onNode 1 visitCommands

private theorem projections (n k : Fin 2) (cs : List Command) :
    project n (onNode k cs) = if k = n then cs else [] := by
  by_cases eq : k = n <;> induction cs <;> simp_all [project,onNode]

private theorem project_append (n : Fin 2) (x y : List Event) :
    project n (x++y) = project n x ++ project n y := by simp [project]

private theorem serial_order (n : Fin 2) : project n serial = visitCommands := by
  rw [serial,project_append,projections,projections]
  fin_cases n <;> simp

/-- A single complete returned world works for every interleaving of the two
real visits. Each local visit includes its own cross-invocation overlap. -/
theorem all_orders_return {w : CellWrites} {m : DistState} (zero : ∀ n d s, (m.cell (flag n d s)).readAs .nat = some 0) :
    ∃ f, Terminated f ∧ (∀ n d s, (f.mem.cell (flag n d s)).readAs .nat = some 0) ∧
      Run w (initial w m) serial f ∧
      ∀ cs, (∀ n, project n cs = visitCommands) → Run w (initial w m) cs f := by
  obtain ⟨f,serialRun,done,zero_⟩ := any_shuffle (w := w) zero serial_order
  refine ⟨f,done,zero_,serialRun,?_⟩
  intro cs order
  obtain ⟨g,actual,doneG,_⟩ := any_shuffle (w := w) zero order
  exact same_terminal actual serialRun doneG done (fun n => (order n).trans (serial_order n).symm) ▸ actual

set_option maxRecDepth 32000 in
set_option maxHeartbeats 1500000 in
/-- Simultaneous inter-node overlap is observable on every run reaching this
per-node cut. On each node local rank zero entered its new call while rank
one is still in its old call; its new publication is live at both views. -/
theorem both_open {w : CellWrites} {m : DistState} {xs mid}
    (zero : ∀ n d s, (m.cell (flag n d s)).readAs .nat = some 0)
    (run : Run w (initial w m) xs mid) (order : ∀ n, project n xs = Epochs.overlapPrefix) :
    ∀ n, (mid.nodes n).entered 0 = Bool.true ∧ (mid.nodes n).entered 1 = Bool.false ∧
      ∀ e, (((mid.nodes n).invocation e).mem.cell (flag n 1 0)).readAs .nat = some 1 := by
  have valid : Represents (fun _ => start) (initial w m) := by
    refine ⟨fun _ _ => rfl,fun n => ⟨fun _ => @initialized ⟨n⟩ w m (zero n),rfl⟩⟩
  obtain ⟨g,other,coh,rep⟩ := replay xs _ valid (fun n => (order n) ▸ okPrefix)
  have eq := same_memory run other rfl rfl
  have frm := (run_memory run (fun _ _ => rfl)).1
  intro n
  letI : NativeSite.Placement := ⟨n⟩
  have seen : @Holds ⟨n⟩ g.mem stop (g.nodes n) := by simpa only [order] using rep n
  have opened := (control run n 0).2.trans (control other n 0).2.symm
  rw [opened,seen.2]
  refine ⟨facts.1,facts.2.1,?_⟩
  intro e; rw [frm,eq,←coh n e]
  exact ((seen.1 e).bits (1,0)).trans (congrArg some facts.2.2.2.2.1)

theorem frame {w : CellWrites} {m : DistState} {xs f} (run : Run w (initial w m) xs f)
    (p : Addr) (other : ∀ n d t, p ≠ flag n d t) : f.mem.cell p = m.cell p := by
  have go (init : DistState) (cs : List Event) : (cs.foldl (updates w) init).cell p = init.cell p := by
    induction cs generalizing init with
    | nil => rfl
    | cons ev cs ih => exact (ih _).trans (outside w init ev.1 ev.2 p (other ev.1))
  exact (run_memory run (fun _ _ => rfl)).2 ▸ go _ _

set_option maxRecDepth 100000 in
set_option maxHeartbeats 4000000 in
/-- The inactive CAS lane really returned from the second, invocation-local
GE128 on each physical node. The invocation selects the control history;
its source operands use local phase zero within that selected invocation. -/
theorem wait_fired {w : CellWrites} {m : DistState} {xs f} (run : Run w (initial w m) xs f)
    (order : ∀ n, project n xs = visitCommands) (n : Fin 2) :
    letI : NativeSite.Placement := ⟨n⟩
    (actor 1 127,VeriTile.Dist.Event.wait (.phase (NativeSite.cta 1) 0) .ge 128 (.atomic .cta .acquire)) ∈
      (((f.nodes n).invocation 1).history.filterMap Occurrence.event?) := by
  rw [(control run n 1).1,order]
  change _ ∈ (visitCommands.flatMap (@slice ⟨n⟩ 1)).filterMap Occurrence.event?
  fin_cases n <;> decide +kernel

#axiomsClean both_open
#axiomsClean frame
#axiomsClean wait_fired

#axiomsClean same_terminal
#axiomsClean all_orders_return
#print_trust_assumptions all_orders_return

#axiomsClean any_shuffle

#axiomsClean same_memory
end Interleaving
end VeriTile.Bench.T06.NativeWorld
