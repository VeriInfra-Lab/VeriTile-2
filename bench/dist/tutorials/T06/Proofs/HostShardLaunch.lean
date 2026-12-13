import bench.dist.tutorials.T06.Proofs.HostShardData

/-! Unsigned #1536 stage 2. A single scheduler for native K11, aggregate
memory-only sweeps of the two scatters and reductions, and the unchanged
K12, barrier and reader programs. The rank agents are schedule slots for
the four host sweeps (including the final local copy). They do not model
independent execution of local tiles. -/
namespace VeriTile.Bench.T06.HostShard
open VeriTile.Dist VeriTile.Triton VeriTile.Tests.E2ReadsFromDetermined
open WholeGrid (GlobalWords)
open NativeBank (Participant)
noncomputable section
open Classical

structure Shape where
  tma : Bool
  rows : Nat
  cols : Nat
  w : CellWrites

namespace Shape
variable (g : Shape)

abbrev size := g.rows * g.cols

def suffix := WholeGrid.launch g.tma g.rows g.cols g.w

def early (m : DistState) := reduced g.tma g.rows g.cols 0 m

def late (m : DistState) := copyOwn g.size (reduced g.tma g.rows g.cols 1 m)

def action : Nat → DistState → DistState
  | 0 => copied g.size 0
  | 1 => copied g.size 1
  | 2 => g.early
  | _ => g.late

def reads : Nat → Set Addr
  | 0 | 1 => Set.range (@input g.size)
  | 2 => Set.range (@scatter g.size 0)
  | _ => Set.range (@scatter g.size 1)

def writes : Nat → Set Addr
  | 0 => Set.range (@scatter g.size 0)
  | 1 => Set.range (@scatter g.size 1)
  | 2 => Set.range (@result g.size 0)
  | _ => Set.range (@result g.size 1) ∪ Set.range (@own g.size)

def host (k : Nat) : Segment :=
  ⟨.rank k,fun s => some (g.action k s),fun _ => g.reads k,fun _ => g.writes k⟩

def outside (a : Agent) : Prop := ∀ (b : Bank) (u : Participant), b.who u ≠ a

def launch : Launch Nat :=
  {g.suffix with
    program := fun a => match a with
      | .rank k => ⟨fun _ => g.host k,fun _ _ => .finish⟩
      | .thread .. => (lineLaunch native g.w).program a
      | _ => g.suffix.program a
    start := fun a => match a with
      | .rank k => if k < 4 then some 0 else none
      | .thread .. => if outside a then none else some 0
      | _ => g.suffix.start a
    roster := fun c => match c with
      | .phase .. => FullHost.fullRoster c
      | _ => g.suffix.roster c }

theorem native_step (b : Bank) (u : Participant) {s t}
    (st : step (lineLaunch native g.w) s (.agent (b.who u)) t) :
    step g.launch s (.agent (b.who u)) t := by
  have group {a m xs n vs} (fg : FireGroup (lineLaunch native g.w) a m xs n vs) :
      FireGroup g.launch a m xs n vs := by
    induction fg with
    | nil => exact .nil _
    | cons acc avail ord fire _ ih =>
      refine .cons acc avail ord ?_ ih
      cases fire with
      | load => exact .load ..
      | store => exact .store ..
      | update => exact .update ..
      | fence => exact .fence ..
      | wait _ _ _ _ _ _ read good => exact .wait _ _ _ _ _ _ read good
      | bump _ _ _ read => exact .bump _ _ _ read
      | discardAdd _ _ _ _ _ read => exact .discardAdd _ _ _ _ _ read
      | initiate _ _ sized => exact .initiate _ _ sized
  cases st with
  | segment at_ code own acc ok => exact .segment at_ code own acc ok
  | fire at_ own fg => exact .fire at_ own (group fg)

theorem native_run (b : Bank) {s t cs}
    (r : Run (lineLaunch native g.w) s cs t) (own : ∀ d ∈ cs, ∃ u, d = .agent (b.who u)) :
    Run g.launch s cs t := by
  induction r with
  | nil => exact .nil _
  | @cons s t v c cs st _ ih =>
    obtain ⟨u,rfl⟩ := own c (by simp)
    exact .cons (g.native_step b u st) (ih (fun d hd => own d (List.mem_cons_of_mem _ hd)))

theorem access (k : Nat) (z : Addr) (hz : z ∈ g.reads k ∪ g.writes k) :
    AccessibleAt g.launch.symm (.rank k) z := by
  have global_ : ∃ r, z.space = .global r := by
    match k with
    | 0 | 1 | 2 | n+3 =>
      simp only [reads,writes,Set.mem_union,Set.mem_range] at hz
      rcases hz with ⟨_,rfl⟩ | rest <;> first | exact ⟨_,rfl⟩ | (rcases rest with ⟨_,rfl⟩ | ⟨_,rfl⟩ <;> exact ⟨_,rfl⟩) | (obtain ⟨_,rfl⟩ := rest; exact ⟨_,rfl⟩)
  obtain ⟨r,hr⟩ := global_
  unfold AccessibleAt
  rw [hr]
  exact ⟨accessible_global _ _,.inr rfl⟩

def after (k : Nat) (s : Config Nat) : Config Nat :=
  {s with
    mem := g.action k s.mem
    history := s.history ++ [.segment (.rank k) (g.reads k) (g.writes k)]
    pc := Function.update s.pc (.rank k) none}

theorem hostStep (k : Nat) {s : Config Nat} (pc : s.pc (.rank k) = some (.ready 0))
    (avail : ∀ p ∈ g.reads k ∪ g.writes k, ¬ InFlight s.trace p) :
    step g.launch s (.agent (.rank k)) (g.after k s) :=
  step.segment (seg := g.host k) pc rfl rfl (fun p hp => ⟨g.access k p hp,avail p hp⟩) rfl

structure Ready (s : Config Nat) (k : Nat) (used : List Bank) : Prop where
  actor : ∀ a, outside a → s.pc a = match a with
    | .rank n => if k ≤ n ∧ n < 4 then some (.ready 0) else none
    | _ => (g.suffix.start a).map Cursor.ready
  bank : ∀ (b : Bank) u, s.pc (b.who u) = if b ∈ used then none else some (.ready 0)
  flag : ∀ (b : Bank) q, (s.mem.cell (b.flag q)).readAs .nat = some 0
  phase : ∀ (b : Bank), b ∉ used → ∀ i, b.count s.history i = 0
  idle : s.pending = []
  trace : Bank.NativeTrace s.history

theorem init (x : GlobalWords g.rows g.cols) (ambient : DistState) :
    g.Ready (g.launch.initial (initial x ambient)) 0 [] where
  actor := by
    intro a off
    cases a <;> simp [Launch.initial,launch,off,suffix,WholeGrid.launch,WholeGrid.isActive]
  bank := by
    intro b u
    have hit : ¬ outside (b.who u) := fun off => off b u rfl
    change ((if outside (b.who u) then none else some 0) : Option Nat).map Cursor.ready = _
    simp [hit]
  flag := by
    intro b q
    change ((initial x ambient).cell (b.flag q)).readAs .nat = _
    unfold initial
    rw [frame (by intro i h; have := congrArg (fun a => a.region.name) h; change "input" = "flag" at this; contradiction)]
    exact SourceStages.setup_flags _ _ b.n q.1 q.2
  phase := by intros; rfl
  idle := rfl
  trace := by simp [Launch.initial,Bank.NativeTrace]

variable {g} {s t : Config Nat} {k : Nat} {used : List Bank}

theorem Ready.bankRun (p : g.Ready s k used) (b : Bank) (fresh : b ∉ used) :
    ∃ cs t, Run g.launch s cs t ∧ g.Ready t k (b::used) ∧ b.Done s t := by
  obtain ⟨cs,t,r,choices,info⟩ := b.run g.w s (fun u => by rw [p.bank,if_neg fresh])
    (p.flag b) (p.phase b fresh) p.idle p.trace
  refine ⟨cs,t,g.native_run b r choices,⟨?_,?_,?_,?_,info.idle,info.trace⟩,info⟩
  · intro a ha
    rw [info.off a (ha b), p.actor a ha]
  · intro c u
    by_cases h : c = b
    · subst c; simp [info.pc]
    · rw [info.off _ (fun _ eq => h (Bank.distinct eq).1.symm),p.bank]
      simp [h]
  · intro c q
    by_cases h : b.n = c.n
    · have eq : c.flag q = b.flag q := by simp [Bank.flag,h]
      rw [eq,info.reset]
    · rw [info.frame (c.flag q) (fun _ => NativeWorld.disjoint h _ _ _ _)]
      exact p.flag c q
  · intro c hc i
    rw [info.other c (fun eq => hc (by simp [eq])) i]
    exact p.phase c (fun h => hc (List.mem_cons_of_mem _ h)) _

theorem Ready.next (p : g.Ready s k used) (lt : k < 3) :
    step g.launch s (.agent (.rank k)) (g.after k s) ∧ g.Ready (g.after k s) (k+1) used := by
  have at_ : s.pc (.rank k) = some (.ready 0) := by
    rw [p.actor _ (fun _ _ => by intro h; cases h)]
    simp [show k < 4 by omega]
  constructor
  · apply g.hostStep k at_
    rintro z _ ⟨tr,pending,_⟩
    have empty : s.trace.countP (fun e => e.2 = Event.initiate tr) = 0 := by
      rw [List.countP_eq_zero]
      intro e he
      simp [Bank.native_quiet p.trace e he tr]
    simp [Transfer.pending,empty] at pending
  refine ⟨?_,?_,?_,?_,p.idle, Bank.trace_append p.trace (by simp [Bank.NativeTrace,Occurrence.event?])⟩
  · intro a off
    simp only [after]
    by_cases eq : a = .rank k
    · subst a; simp
    rw [Function.update_of_ne eq,p.actor a off]
    cases a <;> try rfl
    rename_i n
    have ne : n ≠ k := fun h => eq (congrArg Agent.rank h)
    have same : k ≤ n ↔ k+1 ≤ n := ⟨fun le => Nat.lt_of_le_of_ne le ne.symm, Nat.le_of_lt⟩
    simp only [same]
  · intro b u
    have ne : b.who u ≠ .rank k := by intro h; cases h
    simp [after,ne,p.bank]
  · intro b q
    change ((g.action k s.mem).cell _).readAs .nat = _
    have ks : k = 0 ∨ k = 1 ∨ k = 2 := by omega
    rcases ks with rfl | rfl | rfl <;> simp only [action,early,copied,reduced] <;>
      rw [frame (by intro i h; have := congrArg (fun a => a.region.name) h; simp [scatter,result,Bank.flag,
        NativeWorld.flag,NativeSite.word] at this)] <;> exact p.flag b q
  · intro b hb i
    simpa [after,Bank.count,Occurrence.event?] using p.phase b hb i

end Shape
end
end VeriTile.Bench.T06.HostShard
