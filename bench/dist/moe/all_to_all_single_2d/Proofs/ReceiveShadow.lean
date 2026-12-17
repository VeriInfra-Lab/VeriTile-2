import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveExecution

/-! #1472. Relate a prefix of the compiled receive launch to a grid
prefix that omits the receiver steps. Deliveries in either run use
their own initiation indices. The two runs agree outside the output. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Shadow
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open HostBarrier (midBook midMarker)
open VeriTile.Dist.HostBarrier (agentEvents)
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain

variable {p : Params} {rows cols sms : Nat} {w : CellWrites} {d s : Fin p.W}
variable {init : DistState} {cs : Schedule} {f g : Config PC}

def Same (m n : DistState) : Prop := ∀ q : Addr, q.region ≠ "output" → m.cell q = n.cell q

def packet (o : Outstanding) := (o.owner,o.transfer,o.values)

/-- Only receiver steps can disappear. A matched delivery may name
a different ticket in the shorter history. -/
inductive Match (W : Nat) : History → History → Prop where
  | nil : Match W [] []
  | keep {h k} (m : Match W h k) (x : Occurrence) : Match W (h ++ [x]) (k ++ [x])
  | deliver {h k} (m : Match W h k) (a : Agent) (t : Transfer) (i j : Nat) :
      Match W (h ++ [.delivered a t i]) (k ++ [.delivered a t j])
  | work {h k} (m : Match W h k) (d s : Fin W) (r v : Set Addr) :
      Match W (h ++ [.segment (worker d s) r v]) k
  | wait {h k} (m : Match W h k) (d s : Fin W) :
      Match W (h ++ [.issued (worker d s) ⟨worker d s,(midBook d).acquire,.noValue⟩]) k

def control (W : Nat) (a : Agent) : Bool :=
  match roleOf W a with
  | some (.send ..) | some (.mid _) | some (.trail _) => true
  | _ => false

structure Rel (W : Nat) (f g : Config PC) : Prop where
  same : Same f.mem g.mem
  pending : f.pending.map packet = g.pending.map packet
  log : Match W f.history g.history
  pc : ∀ a, control W a = true → f.pc a = g.pc a


theorem Same.put {m n : DistState} (same : Same m n) (w : CellWrites) (q : Addr)
    (v : MemCell) : Same (w.put m q v) (w.put n q v) := by
  intro r hr
  by_cases h : r = q
  · subst r
    rw [w.read_same,w.read_same]
  · rw [w.read_other _ _ _ _ h,w.read_other _ _ _ _ h,same r hr]

variable {W : Nat} {x y : Machine}

theorem Match.counter (m : Match W x.history y.history)
    (initial : Counter → Nat) (c : Counter) :
    Counter.value initial x.trace c = Counter.value initial y.trace c := by
  unfold Counter.value Machine.trace
  generalize x.history = left, y.history = right at *
  induction m with
  | nil => rfl
  | keep m a ih => simp only [List.filterMap_append,List.foldl_append,ih]
  | deliver m a t i j ih =>
    simp only [List.filterMap_append,List.foldl_append,ih]; rfl
  | work m d s r v ih => simpa [Occurrence.event?] using ih
  | wait m d s ih =>
    rw [List.filterMap_append,List.foldl_append,ih]
    simp [Occurrence.event?,CurrentStreamOrder.Bookkeeping.acquire,Event.bump?]

theorem Match.flight (m : Match W x.history y.history) (q : Addr) :
    InFlight x.trace q ↔ InFlight y.trace q := by
  have eq (t : Transfer) : t.pending x.trace = t.pending y.trace := by
    have same (e : Event) (ne : ∀ d : Fin W, (midBook d).acquire ≠ e) :
        x.trace.countP (fun x => x.2 = e) = y.trace.countP (fun x => x.2 = e) := by
      unfold Machine.trace
      generalize x.history = left, y.history = right at *
      induction m with
      | nil => rfl
      | keep m a ih => simp only [List.filterMap_append,List.countP_append,ih]
      | deliver m a t i j ih =>
        simp only [List.filterMap_append,List.countP_append,ih]; rfl
      | work m d s r v ih => simpa [Occurrence.event?] using ih
      | wait m d s ih =>
        rw [List.filterMap_append,List.countP_append,ih]
        simp [Occurrence.event?,ne]
    unfold Transfer.pending
    rw [same (.initiate t) (by intro d; simp [CurrentStreamOrder.Bookkeeping.acquire]),
      same (.complete t) (by intro d; simp [CurrentStreamOrder.Bookkeeping.acquire])]
  simp only [InFlight,eq]


#axiomsClean Same.put
/--
info: Trust assumptions used by Same.put:
  none
-/
#guard_msgs in
#print_trust_assumptions Same.put

#axiomsClean Match.counter
/--
info: Trust assumptions used by Match.counter:
  none
-/
#guard_msgs in
#print_trust_assumptions Match.counter

#axiomsClean Match.flight
/--
info: Trust assumptions used by Match.flight:
  none
-/
#guard_msgs in
#print_trust_assumptions Match.flight
end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Shadow
