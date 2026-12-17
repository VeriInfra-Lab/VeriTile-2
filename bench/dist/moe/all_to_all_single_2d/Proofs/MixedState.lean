import bench.dist.moe.all_to_all_single_2d.Proofs.CombinedExecution
import bench.dist.moe.all_to_all_single_2d.Proofs.CombinedSound

/-! #1472. Erase only staging. A sender still before its acquire
has not moved in the projection. Once enabled it reads the same payload
as the initially staged launch, including at deferred delivery. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
open VeriTile.Dist VeriTile.Triton Layout SingleCall StagedPrefix
open HostBarrier (midBook midMarker)
open Staging (book)
open Shadow (packet)
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain

variable {p : Params} {rows cols sms : Nat} {w : CellWrites} {d s : Fin p.W}
variable {init : DistState} {cs : Schedule} {f g : Config PC}

def Same (m n : DistState) : Prop :=
  ∀ q : Addr, q.region ≠ "send_buf" → q.region ≠ "D1.stage.stream" → m.cell q = n.cell q

def Source (p : Params) (m n : DistState) : Prop :=
  ∀ r : Fin p.W, ∀ off < p.totalSend r * p.H,
    m.cell (regAddr r "input_tensor" off) = n.cell (sendAddr r off)

def Copied (p : Params) (r : Fin p.W) (m n : DistState) : Prop :=
  ∀ off < p.totalSend r * p.H, m.cell (sendAddr r off) = n.cell (sendAddr r off)

def Flag (m : DistState) (r v : Nat) : Prop :=
  (m.cell (book r).word).readAs .nat = some v

def Ready (p : Params) (r : Fin p.W) (m n : DistState) : Prop :=
  Flag m r 1 ∧ Copied p r m n

def Stable (a b : DistState) : Prop :=
  ∀ q : Addr, q.region = "send_buf" ∨ q.region = "input_tensor" ∨
    q.region = "D1.stage.stream" → a.cell q = b.cell q

def Local (p : Params) (r : Fin p.W) (m n : DistState) (x : Option (Cursor PC)) : Prop :=
  (x = some (.ready .done) ∧ Flag m r 0) ∨
  (x = some (.waiting ⟨copyAgentOf r,(book r).release,.noValue⟩ [] (fun _ => .copyAcquire)) ∧
    Flag m r 0 ∧ Copied p r m n) ∨
  ((x = some (.ready .copyAcquire) ∨ x = none) ∧ Ready p r m n)

def Early {p : Params} (s pid : Fin p.W) (q : PC) (x : Option (Cursor PC)) : Prop :=
  x = some (.ready .copyAcquire) ∨
  x = some (.waiting ⟨sendAgentOf s pid,(book s).acquire,.noValue⟩ [] (fun _ => q))

def Position (p : Params) (base : Launch PC) (m n : DistState) (a : Agent)
    (x y : Option (Cursor PC)) : Prop :=
  ((∀ r : Fin p.W, a ≠ copyAgentOf r) ∧ x = y ∧
    ∀ s pid : Fin p.W, a = sendAgentOf s pid → x ≠ none → Ready p s m n) ∨
  (∃ s pid : Fin p.W, ∃ q, a = sendAgentOf s pid ∧ base.start a = some q ∧
    y = some (.ready q) ∧ Early (p := p) s pid q x) ∨
  (∃ r : Fin p.W, a = copyAgentOf r ∧ y = none ∧ Local p r m n x)

/-- Erased segments are either empty or a copy to the issuing rank's
send range. Erased events access only the local staging marker. -/
inductive Extra (W : Nat) : Occurrence → Prop where
  | work (r : Fin W) (n : Nat) : Extra W (.segment (copyAgentOf r)
      {q | ∃ i < n, q = regAddr r "input_tensor" i} {q | ∃ i < n, q = sendAddr r i})
  | idle (a : Agent) : Extra W (.segment a ∅ ∅)
  | release (r : Fin W) :
      Extra W (.issued (copyAgentOf r) ⟨copyAgentOf r,(book r).release,.noValue⟩)
  | acquire (r i : Fin W) :
      Extra W (.issued (sendAgentOf r i) ⟨sendAgentOf r i,(book r).acquire,.noValue⟩)

inductive Log (W : Nat) : History → History → Prop where
  | nil : Log W [] []
  | keep {h k} (m : Log W h k) (x : Occurrence) : Log W (h ++ [x]) (k ++ [x])
  | deliver {h k} (m : Log W h k) (a : Agent) (t : Transfer) (i j : Nat) :
      Log W (h ++ [.delivered a t i]) (k ++ [.delivered a t j])
  | stage {h k} (m : Log W h k) (x : Occurrence)
      (event : x.event? = none ∨ ∃ a r,
        x.event? = some (a,(book r).release) ∨ x.event? = some (a,(book r).acquire)) (extra : Extra W x) :
      Log W (h ++ [x]) k

structure Rel (p : Params) (base : Launch PC) (f g : Config PC) : Prop where
  same : Same f.mem g.mem
  source : Source p f.mem g.mem
  pending : f.pending.map packet = g.pending.map packet
  live : ∀ o ∈ f.pending, ∀ s i : Fin p.W, o.owner = sendAgentOf s i → Ready p s f.mem g.mem
  log : Log p.W f.history g.history
  pc : ∀ a, Position p base f.mem g.mem a (f.pc a) (g.pc a)

theorem Ready.stable {m n u v : DistState} (ok : Ready p d m n)
    (a : Stable u m) (b : Stable v n) : Ready p d u v := by
  refine ⟨?_,fun off h => (a _ (.inl rfl)).trans ((ok.2 off h).trans (b _ (.inl rfl)).symm)⟩
  unfold Flag
  rw [a _ (.inr (.inr rfl))]
  exact ok.1


#axiomsClean Ready.stable
/--
info: Trust assumptions used by Ready.stable:
  none
-/
#guard_msgs in
#print_trust_assumptions Ready.stable

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
