import VeriTile.Dist.Exec

/-! The private words and events named in signed assumption A14 (#840). -/
namespace VeriTile.Dist.Frontend.RegionHandoff
open VeriTile.Triton (MemCell)

structure Words where
  entry : Cta → Addr
  exit : Cta → Addr

structure Words.Separated (w : Words) : Prop where
  entry_injective : Function.Injective w.entry
  exit_injective : Function.Injective w.exit
  distinct : ∀ c d, w.entry c ≠ w.exit d

/-- One possible private allocation. The source and other protocols must
still exclude these addresses; an unusual source region name can collide. -/
def perCta : Words where
  entry c := ⟨.shared c, "simt_region_handoff", 0⟩
  exit c := ⟨.shared c, "simt_region_handoff", 1⟩

theorem perCta_separated : perCta.Separated where
  entry_injective := by intro a b h; simpa [perCta] using h
  exit_injective := by intro a b h; simpa [perCta] using h
  distinct := by intro a b; simp [perCta]

structure Words.Valid (w : Words) (initial : DistState) (source other : Set Addr) : Prop
    extends w.Separated where
  fresh : ∀ c p, p = w.entry c ∨ p = w.exit c → p ∉ source ∧ p ∉ other
  zero : ∀ c p, p = w.entry c ∨ p = w.exit c → (initial.cell p).readAs .nat = some 0

def ctaEntry (w : Words) (c : Cta) : Event :=
  .bump ⟨.word (w.entry c), .add, 1, .atomic .gpu .release⟩

def threadEntry (w : Words) (c : Cta) (round : Nat) : Event :=
  .wait (.word (w.entry c)) .ge round (.atomic .gpu .acquire)

def threadExit (w : Words) (c : Cta) : Event :=
  .bump ⟨.word (w.exit c), .add, 1, .atomic .gpu .release⟩

def ctaExit (w : Words) (c : Cta) (round threads : Nat) : Event :=
  .wait (.word (w.exit c)) .ge (round * threads) (.atomic .gpu .acquire)

inductive Marker
  | ctaEntry
  | threadEntry (lane : Nat)
  | threadExit (lane : Nat)
  | ctaExit
  deriving DecidableEq

def Marker.word (m : Marker) (w : Words) (c : Cta) : Addr :=
  match m with
  | .ctaEntry | .threadEntry _ => w.entry c
  | .threadExit _ | .ctaExit => w.exit c

def Marker.actor (m : Marker) (c : Cta) : Agent :=
  match m with
  | .ctaEntry | .ctaExit => .cta c
  | .threadEntry lane | .threadExit lane => .thread c 0 lane

def Marker.event (m : Marker) (w : Words) (c : Cta) (round threads : Nat) : Event :=
  match m with
  | .ctaEntry => RegionHandoff.ctaEntry w c
  | .threadEntry _ => RegionHandoff.threadEntry w c round
  | .threadExit _ => RegionHandoff.threadExit w c
  | .ctaExit => RegionHandoff.ctaExit w c round threads

theorem Marker.within (m : Marker) (c : Cta) : (m.actor c).within (.cta c) := by
  cases m <;> simp [Marker.actor, Agent.within, Agent.cta?]

theorem Marker.access_word {w c k n kind p mode} {m : Marker}
    (readOrWrite : (kind,p,mode) ∈ (m.event w c k n).accesses) : p = m.word w c := by
  cases m <;> simp [Marker.event, Marker.word, RegionHandoff.ctaEntry, RegionHandoff.threadEntry, RegionHandoff.threadExit, RegionHandoff.ctaExit,
    Event.accesses, Bump.accesses, SignalOp.kind] at * <;> aesop

/-- Any two actual marker accesses to the same word come from the same CTA,
including when the two CTAs have different pids on the same rank. -/
theorem sameCta_of_shared_access {w : Words} (sep : w.Separated)
    {c d k n k' n' a b first last p mode mode'}
    (h : (first,p,mode) ∈ (Marker.event a w c k n).accesses)
    (h' : (last,p,mode') ∈ (Marker.event b w d k' n').accesses) :
    c = d ∧ (a.actor c).within (.cta c) ∧ (b.actor d).within (.cta c) := by
  have eq := (Marker.access_word h).symm.trans (Marker.access_word h')
  have same : c = d := by
    cases a <;> cases b <;> simp only [Marker.word] at eq <;>
      first | exact sep.entry_injective eq | exact sep.exit_injective eq
            | exact (sep.distinct _ _ eq).elim | exact (sep.distinct _ _ eq.symm).elim
  subst d
  exact ⟨rfl, a.within c, b.within c⟩

end VeriTile.Dist.Frontend.RegionHandoff
