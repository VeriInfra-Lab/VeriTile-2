import bench.dist.tutorials.T06.K11Offset

/-! Physical placement of the same pinned K11 node-local kernel in T06's
two-node, two-local-rank world. The default keeps the original PE2/PE3
public clients definitionally unchanged. -/
namespace VeriTile.Bench.T06.NativeSite
open VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Tests.E2ReadsFromDetermined (Group)
open private body cuts args from bench.dist.tutorials.T06.K11Offset

class Placement where
  node : Fin 2

instance defaultPlacement : Placement := ⟨1⟩
variable [place : Placement]

def rank (r : Fin 2) : Nat := 2 * place.node.val + r.val
def cta (r : Fin 2) : Cta := ⟨rank r,[0]⟩
def lane (r t : Fin 2) := Agent.thread (cta r) 0 t.val
def word (dst src : Fin 2) : Addr := ⟨.global (rank dst),"flag",src.val⟩
def emit (a : Agent) (e : Event) : Emission := ⟨a,e,.noValue⟩
def send (r t : Fin 2) : Group :=
  (emit (lane r t) (.wait (.word (word t r)) .eq 0 (.atomic .sys .relaxed)),
   [emit (lane r t) (.bump ⟨.word (word t r),.set,1,.atomic .sys .release⟩)])
def recv (r t : Fin 2) : Group :=
  (emit (lane r t) (.wait (.word (word r t)) .eq 1 (.atomic .sys .acquire)),
   [emit (lane r t) (.bump ⟨.word (word r t),.set,0,.atomic .sys .relaxed⟩)])
/-- Both nodes share K11's original launch contract and declaration of the
int32 flag. Only the global CTA rank and current physical thread vary. -/
def argsAt (r : Fin 2) : LaunchArgs := {args r with agent := .cta (cta r)}

def physicalArgs (r : Fin 2) (t : Nat) : LaunchArgs :=
  { argsAt r with agent := .thread (cta r) 0 t, wholeCta := Bool.false, threadCount := 128 }

theorem roster (r : Fin 2) :
    (body r (rank r) "flag").threadArgs (argsAt r) 128 = some ((List.range 128).map (physicalArgs r)) := by
  rcases place with ⟨node⟩; fin_cases node <;> fin_cases r <;> rfl'

theorem typed_flags (r d s : Fin 2) :
    (argsAt r).signalRegion (word d s) = some .int32 ∧
    (argsAt r).signalRegion ⟨.global (rank d),"payload",s.val⟩ = none := ⟨rfl,rfl⟩

noncomputable def physical (r : Fin 2) (t : Nat) (fuel : Nat) : Option (List Group) :=
  cuts (physicalArgs r t) (body r (rank r) "flag").start default fuel

def phase128 (r : Fin 2) (t : Nat) : List Group :=
  let a := Agent.thread (cta r) 0 t
  let c := Counter.phase (cta r) 0
  [(emit a (.bump ⟨c,.add,1,.atomic .cta .release⟩),[]),
   (emit a (.wait c .ge 128 (.atomic .cta .acquire)),[])]

end VeriTile.Bench.T06.NativeSite
