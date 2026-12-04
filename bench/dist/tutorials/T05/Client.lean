import bench.dist.tutorials.T05.Kernels
import VeriTile.Interp.Carrier.FPValue
import VeriTile.Interp.Carrier.Float
import VeriTile.Interp.Reflect
import VeriTile.Meta.StatementAudit

namespace VeriTile.Bench.T05
open VeriTile.Dist VeriTile.Triton VeriTile.Dist.Frontend.TritonDist

private noncomputable def events (args : LaunchArgs) (pc : Cursor) (s : BlockState) :
    Nat → Option (List (Event × List Event))
  | 0 => do
    guard (← pc.prepare args s).next.isNone
    return []
  | fuel + 1 => do
    let ready ← pc.prepare args s
    let (g, rest) ← ready.next
    guard g.readLane.isNone
    return (g.head.event, g.tail.map (·.event)) :: (← events args rest ready.evaluated.state fuel)

private def laneArgs (r t : Nat) (flags : RegionName := "flags") : LaunchArgs where
  agent := .thread ⟨r,[0]⟩ 0 t
  numRanks := 2
  symmetric := fun _ => Bool.true
  signalRegion := fun a => if a.region = flags then some .int32 else none
  waitReading := .eq
  order := fun _ _ => Equiv.refl _
  wholeCta := Bool.false
  threadCount := 128

set_option maxRecDepth 12000 in
/-- T05 launches one CTA with four warps. Each participating lane exchanges
system CAS words with its own peer, then joins the entire 128-lane CTA. -/
theorem activeK11 (r t : Fin 2) :
    let c : Cta := ⟨r,[0]⟩
    let send : Counter := .word ⟨.global t,"flags",r⟩
    let recv : Counter := .word ⟨.global r,"flags",t⟩
    events (laneArgs r t) (barrierAt "flags" r r 2).start default 4 =
      some [(.wait send .eq 0 (.atomic .sys .relaxed), [.bump ⟨send,.set,1,.atomic .sys .release⟩]),
            (.wait recv .eq 1 (.atomic .sys .acquire), [.bump ⟨recv,.set,0,.atomic .sys .relaxed⟩]),
            (.bump ⟨.phase c 0,.add,1,.atomic .cta .release⟩, []),
            (.wait (.phase c 0) .ge 128 (.atomic .cta .acquire), [])] := by
  fin_cases r <;> fin_cases t <;> rfl'

set_option maxRecDepth 12000 in
theorem inactiveK11 :
    events (laneArgs 0 127) (barrierAt "flags" 0 0 2).start default 2 =
      some [(.bump ⟨.phase ⟨0,[0]⟩ 0,.add,1,.atomic .cta .release⟩, []),
            (.wait (.phase ⟨0,[0]⟩ 0) .ge 128 (.atomic .cta .acquire), [])] := by rfl'

#axiomsClean ringAt
#axiomsClean barrierAt
#axiomsClean activeK11
#axiomsClean inactiveK11

open VeriTile.Interp
private def ringSample := ringAt "scatter" "out" 1 8 0 3 1 8
reflect_kernel ringSample

private def sampleState : State Float where
  init r i := .mk .bf16 (if r == "scatter" then (i/8+1).toFloat else 19)
  pids _ := 0
  numPids _ := 1
  undef d _ _ := FP.Structural.defaultValue d

/-- Eight exactly representable output sums and an untouched sentinel.
The binary64 carrier checks the address/control path on these exact values. -/
private def observation : Option (List Float) := do
  let result ← interp Binary64.algebra ringSample.mirror sampleState
  return (List.range 9).map fun i => (result.read "out" i).read .bf16

#guard observation == some [6,6,6,6,6,6,6,6,19]

-- The checked single-format runner declines this reflected descriptor kernel.
#guard !(FPValue.admits .bf16 ringSample.mirror)

private def word (n : Int) := FP.round .bf16 .ieeeValue n
private def roundedSum (a b c : Int) :=
  (FP.add .ieeeValue (FP.add .ieeeValue (word a) (word b)) (word c)).raw

-- The signed model's exact sum is one in all rotations. Explicit BF16
-- addition rounds 256 + 1 back to 256 before the last subtraction.
#guard roundedSum 1 (-256) 256 == (word 1).raw
#guard roundedSum (-256) 256 1 == (word 1).raw
#guard roundedSum 256 1 (-256) == (word 0).raw
end VeriTile.Bench.T05
