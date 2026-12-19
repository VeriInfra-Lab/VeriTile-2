import bench.tilelang.moe.allgather_group_gemm.Kernels
import VeriTile.Meta.StatementAudit
import VeriTile.Dist.Meta.PrintTrustAssumptions

/-! #289. Complete-run observations of the two-CTA TileScale transcription.
The disjoint D6 input buffers in the common state let the two launches
read different representations of the same fixture. -/

namespace VeriTile.Bench.TileScale.GroupGemm
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Explore

/-- Two gathered rows, and a private 2×2 table of expert weights per rank. -/
def input (t k : Nat) := 2 * t + k + 1
def weight (r e k : Nat) :=
  if r = 0 then (if k = 0 then 2 + e else 1 + e)
  else (if k = 0 then 1 + e else 4 + e)

noncomputable def common : DistState where
  numRanks := 2
  context _ := ⟨fun _ _ _ => none, fun _ _ => 0, fun _ => 2⟩
  cell p :=
    if p.region = "a" then .of .fp16 (some (input (p.offset / 2) (p.offset % 2) : ℝ))
    else if p.region = "b" then
      .of .fp16 (some (weight (if p.space = .global 0 then 0 else 1) (p.offset / 2) (p.offset % 2) : ℝ))
    else if p.region = "ntiles_pad" then .of .int 2
    else if p.region = "tiled_m" ∨ p.region = "sorted_token_ids" then .of .int p.offset
    else if p.region = "expert_ids" then .of .int (1 - (p.offset : Int))
    else initial.cell p

def outputs : List (String × Addr) :=
  [("y00",⟨.global 0,"Y",0⟩), ("y01",⟨.global 0,"Y",1⟩),
   ("y10",⟨.global 1,"Y",0⟩), ("y11",⟨.global 1,"Y",1⟩),
   ("ready0",⟨.global 0,"Ready",1⟩), ("ready1",⟨.global 1,"Ready",0⟩)]

def stale : Observation :=
  [("y00",some 7),("y01",some 0),("y10",some 12),("y11",some 19),
   ("ready0",some 1),("ready1",some 1)]

set_option maxHeartbeats 6000000
set_option maxRecDepth 8000

/-- Complete unreduced search. Five moves on each rank, including the wait. -/
theorem table :
    let r := explore (executable true false) common outputs 10 false
    r.truncated = false ∧ r.finals = [expected] ∧ r.deadlocks = [] := by
  decide +kernel

theorem launch_correct :
    (∃ cs f, Run (launch true false) ((launch true false).initial common) cs f ∧ Complete f) ∧
    ∀ cs f, Run (launch true false) ((launch true false).initial common) cs f →
      Complete f → observe outputs f = expected := by
  obtain ⟨clean, obs, _⟩ := table
  have mem : expected ∈ (explore (executable true false) common outputs 10 false).finals := by
    rw [obs]; simp
  obtain ⟨cs, f, run, fin, _⟩ := explore_sound _ mem
  refine ⟨⟨cs, f, run, fin⟩, fun cs f run fin => ?_⟩
  have hm := explore_complete (executable true false) clean run fin
  rw [obs] at hm
  exact List.mem_singleton.mp hm

/-- A complete run without the peer wait leaves the peer product stale on
rank zero even though both ready words are 1 on return. -/
theorem early_read :
    ∃ cs f, Run (launch false false) ((launch false false).initial common) cs f ∧
      Complete f ∧ observe outputs f = stale := by
  apply explore_sound (executable false false) (fuel := 6) (reduce := false)
  decide +kernel

#axiomsClean launch_correct
#axiomsClean early_read
#print_trust_assumptions launch_correct
#print_trust_assumptions early_read
end VeriTile.Bench.TileScale.GroupGemm
