import VeriTile.TileLang.Scale.BoundRanks
import VeriTile.TileLang.Ops.GemmSupportConservative
import VeriTile.Meta.StatementAudit

/-! #2804 tests: `Scale.bindLaunchR` binds the world size `MemCut.ranksName` for peer operands.

- **Green.** On a two-rank launch, the start cursor of `bindLaunch` has no world size, so
  `MemCut.ranksOf` and the peer operand `dst_pe = 1` fail with `peer access needs the world size`;
  the start cursor of `bindLaunchR` reads world size 2 and moves the address to rank 1.
- **RED.** Arguments whose world size differs from the state's are refused at the start; a cursor
  bound with world size 1 refuses the same peer operand (`peer rank outside world size`). -/

namespace VeriTile.Tests.TileScaleBoundRanks
open Lean VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Scale

/-- Rank 0 of two, grid `[2]` with binder `bx`, CTA 1, thread 5 of 256, one capture. -/
def args : ScaleArgs :=
  { rank := 0, numRanks := 2, cta := ⟨0, [1]⟩, grid := [2], binders := [`bx],
    threads := [256, 1, 1], threadCoord := [5, 0, 0], support := Ops.supportConservative,
    consts := [(`n, .integer 7)] }

def state2 : DistState := { DistState.single default with numRanks := 2 }

/-- A global address on rank 0, the source of a peer access. -/
def src : Addr := ⟨.global 0, ⟨"buf"⟩, 3⟩

#guard args.valid
#guard args.threadAgent.rankOf == 0

noncomputable def participants : Agent → Option ScaleArgs := fun t =>
  if t = args.threadAgent then some args else none

theorem participants_self : participants args.threadAgent = some args := if_pos rfl

theorem initialCursor_ok : ∃ p, args.initialCursor state2 [] [] none = .ok p := ⟨_, rfl⟩

/-- **Green.** The peer operand `1` fails on `bindLaunch`'s start cursor and resolves to rank 1 on
`bindLaunchR`'s. -/
theorem launch_peer (env : Dist.Launch Unit) :
    (∃ q, (bindLaunch participants (threadLaunch env state2 participants [] [])).start
          args.threadAgent = some (.ok q) ∧
        MemCut.ranksOf q.names = .error "peer access needs the world size" ∧
        MemCut.peer args.threadAgent q.names src (some 1) =
          .error "peer access needs the world size") ∧
    (∃ q, (bindLaunchR participants (threadLaunch env state2 participants [] [])).start
          args.threadAgent = some (.ok q) ∧
        MemCut.ranksOf q.names = .ok 2 ∧
        MemCut.peer args.threadAgent q.names src (some 1) = .ok { src with space := .global 1 }) := by
  rw [bindLaunch_start _ _ participants_self, bindLaunchR_start _ _ participants_self,
    threadLaunch_start participants_self]
  exact ⟨⟨_, rfl, rfl, rfl⟩, ⟨_, rfl, rfl, rfl⟩⟩

/-- The general lemmas apply to this launch: the bound world size is the state's. -/
theorem launch_ranksOf (env : Dist.Launch Unit) {p : Cursor}
    (hp : args.initialCursor state2 [] [] none = .ok p) :
    MemCut.ranksOf (p.bindConsts (args.boundConsts ++ [args.ranksConst])).names =
      .ok state2.numRanks :=
  bindLaunchR_ranksOf (L := threadLaunch env state2 participants [] []) participants_self
    (threadLaunch_start participants_self) hp rfl

/-! ## RED -/

def state1 : DistState := DistState.single default

/-- Arguments of world size 2 on a one-rank state are refused at the start. -/
theorem launch_ranks_mismatch (env : Dist.Launch Unit) :
    (bindLaunchR participants (threadLaunch env state1 participants [] [])).start
        args.threadAgent = some (.error "ScaleArgs.numRanks differs from DistState.numRanks") := by
  rw [bindLaunchR_start _ _ participants_self, threadLaunch_start participants_self]; rfl

/-- The same thread in a one-rank world. -/
def args1 : ScaleArgs := { args with numRanks := 1 }

#guard args1.valid

/-- A cursor bound with world size 1 disagrees: it refuses the peer operand `1`. -/
theorem peer_world1 : ∃ q, args1.initialCursor state1 [] [] none = .ok q ∧
    MemCut.peer args1.threadAgent (q.bindConsts (args1.boundConsts ++ [args1.ranksConst])).names
      src (some 1) = .error "peer rank outside world size" := ⟨_, rfl, rfl⟩

#axiomsClean launch_peer
#axiomsClean launch_ranksOf
#axiomsClean launch_ranks_mismatch
#axiomsClean peer_world1
#axiomsClean VeriTile.TileLang.Scale.bindLaunchR_program
#axiomsClean VeriTile.TileLang.Scale.bindLaunchR_start
#axiomsClean VeriTile.TileLang.Scale.bindLaunchR_start_eq_bindLaunch
#axiomsClean VeriTile.TileLang.Scale.bindLaunchR_start_frame
#axiomsClean VeriTile.TileLang.Scale.bindLaunchR_ranksOf

end VeriTile.Tests.TileScaleBoundRanks
