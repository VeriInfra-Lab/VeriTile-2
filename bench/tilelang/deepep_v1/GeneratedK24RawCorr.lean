import bench.tilelang.deepep_v1.GeneratedK24Sim

/-!
# K24: the raw final memory and its `ctrlNat` image (#2597, round 25, UNSIGNED)

`GeneratedK24Sim.k24Wrap_k26_on_ctrlNat` runs `#2613`'s hand K26 from the `ctrlNat` image of
K24's final memory, and `k24_upToZero_not_k26ChannelZero` shows the raw final memory fails that
hand premise. This module states how the two start memories correspond, for every complete run of
the wrapper and of the generated launch:

- they agree in `numRanks`, `context` and every cell that is no hand control word;
- on each hand control word the raw memory holds the int32 zero (it reads as the `int` 0 and as
  no `nat`), and the image holds the hand zero `.of .nat 0`;
- the raw memory is a fixed function of the image: `ctrlZero C N (ctrlNat N f.mem) = f.mem`.

This is the start relation a generated K26 launch, which reads the control words as int32, would
need. That launch is not on main, so no K26 run from the raw memory is related to a hand K26 run
here; that run-level simulation is K26's.
-/

namespace VeriTile.Bench.DeepEP.GeneratedK24RawCorr
open VeriTile.Dist VeriTile.TileLang VeriTile.TileLang.Scale
open VeriTile.Bench.DeepEP.GeneratedK24 VeriTile.Bench.DeepEP.GeneratedK24Patched
open VeriTile.Bench.DeepEP.GeneratedK24Sim
open VeriTile.Bench.TileScaleDeepEPV1.NotifyRepairContract

open Classical in
/-- UNSIGNED (round 25). Writes the int32 zero on every hand control word and keeps every other
cell, `numRanks` and `context`. -/
noncomputable def ctrlZero (C N : Nat) (m : DistState) : DistState :=
  { m with cell := fun p => if IsChannelCtrlAddr N p then zeroCell C N 0 "channel_start_offset"
                           else m.cell p }

/-- UNSIGNED (round 25). **Raw final memory versus its `ctrlNat` image, for the wrapper.** Every
complete run of `k24WrapLaunch` from `σ` ends in a memory `f.mem` such that `ctrlNat N f.mem`
(the K26 start of `k24Wrap_k26_on_ctrlNat`) agrees with `f.mem` in `numRanks`, `context` and off
the hand control words; on each hand control word `f.mem` reads as the `int` 0 and as no `nat`,
while the image holds `.of .nat 0`; and `ctrlZero` maps the image back to `f.mem`. -/
theorem k24Wrap_raw_ctrlNat_corr (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) (hC : 0 < C)
    (hw : NumRanksCells env.cells) {σ : DistState} (hnum : σ.numRanks = N) {sched : Schedule}
    {f : Config (K24RPC v env σ₀ C N)}
    (run : Run (k24WrapLaunch v env σ₀ C N) ((k24WrapLaunch v env σ₀ C N).initial σ) sched f)
    (hc : Complete f) :
    (ctrlNat N f.mem).numRanks = f.mem.numRanks ∧ (ctrlNat N f.mem).context = f.mem.context ∧
    (∀ p, ¬ IsChannelCtrlAddr N p → (ctrlNat N f.mem).cell p = f.mem.cell p) ∧
    (∀ s d : Fin N, ∀ slot : Fin 4,
      (f.mem.cell (ctrlAddr s.val d.val slot)).readAs .int = some (0 : Int) ∧
      (f.mem.cell (ctrlAddr s.val d.val slot)).readAs .nat = none ∧
      (ctrlNat N f.mem).cell (ctrlAddr s.val d.val slot) = .of .nat 0) ∧
    ctrlZero C N (ctrlNat N f.mem) = f.mem := by
  obtain ⟨-, -, -, -, -, hz⟩ := k24Wrap_post_upToZero v env hN hσ hcount hC hw hnum run hc
  refine ⟨rfl, rfl, fun _ hp => ctrlNat_off hp, fun s d slot => ?_, ?_⟩
  · rw [ctrlNat_on ⟨s, d, slot, rfl⟩, hz s d slot, natOfIntCell_zeroCell]
    exact ⟨rfl, rfl, rfl⟩
  · have hcell : ∀ p, (ctrlZero C N (ctrlNat N f.mem)).cell p = f.mem.cell p := by
      intro p
      by_cases hp : IsChannelCtrlAddr N p
      · obtain ⟨s, d, slot, rfl⟩ := hp
        have hp : IsChannelCtrlAddr N (ctrlAddr s.val d.val slot) := ⟨s, d, slot, rfl⟩
        simp only [ctrlZero]
        rw [if_pos hp]
        exact (hz s d slot).symm
      · simp only [ctrlZero, if_neg hp, ctrlNat_off hp]
    have ext : ∀ m m' : DistState, m.numRanks = m'.numRanks → m.cell = m'.cell →
        m.context = m'.context → m = m' := by
      rintro ⟨a, b, c⟩ ⟨a', b', c'⟩ h1 h2 h3
      simp only at h1 h2 h3
      subst h1 h2 h3
      rfl
    exact ext _ _ rfl (funext hcell) rfl

/-- UNSIGNED (round 25). **The same correspondence for a complete run of the generated launch**
`genK24PLaunch`, through `k24GenU_to_wrap_sim`: the final memory and its `ctrlNat` image (the K26
start of `k24Gen_k26_on_ctrlNat`) differ only on the hand control words, where the raw memory
holds the int32 zero and the image the hand zero, and `ctrlZero` maps the image back. -/
theorem k24Gen_raw_ctrlNat_corr (v : Nat) (env : Dist.Launch Unit) {σ₀ : DistState} {C N : Nat}
    (hN : N < int32Limit) (hσ : σ₀.numRanks = N) (hcount : 128 * N < 2 ^ 31) (hC : 0 < C)
    (hw : NumRanksCells env.cells) {σ : DistState} (hnum : σ.numRanks = N) {sched : Schedule}
    {f' : Config (Except String Cursor)}
    (run : Run (genK24PLaunch (plan128 v) env σ₀ C N)
      ((genK24PLaunch (plan128 v) env σ₀ C N).initial σ) sched f') (hc : Complete f') :
    (ctrlNat N f'.mem).numRanks = f'.mem.numRanks ∧ (ctrlNat N f'.mem).context = f'.mem.context ∧
    (∀ p, ¬ IsChannelCtrlAddr N p → (ctrlNat N f'.mem).cell p = f'.mem.cell p) ∧
    (∀ s d : Fin N, ∀ slot : Fin 4,
      (f'.mem.cell (ctrlAddr s.val d.val slot)).readAs .int = some (0 : Int) ∧
      (f'.mem.cell (ctrlAddr s.val d.val slot)).readAs .nat = none ∧
      (ctrlNat N f'.mem).cell (ctrlAddr s.val d.val slot) = .of .nat 0) ∧
    ctrlZero C N (ctrlNat N f'.mem) = f'.mem := by
  obtain ⟨f, r, hm, hcc⟩ := k24GenU_to_wrap_sim v env σ₀ C N hN hσ run
  rw [show f'.mem = f.mem from (congrArg Machine.mem hm).symm]
  exact k24Wrap_raw_ctrlNat_corr v env hN hσ hcount hC hw hnum r (hcc hc)

#axiomsClean k24Wrap_raw_ctrlNat_corr
#axiomsClean k24Gen_raw_ctrlNat_corr

#print axioms k24Wrap_raw_ctrlNat_corr
#print axioms k24Gen_raw_ctrlNat_corr

-- Client trust print of the signed row 478 (owner list 87 item 3).
/--
info: Trust assumptions used by k24_wrap_claim:
  none
-/
#guard_msgs in
#print_trust_assumptions k24_wrap_claim

end VeriTile.Bench.DeepEP.GeneratedK24RawCorr
