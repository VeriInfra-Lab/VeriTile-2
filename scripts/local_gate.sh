#!/usr/bin/env bash
# The gate of record. Run it in a checkout of the commit under review, with the
# Lean toolchain and the comparator on PATH (scripts/README.md).
#
#   scripts/local_gate.sh [--no-lean] [--parallel-fixed|--serial-fixed] [--status] [--list] [--lane-base=COMMIT]
#
# --no-lean  documents and Python only
# --parallel-fixed  overlap four checks after signed-root preparation (default)
# --serial-fixed    use the previous schedule without private witness and fork checkouts
# --list     print the command list without running it
# --lane-base=COMMIT  coordinator merge lane only: skip fingerprints only on a proved unaffected main-based lane
# --status   post the outcome on the head commit as the status `local-gate`
#            (coordinator; needs push access to VeriInfra-Lab/VeriTile-2)
#
# Prints one line per command with its exit code; exits 0 only if all are 0.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
# The gate checks the frozen tables without any override; a sign-off runs
# check_frozen_base.py with it separately (VeriTile/Staging/README.md).
unset VERITILE_FROZEN_OVERRIDE
# The hosted skip list never applies to the gate (check_frozen_statements.py also refuses it here).
unset VERITILE_HOSTED_SKIP

lean=1 status=0 list=0 fixed=1 lane_base=""
for argument in "$@"; do
  case $argument in
    --no-lean) lean=0 ;;
    --status) status=1 ;;
    --parallel-fixed) fixed=1 ;;
    --serial-fixed) fixed=0 ;;
    --list) list=1 ;;
    --lane-base=*) lane_base=${argument#--lane-base=} ;;
    *) echo "unknown argument: $argument" >&2; exit 2 ;;
  esac
done

# Upstream's dependency-profile test reads TOML with tomllib (Python 3.11 or newer).
profile_python=python3
python3 -c 'import tomllib' 2>/dev/null || profile_python="uv run --no-project --python 3.11 python"
commands=("python3 scripts/check_docs.py"
          "python3 scripts/check_workflows.py"
          "python3 -B -m unittest discover -s scripts -p test_check_workflows.py"
          "python3 -B -m unittest scripts.test_local_gate_report"
          "python3 -B -m unittest scripts.eval.test_mutate"
          "python3 -B -m unittest scripts.eval.test_audit_ets5"
          "python3 scripts/check_ledger_summary.py"
          "python3 -B -m unittest discover -s scripts -p test_check_ledger_summary.py"
          "python3 -B scripts/check_source_trust.py"
          "python3 -B -m unittest discover -s scripts -p test_check_source_trust.py"
          "python3 scripts/census/check_pointer_roots.py --tables"
          "python3 -B scripts/bench/check_host_replay.py"
          "python3 -B scripts/bench/test_check_host_replay.py"
          "python3 -B scripts/bench/test_host_replay_t08.py"
          "python3 -B -m unittest discover -s site/scripts -p test_record_home_demo.py"
          "python3 scripts/transcribe_tilelang_roots.py --check"
          "python3 -B -m unittest scripts.test_transcribe_tilelang_roots"
          "python3 -B scripts/tilelang/check_correspondence_corpus.py"
          "python3 -B -m unittest scripts.tilelang.test_correspondence_corpus"
          "python3 -B -m unittest scripts.test_tilelang_counterparts2"
          "python3 -B scripts/tilelang/check_persistent_placement.py"
          "python3 -B -m unittest scripts.tilelang.test_check_persistent_placement"
          "python3 -B scripts/tilelang/check_use_swizzle_placement.py"
          "python3 -B -m unittest scripts.tilelang.test_check_use_swizzle_placement"
          "python3 scripts/generate_tilelang_surface.py --check"
          "python3 -B -m unittest scripts.test_generate_tilelang_surface"
          "python3 -B -m unittest scripts.test_tilelang_counterparts3"
          "python3 scripts/generate_tilelang_precedence.py --check"
          "python3 scripts/scan_tilelang_instructions.py --check"
          "python3 -B -m unittest scripts.test_scan_tilelang_instructions"
          "python3 -B -m unittest scripts.test_scan_tilelang_emitters"
          "python3 -B -m unittest discover -s scripts -p test_check_docs.py"
          "$profile_python -B -m unittest scripts.test_library_dependency_profile"
          "python3 -B -m unittest scripts.test_fork_replay"
          "python3 -B -m unittest scripts.test_benchmark_assignment"
          "python3 -B -m unittest scripts.test_jit_correspondence"
          "python3 -B -m unittest scripts.test_tilelang_counterparts4"
          "python3 -B bench/dist/moe/all_to_all_vdev_2d_offset/check_sources.py"
          "python3 -B bench/tilelang/moe/all_to_all_vdev_2d_offset/check_sources.py --self-test"
          "python3 -B bench/dist/moe/all_to_all_vdev_2d_offset/check_aligned_indices.py"
          "python3 -B bench/tilelang/deepep_v1_combine/check_sources.py --self-test"
          "python3 -B bench/tilelang/moe/all_to_all_single_2d/check_sources.py"
          "python3 -B -m unittest scripts.test_d2_aligned_repair"
          "python3 -B -m unittest scripts.test_a14_variants"
          "python3 scripts/gen_trust_report.py --check"
          "python3 -B -m unittest scripts.test_gen_trust_report"
          "python3 scripts/check_frozen_base.py"
          "python3 scripts/check_upstream_ports.py"
          "python3 -B -m unittest scripts.test_check_upstream_ports"
          "python3 -B -m unittest scripts.test_exec_private_move"
          "python3 scripts/check_test_sorry.py --sources"
          "python3 scripts/test_trust_kernel_labels.py DocumentedLabels"
          "python3 scripts/check_assumption_citers.py"
          "python3 -B scripts/test_check_assumption_citers.py CitationCheck"
          "python3 scripts/check_forbidden_references.py"
          "python3 -B -m unittest discover -s scripts -p test_check_forbidden_references.py"
          "python3 scripts/check_bench_staging_imports.py"
          "python3 -B -m unittest discover -s scripts -p test_check_bench_staging_imports.py"
          "python3 scripts/check_import_paths.py"
          "python3 -B -m unittest discover -s scripts -p test_check_import_paths.py"
          "python3 scripts/check_counting_edges.py"
          "python3 -B -m unittest discover -s scripts -p test_check_counting_edges.py"
          "python3 scripts/check_sys_transfer_launches.py"
          "python3 -B -m unittest discover -s scripts -p test_check_sys_transfer_launches.py"
          "python3 scripts/check_nbi_quiet.py"
          "python3 -B -m unittest discover -s scripts -p test_check_nbi_quiet.py"
          "python3 scripts/check_concrete_dtype_representable.py"
          "python3 -B -m unittest discover -s scripts -p test_check_concrete_dtype_representable.py"
          "python3 scripts/check_equiv_library_table.py"
          "python3 scripts/check_gelu_formula_sync.py"
          "python3 -B -m unittest discover -s scripts -p test_check_gelu_formula_sync.py"
          "python3 scripts/check_upstream_report_package.py"
          "python3 -B -m unittest discover -s scripts -p test_check_upstream_report_package.py"
          "python3 -B -m unittest discover -s scripts -p test_check_frozen_statements.py"
          "python3 -B -m unittest scripts.test_check_frozen_impact.FrozenImpactTests"
          "python3 scripts/check_moe_coop_launch.py"
          "python3 -B -m unittest discover -s scripts -p test_check_moe_coop_launch.py")
commands+=("python3 scripts/check_version_table.py")
commands+=("python3 -B -m unittest discover -s scripts -p test_check_version_table.py")
commands+=("python3 scripts/check_tilescale_pins.py")
commands+=("python3 -B -m unittest discover -s scripts -p test_check_tilescale_pins.py")
commands+=("python3 scripts/check_ptx_qualifier_vocab.py")
commands+=("python3 -B -m unittest discover -s scripts -p test_check_ptx_qualifier_vocab.py")
commands+=("python3 -B scripts/check_frontend_references.py --self-test")
commands+=("python3 scripts/check_registry_affected_kernels.py")
commands+=("python3 -B -m unittest discover -s scripts -p test_check_registry_affected_kernels.py")
commands+=("python3 -B scripts/check_frontend_coverage.py")
commands+=("python3 -B -m unittest discover -s scripts -p test_check_frontend_coverage.py")
commands+=("python3 -B scripts/check_a8_coverage.py")
commands+=("python3 -B -m unittest discover -s scripts -p test_check_a8_coverage.py")
commands+=("python3 scripts/gen_finding_records.py --check")
commands+=("python3 -B -m unittest discover -s scripts -p test_gen_finding_records.py")
commands+=("python3 -B scripts/check_bench_dist_stmt_surface_subset.py")
commands+=("python3 -B -m unittest discover -s scripts -p test_check_bench_dist_stmt_surface_subset.py")
commands+=("python3 -B bench/equiv/nanogpt_fusion/test_agreement.py")
commands+=("python3 -B bench/equiv/nanogpt_fusion/tilelang/check_source.py")
commands+=("python3 -B experiments/interp_gpu/batches/tilelang-nanogpt-fusion-001/runner.py")
commands+=("python3 -B experiments/interp_gpu/batches/deepep-td-k26-k28-001/runner.py --check")
commands+=("python3 -B experiments/interp_gpu/batches/deepep-td-k26-k28-002/runner.py --check")
commands+=("python3 -B bench/tilelang/moe/all_to_all_vdev_2d_offset_inter_node/check_sources.py --self-test")
commands+=("python3 -B bench/tilelang/moe/all_to_all_vdev_2d_offset_inter_node/test_internode.py")
commands+=("python3 -B bench/equiv/cross_frontend_gemm_softmax/test_agreement.py")
commands+=("python3 -B bench/tilelang/p2p/check_sources.py --self-test")
commands+=("python3 -B bench/tilelang/k13_ring_reduce_tma/check_sources.py --self-test")
commands+=("python3 -B bench/tilelang/k17_ag_gemm/check_sources.py --self-test")
commands+=("python3 -B bench/tilelang/k19_gemm_rs/check_sources.py --self-test")
python_suites=()
python_suites+=("python3 -B -m unittest scripts.tilelang.test_dl74")
python_suites+=("python3 -B -m unittest discover -s scripts/eval -t . -p test_*.py")
for suite in scripts/interp scripts/gpurun scripts/census experiments/interp_gpu/deepep_v1 experiments/interp_gpu/internode_logical experiments/interp_gpu/dist_tutorials; do
  python_suites+=("python3 -B -m unittest discover -s $suite -p test_*.py")
done
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches -p test_v3*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/tutorial-03-06 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/dist-tutorials-002 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/tutorial-04-08 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/moe-coop-launch-001 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/moe-coop-launch-002 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/moe-coop-launch-003 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/fp-controls -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/tilelang-nanogpt-fusion-001 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/deepep-td-k26-k28-001 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/deepep-td-k26-k28-002 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/tutorials-repaired-001 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/d1-receiver-wrap-001 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/moe-a2a-001 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/moe-a2a-002 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/moe-a2a-003 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/moe-a2a-004 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/moe-a2a-inter-node-001 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/moe-reduce-001 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/moe-reduce-002 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/d4-ring-a21-a22-litmus-001 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/d4-ring-a21-a22-litmus-002 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/deepep-barrier-exit-acquire-litmus-001 -p test_*.py")
python_suites+=("python3 -B experiments/interp_gpu/litmus/triton_dist/test_litmus.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/deepep-k23-barrier-exit-acquire-001 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/d6-ag-group-gemm-001 -p test_*.py")
python_suites+=("python3 -B bench/tilelang/moe/allgather_group_gemm/check_sources.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/t08-producer-fixed-001 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches -p test_harness_sweep.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/tilescale-mutants-001 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/t04-fp8-001 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/tilelang-mutants-001 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/tilelang-gemm-sm90-001 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/ks-gemm-rs-001 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/ks-ag-group-gemm-001 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/ks-p2p-001 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/ks-xfe-gemm-rs-t08-001 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/ks-allgather-gemm-001 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/ks-xfe-ag-gemm-t07-001 -p test_*.py")
# Superseded tilescale-moe-xfe-001/test_tilescale_moe_batches.py (pins pre-#2413 tilescale-moe-001 SHAs),
# tilescale-moe-002/test_tilescale_moe_002.py, retired never-requested tilescale-moe-003/test_tilescale_moe_003.py,
# and announced tilescale-moe-004/test_tilescale_moe_004.py (pins pre-#2508 SHAs) are covered by tilescale-moe-005 below.
python_suites+=("python3 -B bench/nanogpt/adamw/tilelang/check_correspondence.py --self-test")
python_suites+=("python3 -B -m unittest discover -s bench/nanogpt/adamw/tilelang -p test_*.py")
python_suites+=("python3 -B bench/nanogpt/cross_entropy/tilelang/check_correspondence.py --self-test")
python_suites+=("python3 -B -m unittest discover -s bench/nanogpt/cross_entropy/tilelang -p test_*.py")
python_suites+=("python3 -B bench/nanogpt/grad_clip/tilelang/check_correspondence.py --self-test")
python_suites+=("python3 -B -m unittest discover -s bench/nanogpt/grad_clip/tilelang -p test_*.py")
python_suites+=("python3 -B bench/nanogpt/check_tilelang_sqrt_correspondence.py --self-test")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/tilelang-nanogpt-sqrt-001 -p test_*.py")
python_suites+=("python3 -B bench/tilelang/examples/elementwise/check_correspondence.py --self-test")
python_suites+=("python3 -B bench/tilelang/examples/reduce/check_correspondence.py")
python_suites+=("python3 -B bench/tilelang/examples/softmax/check_correspondence.py")
python_suites+=("python3 -B bench/tilelang/examples/check_paired_sources.py")
python_suites+=("python3 -B bench/equiv/check_fusion_sources.py")
python_suites+=("python3 -B bench/tilelang/examples/test_paired_gpu.py")
python_suites+=("python3 -B bench/tilelang/overlap/gemm_reducescatter/check_sources.py --sources bench/tilelang/overlap/gemm_reducescatter --self-test")
python_suites+=("python3 -B bench/tilelang/examples/families/test_sources.py")
python_suites+=("python3 -B -m unittest discover -s bench/tilelang/examples/elementwise -p test_*.py")
python_suites+=("python3 -B bench/tilelang/fusedmoe/check_correspondence.py --self-test")
python_suites+=("python3 -B -m unittest discover -s bench/tilelang/fusedmoe -p test_*.py")
python_suites+=("python3 -B bench/nanogpt/attention/tilelang/Forward/check_correspondence.py --self-test")
python_suites+=("python3 -B -m unittest discover -s bench/nanogpt/attention/tilelang/Forward -p test_*.py")
python_suites+=("python3 -B bench/tilelang/overlap/allgather_gemm/check_sources.py --self-test")
python_suites+=("python3 -B -m unittest discover -s bench/tilelang/overlap/allgather_gemm -p test_*.py")
python_suites+=("python3 -B bench/nanogpt/attention/tilelang/Backward/check_correspondence.py --self-test")
python_suites+=("python3 -B -m unittest discover -s bench/nanogpt/attention/tilelang/Backward -p test_*.py")
python_suites+=("python3 -B bench/nanogpt/linear/tilelang/Forward/check_correspondence.py --self-test")
python_suites+=("python3 -B -m unittest discover -s bench/nanogpt/linear/tilelang/Forward -p test_*.py")
python_suites+=("python3 -B bench/nanogpt/linear/tilelang/Backward/check_correspondence.py --self-test")
python_suites+=("python3 -B -m unittest discover -s bench/nanogpt/linear/tilelang/Backward -p test_*.py")
python_suites+=("python3 -B bench/nanogpt/dropout/tilelang/check_correspondence.py --self-test")
python_suites+=("python3 -B -m unittest discover -s bench/nanogpt/dropout/tilelang -p test_*.py")
python_suites+=("python3 -B bench/nanogpt/generate/topk/tilelang/check_correspondence.py --self-test")
python_suites+=("python3 -B bench/nanogpt/generate/sample/tilelang/check_correspondence.py --self-test")
python_suites+=("python3 -B bench/tilelang/examples/logsumexp/check_correspondence.py --self-test")
python_suites+=("python3 -B -m unittest discover -s bench/tilelang/examples/logsumexp -p test_*.py")
python_suites+=("python3 -B bench/tilelang/examples/welford/check_correspondence.py --self-test")
python_suites+=("python3 -B -m unittest discover -s bench/tilelang/examples/welford -p test_*.py")
python_suites+=("python3 -B bench/tilelang/examples/flat_vector_add/check_correspondence.py --self-test")
python_suites+=("python3 -B -m unittest discover -s bench/tilelang/examples/flat_vector_add -p test_*.py")
python_suites+=("python3 -B bench/tilelang/examples/float_dtype_add/check_correspondence.py --self-test")
python_suites+=("python3 -B -m unittest discover -s bench/tilelang/examples/float_dtype_add -p test_*.py")
python_suites+=("python3 -B bench/tilelang/examples/adam_update/check_correspondence.py --self-test")
python_suites+=("python3 -B -m unittest discover -s bench/tilelang/examples/adam_update -p test_*.py")
python_suites+=("python3 -B bench/tilelang/examples/float_dtype_softmax/check_correspondence.py --self-test")
python_suites+=("python3 -B -m unittest discover -s bench/tilelang/examples/float_dtype_softmax -p test_*.py")
python_suites+=("python3 -B bench/tilelang/examples/fused_layernorm/check_correspondence.py --self-test")
python_suites+=("python3 -B -m unittest discover -s bench/tilelang/examples/fused_layernorm -p test_*.py")
python_suites+=("python3 -B bench/tilelang/tutorials/T04_local/check_correspondence.py --self-test")
python_suites+=("python3 -B -m unittest discover -s bench/tilelang/tutorials/T04_local -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/litmus/tilelang -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/litmus-tilelang-001 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/litmus-tilescale-001 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/litmus-tilescale-002 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/tilelang-examples-001 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/tilelang-examples-triton-001 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/tilelang-examples-agree-001 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/tilelang-examples-w2-001 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/tilelang-examples-w2-triton-001 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/tilelang-examples-w2-agree-001 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches -p test_modules_json_pins.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/ks-gemm-rs-002 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/ks-gemm-rs-003 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/ks-gemm-rs-004 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/ks-allgather-gemm-002 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/ks-ag-group-gemm-002 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/tilescale-moe-005 -p test_*.py")
python_suites+=("python3 -B experiments/interp_gpu/batches/tilescale-d1-all2all-001/harness.py --check")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/tilescale-d1-all2all-001 -p test_*.py")
# Superseded tilescale-moe-ar-001 (#2486, immutable; pins pre-#2508 moe_reduce_ar.py SHA-256) is replaced by
# tilescale-moe-ar-002 below following the #2413 precedent.
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/tilescale-moe-ar-002 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/tilescale-t01-notify-wait-001 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/tilescale-t02-allgather-001 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/tilescale-t03-push1d-001 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/tilescale-t03-push2d-001 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/tilescale-t04-all2all-001 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/tilescale-t05-ring-reduce-001 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/tilescale-t05-cas-barrier-001 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/tilescale-t07-k18-p2p-put-001 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/tilescale-t08-k20-inter-node-p2p-001 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/tilescale-t08-k21-add-continuous-001 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/tilescale-t06-k12-p2p-001 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/tilescale-t06-k12-p2p-002 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/tilescale-t06-k14-ring-nontma-001 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/tilescale-t06-k14-ring-nontma-002 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/tilescale-t06-k14-ring-nontma-003 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/tilescale-t06-k15-barrier-001 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/tilescale-t06-k16-barrier-once-001 -p test_*.py")
python_suites+=("python3 -B experiments/interp_gpu/batches/deepep-k22-clear-barrier-001/harness.py --check")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/deepep-k22-clear-barrier-001 -p test_*.py")
python_suites+=("python3 -B experiments/interp_gpu/batches/deepep-elect-lane-litmus-001/harness.py --check")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/deepep-elect-lane-litmus-001 -p test_*.py")
python_suites+=("python3 -B experiments/interp_gpu/batches/deepep-namedbar-id-001/harness.py --check")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/deepep-namedbar-id-001 -p test_*.py")
python_suites+=("python3 -B experiments/interp_gpu/batches/deepep-syncwarp-001/harness.py --check")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/deepep-syncwarp-001 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/tilelang-examples-w2-002 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/tilelang-examples-w2-triton-002 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/tilelang-examples-w2-agree-002 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/v3-nanogpt-fusion-001 -p test_*.py")
# Superseded t06-fallback-barrier-001 (#2532) and t06-ring-nontma-001 (#2533) are left untouched
# and covered by the -002 suites below (timeout_s: 900 per test, #2413 precedent).
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/t06-fallback-barrier-002 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/t06-ring-nontma-002 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/tilelang-l71-flat-vector-add-001 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/tilelang-l71-float-dtype-add-001 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/tilelang-l71-adam-update-001 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/tilelang-l71-float-dtype-softmax-001 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/tilelang-l71-fused-layernorm-001 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/tilelang-l71-fused-layernorm-002 -p test_*.py")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/tilelang-examples-l71-triton-001 -p test_*.py")
python_suites+=("python3 -B experiments/interp_gpu/batches/t08-k20-put-scatter-001/runner.py --check")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/t08-k20-put-scatter-001 -p test_*.py")
python_suites+=("python3 -B experiments/interp_gpu/batches/t08-k20-put-scatter-002/runner.py --check")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/t08-k20-put-scatter-002 -p test_*.py")
python_suites+=("python3 -B experiments/interp_gpu/batches/td-deepep-dispatch-001/runner.py --check")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/td-deepep-dispatch-001 -p test_*.py")
python_suites+=("python3 -B experiments/interp_gpu/batches/tilelang-t04-k5-ceil-div-001/runner.py --check")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/tilelang-t04-k5-ceil-div-001 -p test_*.py")
python_suites+=("python3 -B experiments/interp_gpu/batches/tilelang-t04-k7-gather-index-001/runner.py --check")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/tilelang-t04-k7-gather-index-001 -p test_*.py")
python_suites+=("python3 -B experiments/interp_gpu/batches/tilelang-t04-k9-dequant-001/runner.py --check")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/tilelang-t04-k9-dequant-001 -p test_*.py")
python_suites+=("python3 -B experiments/interp_gpu/batches/tilelang-t04-k8-quant-001/runner.py --check")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/tilelang-t04-k8-quant-001 -p test_*.py")
python_suites+=("python3 -B bench/equiv/softmax_fusion/check_source.py")
python_suites+=("python3 -B experiments/interp_gpu/batches/tilescale-ddp-allreduce-compile-001/harness.py --check")
python_suites+=("python3 -B -m unittest discover -s experiments/interp_gpu/batches/tilescale-ddp-allreduce-compile-001 -p test_*.py")
# Commands the full gate runs in its bounded pool besides the #969 group (#1456); `lean` marks a Lean reader.
declare -A pooled=()
if [ "$lean" = 0 ]; then
  commands+=("${python_suites[@]}")
  commands+=("python3 -B -m unittest discover -s scripts/equiv -p test_*.py")
else
  # Class A (#1456): checks that run no Lean and no lake build, read no .lake and write no source. They run
  # first, in the pool, longest first; the tree check after them is the first serial command.
  commands=("python3 -B -m unittest discover -s scripts -p test_check_implicit_region_exceptions.py"
            "python3 scripts/check_implicit_region_exceptions.py"
            "python3 scripts/check_moe_control_sources.py"
            "python3 scripts/check_a14_lane_source_text.py"
            "python3 -B bench/nanogpt/embedding/triton/test_source.py -v"
            "python3 bench/dist/moe/moe_reduce_rs/check_sources.py"
            "python3 -B bench/dist/moe/moe_reduce_rs/Proofs/check_host_rounds.py"
            "python3 bench/dist/moe/allgather_group_gemm/check_sources.py"
            "python3 bench/dist/moe/all_to_all_single_2d/check_sources.py"
            "python3 bench/dist/tutorials/T02/check_sources.py"
            "python3 bench/dist/p2p/check_sources.py"
            "python3 bench/dist/tutorials/T03/check_host_banks.py"
            "python3 -B bench/dist/tutorials/T03/test_chunked_polling.py"
            "python3 bench/dist/tutorials/T06/check_local_sources.py"
            "python3 bench/dist/tutorials/T06/check_world_deletion.py"
            "python3 bench/dist/tutorials/T06/check_sources.py"
            "python3 -B bench/dist/tutorials/T06/test_native_rounds.py"
            "python3 bench/dist/tutorials/T07/check_sources.py --correspondence"
            "python3 bench/dist/tutorials/T08/check_mesh_host.py"
            "python3 bench/dist/tutorials/T08/check_ring_reuse.py"
            "python3 bench/dist/tutorials/T08/check_ring_reuse_n4.py"
            "python3 -B scripts/bench/generate_jit_correspondence.py bench/nanogpt/adamw/triton"
            "python3 -B scripts/bench/generate_jit_correspondence.py bench/nanogpt/attention/triton/Forward --check"
            "python3 -B bench/nanogpt/attention/triton/Forward/test_host_launch.py"
            "python3 -B scripts/bench/generate_jit_correspondence.py bench/nanogpt/attention/triton/Backward --check"
            "python3 -B scripts/bench/generate_jit_correspondence.py bench/nanogpt/gelu/triton --check"
            "python3 -B bench/nanogpt/gelu/tilelang/check_correspondence.py --self-test"
            "python3 -B -m unittest discover -s bench/nanogpt/gelu/tilelang -p test_*.py"
            "python3 -B bench/nanogpt/linear/triton/test_source.py"
            "python3 -B scripts/bench/generate_jit_correspondence.py bench/nanogpt/grad_clip/triton --check"
            "python3 -B bench/nanogpt/allreduce/triton_dist/check_sources.py --self-test"
            "python3 -B bench/nanogpt/allreduce/tilescale/check_sources.py --self-test"
            "python3 -B -m unittest discover -s bench/nanogpt/allreduce/tilescale -p test_*.py"
            "python3 -B bench/tilelang/moe/moe_reduce_rs/check_sources.py --self-test"
            "python3 -B bench/tilelang/moe/moe_reduce_ar/check_sources.py --self-test"
            "python3 -B bench/tilelang/deepep_v1/check_sources.py --self-test"
            "python3 -B bench/tilelang/tutorials/T01/check_sources.py --self-test"
            "python3 -B bench/tilelang/tutorials/T02/check_sources.py --self-test"
            "python3 -B bench/tilelang/tutorials/T03/check_sources.py --self-test"
            "python3 -B bench/tilelang/tutorials/T04/check_sources.py --self-test"
            "python3 -B bench/tilelang/tutorials/T05/check_sources.py --self-test"
            "python3 -B bench/tilelang/tutorials/T07/check_sources.py --self-test"
            "python3 -B bench/tilelang/tutorials/T08/check_sources.py --self-test"
            "python3 -B scripts/bench/generate_jit_correspondence.py bench/nanogpt/cross_entropy/triton --check"
            "python3 -B scripts/bench/generate_jit_correspondence.py bench/nanogpt/generate/topk/triton --check"
            "python3 -B scripts/bench/generate_jit_correspondence.py bench/nanogpt/generate/sample/triton --check"
            "python3 -B bench/nanogpt/residual/tilelang/test_residual.py --self-test"
            "python3 -B bench/nanogpt/layernorm/tilelang/check_correspondence.py --self-test"
            "python3 -B bench/nanogpt/layernorm/tilelang/test_kernels.py"
            "python3 -B bench/nanogpt/embedding/tilelang/check_correspondence.py --self-test"
            "python3 -B bench/nanogpt/embedding/tilelang/test_kernels.py"
            "python3 -B scripts/bench/generate_jit_correspondence.py bench/nanogpt/dropout/triton --check"
            "python3 -B -m unittest discover -s bench/nanogpt/dropout/triton -p test_*.py"
            "${commands[@]}")
  for command in "${commands[@]}"; do pooled["$command"]=1; done
  # A pooled check that wrote a file, or a probe that left one behind, fails here (#1456).
  commands+=("bash scripts/check_tree_clean.sh")
  # First materialize all signed roots and interpreter executables, then
  # snapshot the judge before anything may build additional modules (#969).
  commands+=("bash scripts/check-core-examples.sh"
             "lake build VeriTileDist VeriTileTileLang VeriTileInterp VeriTileEquiv"
             "python3 scripts/prepare_parallel_gate.py"
             "python3 -B -m unittest scripts.test_check_frozen_impact.RealLeanDepsTests"
             "python3 scripts/check_frozen_statements.py"
             "python3 scripts/check_fork_target.py VeriTileDist --replay"
             "bash tests/interp/run_regression.sh"
             # After the fixed checks, mix categories before queuing the remaining replays.
             "uv run --no-project --python 3.11 --with numpy==2.4.6 python -B -m unittest discover -s scripts -p test_fp_*.py"
             "${python_suites[@]}"
             "python3 scripts/check_fork_target.py VeriTileTileLang --replay"
             "bash tests/interp/run_family_a1.sh"
             "python3 scripts/check_fork_target.py VeriTileInterp --replay"
             "python3 scripts/check_fork_target.py VeriTileEquiv --replay"
             "uv run --no-project --python 3.11 --script experiments/interp_gpu/specs/examples/run.py"
             "uv run --no-project --python 3.11 --script tests/interp/check_family_a2.py"
             "uv run --no-project --python 3.11 --script tests/interp/check_family_b1.py"
             "uv run --no-project --python 3.11 --script tests/interp/check_family_b2.py"
             "uv run --no-project --python 3.11 --script tests/interp/check_family_c1.py"
             "uv run --no-project --python 3.11 --script tests/interp/check_family_c2.py"
             "uv run --no-project --python 3.11 --script tests/interp/check_family_tags.py"
             "python3 tests/interp/check_example_mismatches.py"
             "lake env lean --run tests/interp/ReshapeOrder.lean"
             "python3 tests/interp/fixtures/vector_add_cases.py --check"
             "python3 tests/interp/fixtures/tensor_examples.py --check"
             # With --serial-fixed, witness and fork probes run here in the lane.
             "python3 scripts/check_fork_target.py VeriTileStaging"
             "python3 scripts/check_frozen_witnesses.py"
             "python3 -B -m unittest scripts.test_frozen_witnesses"
             "python3 scripts/test_fork_targets.py"
             "bash scripts/check_tree_clean.sh"
             # Fork-owned regression modules that no target gate builds.
             "lake build tests.lean.WhereLiteralDType"
             "lake build tests.lean.SourceProcedureJitFunctions"
             "lake build tests.lean.InterpReflectSmoke"
             "lake build tests.lean.InterpReflectBench"
             "lake build tests.lean.InterpEvalSmoke"
             "lake build tests.lean.InterpAdequacyNeg"
             "lake build tests.lean.InterpBaseNatSub"
             "lake build tests.lean.InterpFloatCarrier"
             "lake build tests.lean.InterpFloatCensus"
             "lake build tests.lean.InterpSymbolic"
             "lake build tests.lean.InterpArraySmoke"
             "lake build tests.lean.dist.MulticastWordView"
             "lake build tests.lean.dist.P2PPutViews"
             "lake build tests.lean.dist.P2PBytes"
             "lake build tests.lean.dist.TritonExtParsing"
             "lake build tests.lean.dist.TritonExtPointerOperands"
             "lake build tests.lean.dist.TritonExtPayloadForms"
             "lake build tests.lean.dist.IndexQueueCells"
             "lake build tests.lean.dist.IndexQueueCellValues"
             "lake build tests.lean.dist.IndexQueueDispatchLoad"
             "lake build tests.lean.dist.IndexQueueSlotRace"
             "lake build tests.lean.dist.IndexQueueCellsClient"
             "lake build tests.lean.dist.IndexQueueWarpOrder"
             "lake build tests.lean.dist.IndexQueueSenderElection"
             "lake build tests.lean.dist.TensorDescriptorSource"
             "lake build tests.lean.dist.T07ConsumerWait"
             "lake build tests.lean.dist.SourceHelperSyntax"
             "lake build tests.lean.InterpBridgeInvariant"
             "lake build tests.lean.InterpBridgeCensus"
             "lake build tests.lean.InterpFPValue"
             "lake build tests.lean.InterpPyExportGuards"
             "uv run --no-project --python 3.11 --script scripts/interp/test_pyexec.py --with-lean"
             "lake build tests.lean.dist.SwizzleSource"
             "lake build tests.lean.dist.JudgmentVariants"
             "lake build tests.lean.dist.TritonExtConstexpr"
             "lake build tests.lean.dist.TritonExtLaunchQuery"
             "lake build tests.lean.dist.TritonExtProfiler"
             "lake build tests.lean.dist.TritonDistSyntax"
             "lake build tests.lean.dist.StateViews"
             "lake build tests.lean.dist.SourceHelpers"
             "lake build tests.lean.dist.WarpPrefixSource tests.lean.dist.WarpPrefixPremise"
             "lake build tests.lean.dist.WarpPremiseC1"
             "lake build tests.lean.dist.LaneSource"
             "lake build tests.lean.dist.D2RepeatedK11"
             "lake build tests.lean.dist.DistProcedures"
             "lake build tests.lean.dist.CheckedLaneScope"
             "lake build tests.lean.dist.WarpStridedPuts"
             "lake build tests.lean.dist.ProcedureHelpers"
             "lake build tests.lean.dist.ElementHelper"
             "lake build tests.lean.dist.MoeCdiv tests.lean.dist.MoeDType tests.lean.dist.MoeReturn bench.dist.moe.ControlKernels bench.dist.GuardedFootprint tests.lean.MetaKernelRfl"
             "lake build tests.lean.dist.PointerCasts"
             "lake build tests.lean.dist.SignalExecution"
             "lake build tests.lean.dist.P2PTransferViews"
             "lake build bench.dist.p2p.Partition bench.dist.p2p.Smoke bench.dist.p2p.Kernels"
             "lake build tests.lean.dist.UnguardedShared"
             "lake build tests.lean.dist.Location"
             "lake build bench.dist.tutorials.T01.Kernels"
             "lake build bench.dist.tutorials.T01.Proofs.Signal"
             "lake build bench.dist.tutorials.T01.Proofs.Output"
             "lake build bench.dist.tutorials.T01.Proofs.Execution"
             "lake build bench.dist.tutorials.T01.Proofs.FirstHandoff"
             "lake build bench.dist.tutorials.T01.Proofs.HandoffExecution"
             "lake build bench.dist.tutorials.T01.Proofs.AppendixRounds"
             "lake build bench.dist.tutorials.T01.Proofs.ConsumerPrefix"
             "lake build bench.dist.tutorials.T01.Proofs.ConsumerHandoff"
             "lake build bench.dist.tutorials.T01.Proofs.ConsumerOutput"
             "lake build bench.dist.tutorials.T01.Proofs.HostSignals"
             "lake build bench.dist.tutorials.T01.Proofs.SourceProgress tests.lean.dist.Tutorial01SourceProgress bench.dist.tutorials.T01.Proofs.FirstWaitRun tests.lean.dist.T01FirstWaitRun"
             "lake build bench.dist.tutorials.T01.Proofs.SourceExit tests.lean.dist.T01SourceExit"
             "lake build bench.dist.tutorials.T01.Proofs.WholeBridge tests.lean.dist.T01WholeBridge"
             "lake build bench.dist.tutorials.T01.Proofs.WholeJudgment tests.lean.dist.T01WholeJudgment"
             "lake build tests.lean.dist.T01SymbolicEntry tests.lean.dist.T01SymbolicRuns"
             "lake build bench.dist.tutorials.T01.Proofs.WholeAppendixCorrespondence tests.lean.dist.T01WholeAppendixCorrespondence"
             "lake build bench.dist.tutorials.T01.Proofs.Retirement"
             "lake build bench.dist.tutorials.T01.Proofs.SecondTurn"
             "lake build bench.dist.tutorials.T01.Proofs.SecondPublish"
             "lake build bench.dist.tutorials.T01.Proofs.SecondCopy"
             "lake build bench.dist.tutorials.T01.Proofs.SecondRetire"
             "lake build bench.dist.tutorials.T01.Proofs.TwoSlot"
             "lake build bench.dist.tutorials.T01.Proofs.Generations"
             "lake build bench.dist.tutorials.T01.Proofs.OriginalLaunch bench.dist.tutorials.T01.Proofs.OriginalRace tests.lean.dist.T01OriginalRace bench.dist.tutorials.T01.Negative"
             "lake build tests.lean.dist.TritonDistShmem"
             "lake build tests.lean.dist.TritonDistLanguageExtra"
             "lake build tests.lean.dist.AtomicUpdateBoundary"
             "lake build tests.lean.dist.TritonDistFrontend"
             "lake build tests.lean.dist.K11CursorLaunch"
             "lake build tests.lean.dist.K11LocalSoundLaunch"
             "lake build tests.lean.dist.K11BarrierSpec"
             "lake build tests.lean.dist.K11Symbolic"
             "lake build tests.lean.dist.K15CursorLaunch"
             "lake build tests.lean.dist.TypedDistributedPointers"
             "lake build tests.lean.dist.TritonDistSignedIntegers"
             "lake build tests.lean.dist.TritonDistAtomicBridge"
             "lake build tests.lean.dist.TritonDistLiftedNodes"
             "lake build tests.lean.dist.TritonDistRegions"
             "lake build tests.lean.dist.RegionHandoffHB"
             "lake build tests.lean.dist.SegmentSlicing"
             "lake build tests.lean.dist.MoEToken"
             "lake build tests.lean.dist.AttentionMerge"
             "lake build tests.lean.dist.SegmentBridge"
             "lake build tests.lean.dist.Exec"
             "lake build tests.lean.Dist.Protocol.OneShotFlag"
             "lake build tests.lean.Dist.Protocol.OneShotFlagAgGemm"
             "lake build tests.lean.Dist.EventInstances"
             "lake build tests.lean.Dist.Litmus"
             "lake build tests.lean.dist.LitmusTileLang"
             "lake build tests.lean.DistExploreTutorial01"
             "lake build tests.lean.DistEvalMutants"
             "lake build tests.lean.DistExplorePutSignal"
             "lake build tests.lean.dist.SegmentFootprint"
             "lake build tests.lean.dist.OfStmtsIndependent"
             "lake build tests.lean.dist.TrustAssumptions"
             "lake build tests.lean.dist.K6FenceProbe"
             "lake build tests.lean.dist.TileLangSyncWitness"
             "lake build tests.lean.dist.TileLangNamedBarrierWitness"
             "lake build tests.lean.TileLangScaleNamedSyncCut"
             "lake build tests.lean.dist.TrustAssumptionDuplicateImports"
             "lake build tests.lean.dist.TrustAssumptionImports"
             "lake build tests.lean.dist.ScopeCheck"
             "lake build tests.lean.TileLangSyntax"
             "lake build tests.lean.FrozenTileLangSyntax"
             "lake build tests.lean.TileLangManualAcceptance"
             "python3 scripts/generate_tilelang_surface.py --check --check-accepted"
             "lake build tests.lean.TileLangPinnedRoots"
             "lake build tests.lean.tilelang.Frontend"
             "lake build VeriTile.TileLang.DSL.Params"
             "python3 scripts/transcribe_tilelang_roots.py --check-typed"
             "lake build tests.lean.TileLangPrecedence"
             "lake build tests.lean.TileLangLower"
             "lake build tests.lean.TileLangTransfer"
             "lake build tests.lean.TileLangParams"
             "lake build tests.lean.TileLangCounterparts"
             "lake build tests.lean.TileLangAlloc"
             "lake build tests.lean.TileLangExpr"
             "lake build tests.lean.TileLangScalarPaths"
             "lake build tests.lean.TileLangLoops"
             "lake build tests.lean.TileLangTileOps"
             "lake build tests.lean.TileLangExec"
             "lake build tests.lean.TileLangExecFootprint"
             "lake build tests.lean.TileScaleCursorNested"
             "lake build tests.lean.TileScaleCursorMetaWorker"
             "lake build tests.lean.TileScaleCursorMetaWorkerExt"
             "lake build tests.lean.TileScaleNestedLaunchAt"
             "lake build tests.lean.TileScaleBoundConsts"
             "lake build tests.lean.TileScaleBoundDynamic"
             "lake build tests.lean.TileScaleBoundRanks"
             "lake build tests.lean.TileScaleCursorLoop"
             "lake build tests.lean.TileScaleVectorizedDesugar"
             "lake build tests.lean.TileScaleLaunchP3P5"
             "lake build tests.lean.TileScaleLaunchP5Gaps"
             "lake build tests.lean.TileScaleUnifiedLaunch"
             "lake build tests.lean.TileScaleClearedRowsGuard"
             "lake build tests.lean.TileScaleCursorLoopCellHeader"
             "lake build tests.lean.TileScaleStepScoped"
             "lake build tests.lean.TileScaleBlockSendScoped"
             "lake build tests.lean.TileScaleCursorWhile"
             "lake build tests.lean.TileScaleWarpOps"
             "lake build tests.lean.TileScaleShuffleElect"
             "lake build tests.lean.TileScaleThreadReturn"
             "lake build tests.lean.TileScaleThreadReturnLaunch"
             "lake build tests.lean.TileScaleScalarRewrite"
             "lake build tests.lean.TileScaleCastRewrite"
             "lake build tests.lean.TileScaleLoopControl"
             "lake build tests.lean.TileScaleLaunchRewrite"
             "lake build tests.lean.TileScaleScalarAlloc"
             "lake build tests.lean.TileScaleMemCutFresh"
             "lake build tests.lean.TileScaleWarpShuffle"
             "lake build tests.lean.TileScaleWalkFacts"
             "lake build tests.lean.TileScaleWarpSyncCut"
             "lake build tests.lean.TileScalePutBlockCutMeta"
             "lake build tests.lean.TileScaleCursorGetBlock"
             "lake build tests.lean.TileScaleBlockTransferProgram"
             "lake build tests.lean.TileScaleUint32GuardCut"
             "lake build tests.lean.TileScaleUint32StoreCut"
             "lake build tests.lean.TileScaleCursorFenceSys"
             "lake build tests.lean.TileScaleCursorGetWarp"
             "lake build tests.lean.TileScaleCursorPeerCopy"
             "lake build tests.lean.TileScaleGetBlockRaceAndLoop"
             "lake build tests.lean.TileScaleCursorMultimem"
             "lake build tests.lean.TileScaleLocalNormalCopy"
             "lake build tests.lean.TileScaleWalkFootprintExtra"
             "lake build tests.lean.TileScaleKernelLoweredAllocs"
             "lake build tests.lean.TileScalePreludeMax"
             "lake build tests.lean.TileScaleArgs"
             "lake build tests.lean.TileLangSync"
             "lake build tests.lean.tilelang.PinnedCounterparts2"
             "lake build tests.lean.TileLangMacro"
             "lake build tests.lean.TileLangErase"
             "lake build tests.lean.TileLangEraseGemm"
             "lake build tests.lean.TileLangMultiVersionPipeline"
             "lake build tests.lean.TileLangUseSwizzle"
             "lake build tests.lean.TileLangPersistent"
             "lake build tests.lean.TileLangParallel"
             "lake build tests.lean.TileLangCopy"
             "lake build tests.lean.TileLangGemm"
             "lake build tests.lean.TileLangGemmSupportSm90"
             "lake build tests.lean.TileLangReduce"
             "lake build tests.lean.TileLangAtomic"
             "lake build tests.lean.tilelang.A5SignWitnesses"
             "lake build tests.lean.tilelang.counterparts.LayerNorm"
             "lake build tests.lean.tilelang.ScaleMem"
             "lake build tests.lean.tilelang.ScaleMultimem"
             "lake build tests.lean.tilelang.ScaleFrontend"
             "lake build tests.lean.tilelang.NoncoherentCheck"
             "lake build TileScaleMoEReduceRS"
             "lake build TileScaleAllToAllSingle2D tests.lean.tilelang.TileScaleAllToAllSingle2D"
             "lake build TileScaleAllToAllSingle2DProof"
             "lake build TileScaleTutorials"
             "lake build tests.lean.GridAtomicVacuity"
             "lake build tests.lean.DSLKeywords tests.lean.GapPolicy"
             "lake build tests.lean.dist.CountMonotoneVacuous"
             "lake build tests.lean.dist.NonWordObservation"
             "lake build tests.lean.dist.StepCommAbstractWriter tests.lean.dist.StepCommUnreachableStart"
             "lake build tests.lean.dist.StepCommDelivery"
             "lake build tests.lean.dist.StepCommSim"
             "lake build tests.lean.dist.AtomicSetRuns tests.lean.dist.FetchAddObservation tests.lean.dist.CanonicalRefutations tests.lean.dist.UnobservedRMWDet tests.lean.equiv.EquivSpecStubs tests.lean.equiv.JudgmentClients tests.lean.equiv.JudgmentBlindNat tests.lean.equiv.JudgmentBlindFp32"
             "lake build tests.lean.Dist.Reduction"
             "lake build tests.lean.dist.ReductionOrderPrototype"
             "lake build tests.lean.Dist.Protocol.AtomicAccumulate"
             "lake build tests.lean.equiv.SegmentCongruence tests.lean.equiv.CrossFrontendSegments tests.lean.equiv.CrossFrontend tests.lean.equiv.GridTiles"
               "lake build tests.lean.equiv.FrozenSingle tests.lean.dist.FrozenMoE tests.lean.dist.FrozenDist tests.lean.dist.FrozenStepComm tests.lean.dist.FrozenSegments tests.lean.dist.FrozenWait tests.lean.dist.FrozenAccessSymm tests.lean.dist.FrozenCollectives tests.lean.dist.StepCommCanonicalClient"
             "lake build tests.lean.equiv.CellJudgment tests.lean.equiv.FrozenLaws"
             "lake build tests.lean.equiv.WrongSoftmax tests.lean.equiv.OverlapSameRank"
             "lake build bench.equiv.ag_gemm_overlap.SeqLaunch bench.equiv.ag_gemm_overlap.SeqProof bench.equiv.ag_gemm_overlap.Equiv bench.equiv.ag_gemm_overlap.T07ChunkedLink tests.lean.equiv.AgGemmOverlap tests.lean.equiv.T07ChunkedOverlap"
             "lake build EquivSoftmaxFusion tests.lean.equiv.SoftmaxFusion"
             "lake build EquivLayerNormFusion"
             "lake build EquivGemmRsOverlap tests.lean.equiv.GemmRsOverlap"
             "lake build EquivGemmSplitK"
             "lake build EquivGemmParams tests.lean.equiv.GemmParams"
             "lake build EquivGemmWarpSpecialized tests.lean.equiv.GemmWarpSpecialized"
             "lake build EquivNanoGPTFusion"
             "lake build EquivCrossFrontendGemmSoftmax"
             "lake build EquivKLExamples"
             "lake build EquivMoeAllToAll"
             "lake build tests.lean.equiv.Regression"
             "lake build tests.lean.equiv.V3InterpReferences v3-interp-refs"
             "lake build tests.lean.dist.WordCounterCheck"
             "lake build tests.lean.dist.DeepEPChannel"
             "lake build TileScaleDeepEPV1Combine"
             "lake build tests.lean.dist.IndexQueueSingleSlotModel"
             "lake build tests.lean.dist.IndexQueueSingleSlotRuns"
             "lake build tests.lean.dist.IndexQueueSingleSlotShape"
             "lake build tests.lean.dist.IndexQueueSingleSlotRefines"
             "lake build tests.lean.dist.IndexQueueSingleSlotNegative"
             "lake build tests.lean.dist.IndexQueueSingleSlotWitness"
             "lake build tests.lean.dist.IndexQueueSingleSlot"
             "lake build tests.lean.dist.IndexQueueTwoCellRuns"
             "lake build tests.lean.dist.IndexQueueTwoCellRefines"
             "lake build tests.lean.dist.IndexQueueCellLink"
             "lake build tests.lean.dist.IndexQueueHandoff"
             "lake build tests.lean.dist.IndexQueueRoomWait"
             "lake build tests.lean.dist.IndexQueueGeneral"
             "lake build tests.lean.dist.IndexQueueCapacityTwoModel"
             "lake build tests.lean.dist.IndexQueueCapacityTwoRuns"
             "lake build tests.lean.dist.IndexQueueCapacityTwoShape"
             "lake build tests.lean.dist.IndexQueueCapacityTwoWitness"
             "lake build tests.lean.dist.IndexQueueCapacityTwoClient"
             "lake build tests.lean.dist.HB"
             "lake build tests.lean.dist.HBAsyncRegression"
             "lake build tests.lean.dist.HBRound"
             "lake build tests.lean.dist.MbarrierRing"
             "lake build tests.lean.dist.MbarrierRingS2"
             "lake build tests.lean.dist.PhaseBarrier"
             "lake build tests.lean.dist.LitC03"
             "lake build tests.lean.dist.M6Carryover tests.lean.dist.M6SilentDeadlock tests.lean.dist.IssuerCompletionLitmus tests.lean.dist.ShmemSyncGuard tests.lean.dist.LitC06Run"
             "lake build tests.lean.dist.Tutorial01"
             "lake build tests.lean.Dist.Protocol.RingQueue"
             "lake build tests.lean.dist.ScopeCheckTutorial01"
             "lake build tests.lean.dist.FrozenScopeTutorial01"
             "lake build tests.lean.dist.Tutorial01AppendixScope"
             "lake build tests.lean.dist.Tutorial01WriterRank"
             "lake build tests.lean.dist.T01PayloadInterleaving"
             "lake build tests.lean.dist.T01SignalPayload"
             "lake build tests.lean.dist.Tutorial01AppendixRounds tests.lean.dist.T01WordProjection"
             "lake build tests.lean.dist.Tutorial01ItemCursors"
             "lake build tests.lean.dist.Tutorial01Retirement"
             "lake build tests.lean.dist.Tutorial01SecondTurn"
             "lake build tests.lean.dist.Tutorial01SecondPublish"
             "lake build tests.lean.dist.Tutorial01SecondCopy"
             "lake build tests.lean.dist.Tutorial01SecondRetire"
             "lake build tests.lean.dist.Tutorial01TwoSlot"
             "lake build tests.lean.dist.Tutorial01ActualPointerWork"
             "lake build tests.lean.dist.E2ReadsFromDetermined"
             "lake build tests.lean.dist.Tutorial05CAS tests.lean.dist.Tutorial05K10 tests.lean.dist.Tutorial05Stream tests.lean.dist.Tutorial05HostCopy tests.lean.dist.Tutorial05Whole tests.lean.dist.Tutorial05WholeValues tests.lean.dist.Tutorial05Plan tests.lean.dist.Tutorial05Registers tests.lean.dist.Tutorial05NoAcquire tests.lean.dist.Tutorial05Completes tests.lean.dist.Tutorial05Positions tests.lean.dist.Tutorial05Milestones tests.lean.dist.Tutorial05Fault tests.lean.dist.Tutorial05DRF tests.lean.dist.Tutorial05AtomicAccess tests.lean.dist.Tutorial05WholeOrder tests.lean.dist.Tutorial05Flags tests.lean.dist.Tutorial05Race tests.lean.dist.Tutorial05 tests.lean.dist.Tutorial05NoStreamWait tests.lean.dist.Tutorial05Shadow"
             "lake build tests.lean.dist.Tutorial06Put tests.lean.dist.Tutorial06Shard"
             "lake build bench.dist.tutorials.T06.Proofs.FlatShard bench.dist.tutorials.T06.Proofs.ShardReaders tests.lean.dist.Tutorial06ShardReaders"
             "lake build bench.dist.tutorials.T06.Proofs.FallbackBarrier tests.lean.dist.Tutorial06FallbackBarrier"
             "lake build bench.dist.tutorials.T06.Proofs.FallbackBarrierN tests.lean.dist.Tutorial06FallbackBarrierN"
             "lake build bench.dist.tutorials.T06.Proofs.FallbackBarrierNJudgments tests.lean.dist.Tutorial06FallbackBarrierNJudgments"
             "lake build tests.lean.dist.Tutorial06Order"
             "lake build tests.lean.dist.CurrentStreamOrder tests.lean.dist.StreamJoinOrder tests.lean.dist.HostBarrier tests.lean.dist.HostBarrierPrefix"
             "lake build tests.lean.dist.StorePublication"
             "lake build tests.lean.dist.Commute"
             "lake build tests.lean.dist.Multimem"
               "lake build tests.lean.dist.WaitMonotone tests.lean.dist.Judgment tests.lean.dist.FaultPendingAccess tests.lean.dist.FiniteRuns tests.lean.dist.FaultPendingLifetime tests.lean.dist.BarrierDrainFalsePositive tests.lean.dist.JudgmentBridge tests.lean.dist.CountingRuns tests.lean.dist.CountingSafety tests.lean.dist.JudgmentBridgeConcurrent tests.lean.dist.RosterPhaseLag tests.lean.dist.RankSegment"
             # K-N proofs outside the four main targets; #axiomsClean on each headline fails this build on sorryAx or a new axiom (#199); RepeatedId is the repeated-id instance (#796).
             "lake build bench.nanogpt.embedding.Spec bench.nanogpt.embedding.triton.Backward bench.nanogpt.embedding.triton.Forward bench.nanogpt.embedding.triton.Negative bench.nanogpt.embedding.triton.RepeatedId bench.nanogpt.embedding.triton.Witness bench.nanogpt.embedding.triton.Concurrent bench.nanogpt.embedding.triton.ConcurrentWitness"
             "lake build tests.lean.GridAtomicEvents bench.nanogpt.attention.triton.Backward.Concurrent bench.nanogpt.attention.triton.Backward.ConcurrentWitness bench.nanogpt.attention.triton.Backward.NonCausalEvents bench.nanogpt.attention.triton.Backward.NonCausalNonzero bench.nanogpt.attention.triton.Backward.MaskedEvents bench.nanogpt.attention.triton.Backward.ScoreVariantEvents bench.nanogpt.attention.triton.Backward.ScoreVariantConcreteEvents bench.nanogpt.attention.triton.Backward.FA2Events bench.nanogpt.attention.triton.Backward.BoundaryEvents bench.nanogpt.attention.triton.Backward.BoundaryInputEvents bench.nanogpt.attention.triton.Backward.GenericConcreteBridge tests.lean.BackwardGenericConcreteBridge")
  commands+=("lake build bench.dist.moe.moe_reduce_rs.Kernels bench.dist.moe.moe_reduce_rs.Proofs.Producer bench.dist.moe.moe_reduce_rs.Proofs.Reference tests.lean.dist.D4ReadyStore")
  commands+=("lake build bench.dist.moe.moe_reduce_rs.Proofs.CounterRepair bench.dist.moe.moe_reduce_rs.Proofs.A2AConsumer bench.dist.moe.moe_reduce_rs.Proofs.A2AConsumerRun bench.dist.moe.moe_reduce_rs.Proofs.A2AConsumerCta bench.dist.moe.moe_reduce_rs.Proofs.A2AConsumerCuts bench.dist.moe.moe_reduce_rs.Proofs.A2AConsumerLaunch bench.dist.moe.moe_reduce_rs.Proofs.A2AConsumerProducer bench.dist.moe.moe_reduce_rs.Proofs.A2AConsumerSound bench.dist.moe.moe_reduce_rs.Proofs.A2AConsumerGuards bench.dist.moe.moe_reduce_rs.Proofs.A2AConsumerCounter bench.dist.moe.moe_reduce_rs.Proofs.A2AConsumerDRF bench.dist.moe.moe_reduce_rs.Proofs.A2AConsumerFoot bench.dist.moe.moe_reduce_rs.Proofs.A2AConsumerEvents bench.dist.moe.moe_reduce_rs.Proofs.A2AConsumerHist bench.dist.moe.moe_reduce_rs.Proofs.A2AConsumerRace bench.dist.moe.moe_reduce_rs.Proofs.A2AConsumerMeasure bench.dist.moe.moe_reduce_rs.Proofs.A2AConsumerWords bench.dist.moe.moe_reduce_rs.Proofs.A2AConsumerProgress bench.dist.moe.moe_reduce_rs.Proofs.A2AConsumerComplete bench.dist.moe.moe_reduce_rs.Proofs.A2AConsumerPayload bench.dist.moe.moe_reduce_rs.Proofs.A2AConsumerImplements bench.dist.moe.moe_reduce_rs.Proofs.A2AConsumerOwnRank bench.dist.moe.moe_reduce_rs.Proofs.RingConsumerCuts bench.dist.moe.moe_reduce_rs.Proofs.RingConsumerLaunch bench.dist.moe.moe_reduce_rs.Proofs.RingConsumerSound bench.dist.moe.moe_reduce_rs.Proofs.RingConsumerGuards bench.dist.moe.moe_reduce_rs.Proofs.RingConsumerFoot bench.dist.moe.moe_reduce_rs.Proofs.RingConsumerCounter bench.dist.moe.moe_reduce_rs.Proofs.RingConsumerHist bench.dist.moe.moe_reduce_rs.Proofs.RingConsumerDRF bench.dist.moe.moe_reduce_rs.Proofs.RingConsumerComplete bench.dist.moe.moe_reduce_rs.Proofs.RingConsumerImplements bench.dist.moe.moe_reduce_rs.Proofs.RingConsumerNegative tests.lean.dist.D4RingConsumer tests.lean.dist.D4A2AConsumerOwnRank bench.dist.moe.moe_reduce_rs.Proofs.ConsumerComposition tests.lean.dist.D4ConsumerComposition bench.dist.moe.moe_reduce_rs.Contract bench.dist.moe.moe_reduce_rs.Proofs.Inv bench.dist.moe.moe_reduce_rs.Proofs.InvStep bench.dist.moe.moe_reduce_rs.Proofs.InvFire bench.dist.moe.moe_reduce_rs.Proofs.Distributed bench.dist.moe.moe_reduce_rs.Proofs.Negatives tests.lean.dist.D4MoeReduceRS")
  commands+=("lake build bench.dist.moe.moe_reduce_rs.Proofs.OtherGeomBase bench.dist.moe.moe_reduce_rs.Proofs.OtherGeomRing bench.dist.moe.moe_reduce_rs.Proofs.OtherGeomRingStep bench.dist.moe.moe_reduce_rs.Proofs.OtherGeomRingProofs bench.dist.moe.moe_reduce_rs.Proofs.OtherGeomA2A bench.dist.moe.moe_reduce_rs.Proofs.OtherGeomA2AStep bench.dist.moe.moe_reduce_rs.Proofs.OtherGeomA2AProofs bench.dist.moe.moe_reduce_rs.Proofs.OtherGeomNegatives bench.dist.moe.moe_reduce_rs.Proofs.OtherGeomStepBound tests.lean.dist.D4OtherGeometries tests.lean.dist.D4OtherGeomStepBound")
  commands+=("lake build bench.dist.moe.moe_reduce_rs.Proofs.FP16Rounding tests.lean.dist.D4FP16Rounding")
  commands+=("lake build bench.dist.moe.moe_reduce_rs.Proofs.RingPerThreadLaunch bench.dist.moe.moe_reduce_rs.Proofs.RingPerThreadInv bench.dist.moe.moe_reduce_rs.Proofs.RingPerThreadProofs bench.dist.moe.moe_reduce_rs.Proofs.RingPerThreadNegatives tests.lean.dist.D4RingPerThread")
  commands+=("lake build bench.dist.moe.moe_reduce_rs.Proofs.OtherGeomRingPerThreadLaunch bench.dist.moe.moe_reduce_rs.Proofs.OtherGeomRingPerThreadInv bench.dist.moe.moe_reduce_rs.Proofs.OtherGeomRingPerThreadStep bench.dist.moe.moe_reduce_rs.Proofs.OtherGeomRingPerThreadDRF bench.dist.moe.moe_reduce_rs.Proofs.OtherGeomRingPerThreadProofs bench.dist.moe.moe_reduce_rs.Proofs.OtherGeomRingPerThreadNegatives tests.lean.dist.D4OtherGeomRingPerThread")
  commands+=("lake build bench.dist.moe.moe_reduce_rs.Proofs.CompiledGemmProducer bench.dist.moe.moe_reduce_rs.Proofs.CompiledGemmLaunch tests.lean.dist.D4CompiledGemmProducer")
  commands+=("lake build bench.dist.moe.moe_reduce_ar.Kernels bench.dist.moe.moe_reduce_ar.OriginalRace bench.dist.moe.moe_reduce_ar.Proofs.Reference bench.dist.moe.moe_reduce_ar.Proofs.Producer bench.dist.moe.moe_reduce_ar.Proofs.CounterRepair bench.dist.moe.moe_reduce_ar.Proofs.SourceRace bench.dist.moe.moe_reduce_ar.Proofs.RepairedProtocol bench.dist.moe.moe_reduce_ar.Proofs.RepairedSourceConsumer bench.dist.moe.moe_reduce_ar.Proofs.RepairedDistributed bench.dist.moe.moe_reduce_ar.Proofs.Negatives bench.dist.moe.moe_reduce_ar.Proofs.RawSoundBarrier bench.dist.moe.moe_reduce_ar.Proofs.UnifiedCompiled bench.dist.moe.moe_reduce_ar.Proofs.ScaledConsumer bench.dist.moe.moe_reduce_ar.Proofs.ScaledConsumerProofs tests.lean.dist.D5MoeReduceAR tests.lean.dist.D5RepairedSource tests.lean.dist.D5RestCompiled bench.dist.moe.moe_reduce_ar.Proofs.ScaledRawTransfer tests.lean.dist.D5ScaledRawTransfer bench.dist.moe.moe_reduce_ar.Proofs.UnifiedScaledLaunch bench.dist.moe.moe_reduce_ar.Proofs.UnifiedScaledInv bench.dist.moe.moe_reduce_ar.Proofs.UnifiedScaledProofs bench.dist.moe.moe_reduce_ar.Proofs.UnifiedScaledRawTransfer tests.lean.dist.D5UnifiedScaledLaunch bench.dist.moe.moe_reduce_ar.Proofs.MultiRank tests.lean.dist.D5MultiRank")
  commands+=("lake build bench.dist.moe.moe_reduce_ar.Proofs.MultiRankStepBound tests.lean.dist.D5MultiRankStepBound")
  commands+=("lake build bench.dist.moe.moe_reduce_ar.Proofs.Rounding tests.lean.dist.D5Rounding")
  commands+=("lake build bench.dist.moe.moe_reduce_ar.Proofs.HostConfigLaunch bench.dist.moe.moe_reduce_ar.Proofs.HostConfigInv bench.dist.moe.moe_reduce_ar.Proofs.HostConfigMultiToken tests.lean.dist.D5HostConfigMultiToken")
  commands+=("lake build bench.dist.moe.moe_reduce_ar.Proofs.NonCooperativeW4 bench.dist.moe.moe_reduce_ar.Proofs.NonCooperativeModel bench.dist.moe.moe_reduce_ar.Proofs.NonCooperativeNegatives tests.lean.dist.D5NonCooperative")
  commands+=("lake build bench.dist.moe.moe_reduce_ar.Proofs.OwnRank tests.lean.dist.D5OwnRank")
  commands+=("lake build bench.dist.moe.moe_reduce_ar.Proofs.ReuseReduceSegment bench.dist.moe.moe_reduce_ar.Proofs.ReuseReduceSegmentLaunch tests.lean.dist.D5ReuseReduceSegment")
  commands+=("lake build bench.dist.moe.moe_reduce_ar.Proofs.CompiledGemmProducer bench.dist.moe.moe_reduce_ar.Proofs.CompiledGemmLaunch tests.lean.dist.D5CompiledGemmProducer")
  commands+=("lake build bench.dist.moe.allgather_group_gemm.Kernels bench.dist.moe.allgather_group_gemm.FixedConsumer bench.dist.moe.allgather_group_gemm.RoutingSources bench.dist.moe.allgather_group_gemm.SwizzleSources bench.dist.moe.allgather_group_gemm.Contract bench.dist.moe.allgather_group_gemm.Proofs.Lane bench.dist.moe.allgather_group_gemm.Proofs.Consumer bench.dist.moe.allgather_group_gemm.Proofs.Tile bench.dist.moe.allgather_group_gemm.Proofs.Grid bench.dist.moe.allgather_group_gemm.Proofs.Launch bench.dist.moe.allgather_group_gemm.Proofs.BarrierSite bench.dist.moe.allgather_group_gemm.Proofs.BarrierSiteStepBound bench.dist.moe.allgather_group_gemm.Proofs.RoutingKernels bench.dist.moe.allgather_group_gemm.Proofs.SwizzleKernel bench.dist.moe.allgather_group_gemm.Proofs.RoutingInt32Bridge bench.dist.moe.allgather_group_gemm.Proofs.ConsumerInt32Bridge bench.dist.moe.allgather_group_gemm.Proofs.SwizzleHostBound bench.dist.moe.allgather_group_gemm.Proofs.RoutingStreamLaunch bench.dist.moe.allgather_group_gemm.Proofs.RoutingStreamHandoff bench.dist.moe.allgather_group_gemm.Proofs.RoutingStreamWitness tests.lean.dist.D6AllgatherGroupGemm tests.lean.dist.D6BarrierSite tests.lean.dist.D6BarrierSiteStepBound tests.lean.dist.D6RoutingKernels tests.lean.dist.D6SwizzleKernel tests.lean.dist.D6RoutingInt32Bridge tests.lean.dist.D6ConsumerInt32Bridge tests.lean.dist.D6SwizzleHostBound tests.lean.dist.D6RoutingStreamHandoff")
  commands+=("lake build bench.dist.moe.moe_reduce_ar.Proofs.PersistentProducer bench.dist.moe.moe_reduce_ar.Proofs.PersistentLaunch tests.lean.dist.D5PersistentProducer")
  commands+=("lake build bench.dist.moe.allgather_group_gemm.Kernels bench.dist.moe.allgather_group_gemm.FixedConsumer bench.dist.moe.allgather_group_gemm.RoutingSources bench.dist.moe.allgather_group_gemm.SwizzleSources bench.dist.moe.allgather_group_gemm.Contract bench.dist.moe.allgather_group_gemm.Proofs.Lane bench.dist.moe.allgather_group_gemm.Proofs.Consumer bench.dist.moe.allgather_group_gemm.Proofs.Tile bench.dist.moe.allgather_group_gemm.Proofs.Grid bench.dist.moe.allgather_group_gemm.Proofs.Launch bench.dist.moe.allgather_group_gemm.Proofs.BarrierSite bench.dist.moe.allgather_group_gemm.Proofs.BarrierSiteStepBound bench.dist.moe.allgather_group_gemm.Proofs.RoutingKernels bench.dist.moe.allgather_group_gemm.Proofs.SwizzleKernel bench.dist.moe.allgather_group_gemm.Proofs.RoutingInt32Bridge bench.dist.moe.allgather_group_gemm.Proofs.SwizzleHostBound bench.dist.moe.allgather_group_gemm.Proofs.RoutingStreamLaunch bench.dist.moe.allgather_group_gemm.Proofs.RoutingStreamHandoff bench.dist.moe.allgather_group_gemm.Proofs.RoutingStreamWitness tests.lean.dist.D6AllgatherGroupGemm tests.lean.dist.D6BarrierSite tests.lean.dist.D6BarrierSiteStepBound tests.lean.dist.D6RoutingKernels tests.lean.dist.D6SwizzleKernel tests.lean.dist.D6RoutingInt32Bridge tests.lean.dist.D6SwizzleHostBound tests.lean.dist.D6RoutingStreamHandoff")
  commands+=("lake build bench.dist.moe.all_to_all_vdev_2d_offset.Sources bench.dist.moe.all_to_all_vdev_2d_offset.V1 bench.dist.moe.all_to_all_vdev_2d_offset.RepairedCw bench.dist.moe.all_to_all_vdev_2d_offset.Kernels"
             "lake build bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.Trial bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.V2FiniteLoopAdapter bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.OffsetLayout bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.FlagReuse bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.ExchangeBridge bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.ScanBridge bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.ScanExtract bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.ScanI32 bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.ScanExec bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.ScanIter bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.ScanLanes bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.ScanWitnesses bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.MetadataHandoff bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.PlanLaunch bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.LaunchModel bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.FixedPart bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.FixedPartWitness bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.Collapsed bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.CollapsedK11Refutation bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.FinalMemory tests.lean.dist.D2V2FiniteLoopAdapter tests.lean.dist.D2Headline tests.lean.dist.D2K11Refutation tests.lean.dist.D2ScanLanes bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedExtract bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedRows bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedLaunch tests.lean.dist.D2AlignedExtract tests.lean.dist.D2AlignedRows tests.lean.dist.D2AlignedExec tests.lean.dist.D2AlignedBounds tests.lean.dist.D2AlignedInput tests.lean.dist.D2AlignedWarp tests.lean.dist.D2AlignedStore tests.lean.dist.D2AlignedBarrier tests.lean.dist.D2AlignedPhase tests.lean.dist.D2AlignedOutput tests.lean.dist.D2AlignedOracle bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.PerThreadModel bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.PerThreadBehaves bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.PerThreadHeadline tests.lean.dist.D2PerThread tests.lean.dist.D2ExchangeRace tests.lean.dist.D2Composed"
             "lake build tests.lean.dist.D2Symbolic bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.Symbolic.FixedPartWitness")
  commands+=("lake build bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Kernels bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.Routing bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.RepairedModel bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.OriginalRace tests.lean.dist.D3RepairedModel bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.ForwardingBase bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.ForwardingInv bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.ForwardingHB bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.ForwardingSafety bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.ForwardingModel bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.ForwardingNegatives tests.lean.dist.D3ForwardingModel bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.ForwardingNoIntraBar tests.lean.dist.D3ForwardingNoIntraBar bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.RepairedSourceCuts bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.RepairedSourceLaunch bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.RepairedSourceCorresp bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.RepairedSourceNegative bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.SourceExactLaunch bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.SourceExactInv bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.SourceExactHB bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.SourceExactProofs bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.SourceExactCuts bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.SourceExactNegative bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.RepairedPhases bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.RepairedSourceCompose bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.RepairedLoweredSim bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.RepairedHistOff tests.lean.dist.D3WholeLaunch tests.lean.dist.D3LoweredSim tests.lean.dist.D3SplitRange tests.lean.dist.D3SplitRangeClient")
  commands+=("lake build bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.K11FlagReuse tests.lean.dist.D3K11FlagReuse bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.Proofs.K11FlagReuseOwnRank tests.lean.dist.D3K11FlagReuseOwnRank")
  # R0 (#1739): the repaired D3 quotation, built once here; check_sources.py reads it from this build.
  commands+=("lake build bench.dist.moe.all_to_all_vdev_2d_offset_inter_node.SourceCasesFixed")
  commands+=("lake build bench.dist.moe.all_to_all_single_2d.Kernels bench.dist.moe.all_to_all_single_2d.Proofs.Layout bench.dist.moe.all_to_all_single_2d.Proofs.HostBarrier bench.dist.moe.all_to_all_single_2d.Proofs.SourceBridge bench.dist.moe.all_to_all_single_2d.Proofs.SingleCall bench.dist.moe.all_to_all_single_2d.Proofs.TwoCallReuse bench.dist.moe.all_to_all_single_2d.Proofs.Negatives bench.dist.moe.all_to_all_single_2d.Contract tests.lean.dist.D1AllToAllSingle2D")
  commands+=("lake build tests.lean.dist.RefusalBounds")
  commands+=("lake build tests.lean.dist.D1Grid tests.lean.dist.D1CopyGrid tests.lean.dist.D1Narrow tests.lean.dist.D1StagedPrefix tests.lean.dist.D1CountedDelivery tests.lean.dist.D1DeliveryCover tests.lean.dist.D1CompletedWaits tests.lean.dist.D1SendDrain tests.lean.dist.D1ProxyProgress tests.lean.dist.D1GridFault tests.lean.dist.D1GridOutput tests.lean.dist.D1GridJudgment tests.lean.dist.D1SenderPrelude tests.lean.dist.D1SenderRoutes tests.lean.dist.D1ReceiveEntry tests.lean.dist.D1ReceiveGrid tests.lean.dist.D1ReceiverAgents tests.lean.dist.D1ReceiverSchedules tests.lean.dist.D1ReceiverProgress tests.lean.dist.D1ReceiverRace tests.lean.dist.D1Combined tests.lean.dist.D1Mixed tests.lean.dist.D1MixedFault tests.lean.dist.D1MixedRace tests.lean.dist.D1Admission tests.lean.dist.D1HostBounds tests.lean.dist.D1StageGrid tests.lean.dist.D1StageExecution tests.lean.dist.D1StageSuffix tests.lean.dist.D1StageOverlap tests.lean.dist.D1StageMidRun tests.lean.dist.D1StagePayload tests.lean.dist.D1ReceiveHeight tests.lean.dist.D1ReuseCut")
  commands+=("lake build bench.dist.tutorials.T02.Kernels bench.dist.tutorials.T02.Correct bench.dist.tutorials.T02.OriginalRace tests.lean.dist.Tutorial02SourceBridge")
  commands+=("lake build bench.dist.tutorials.T03.Kernels bench.dist.tutorials.T03.Correct tests.lean.dist.Tutorial03Publication tests.lean.dist.Tutorial03Relay"
             "lake build bench.dist.tutorials.T03.Proofs.HostRounds tests.lean.dist.Tutorial03HostRounds bench.dist.tutorials.T03.Proofs.AllSchedules tests.lean.dist.Tutorial03AllCalls bench.dist.tutorials.T03.Proofs.HostInit tests.lean.dist.T03Initialization"
             "lake build bench.dist.tutorials.T03.Proofs.WaitingCta tests.lean.dist.T03WaitingCta tests.lean.dist.T03DistributedCta"
             "lake build bench.dist.tutorials.T03.Proofs.K3Grid tests.lean.dist.Tutorial03K3Grid bench.dist.tutorials.T03.Proofs.K4Grid tests.lean.dist.Tutorial03K4Grid"
             "lake build bench.dist.tutorials.T03.Proofs.RoundOrder tests.lean.dist.T03Overlap tests.lean.dist.T03OverlapSigned"
             "lake build bench.dist.tutorials.T03.Proofs.HostOverlapResult bench.dist.tutorials.T03.Proofs.HostOverlapWitness tests.lean.dist.T03HostDomain bench.dist.tutorials.T03.Proofs.SymbolicWitness tests.lean.dist.T03Symbolic tests.lean.dist.T03HostReuse"
             "lake build tests.lean.dist.T03ChunkedPolling"
             "lake build bench.dist.tutorials.T03.Proofs.HostFindings tests.lean.dist.T03HostFindings")
  commands+=("lake build bench.dist.tutorials.T04.Kernels bench.dist.tutorials.T04.QuantKernels bench.dist.tutorials.T04.Proofs.QuantSafety tests.lean.dist.Tutorial04QuantSafety bench.dist.tutorials.T04.Proofs.QuantFinalMemory tests.lean.dist.T04QuantFinalMemory"
             "lake build bench.dist.tutorials.T04.Proofs.HostLayout tests.lean.dist.Tutorial04HostLayout"
             "lake build bench.dist.tutorials.T04.Proofs.RoutedLaunch tests.lean.dist.Tutorial04RoutedLaunch bench.dist.tutorials.T04.Proofs.GridSignals tests.lean.dist.T04GridSignals"
             "lake build bench.dist.tutorials.T04.Proofs.Delivered tests.lean.dist.Tutorial04Delivered"
             "lake build bench.dist.tutorials.T04.Proofs.Selected tests.lean.dist.Tutorial04CellInterval tests.lean.dist.T04RouteStages"
             "lake build bench.dist.tutorials.T04.Proofs.Completed tests.lean.dist.Tutorial04Completed"
             "lake build bench.dist.tutorials.T04.Proofs.QuietBalance bench.dist.tutorials.T04.Proofs.HostReadPoint tests.lean.dist.Tutorial04HostRead bench.dist.tutorials.T04.Proofs.HostRow bench.dist.tutorials.T04.Proofs.HostRowQuiet tests.lean.dist.Tutorial04HostRow bench.dist.tutorials.T04.Proofs.IssuerQuiet bench.dist.tutorials.T04.Proofs.HostGeometry tests.lean.dist.Tutorial04IssuerQuiet tests.lean.dist.Tutorial04Prepared bench.dist.tutorials.T04.Proofs.QuietHost bench.dist.tutorials.T04.Proofs.HostRace bench.dist.tutorials.T04.Proofs.QuietRaceFree"
             "lake build bench.dist.tutorials.T04.Proofs.RepairedSource bench.dist.tutorials.T04.Proofs.SignalBeforeDelivery tests.lean.dist.Tutorial04Repaired"
             "lake build bench.dist.tutorials.T04.Proofs.LocalHelpers tests.lean.dist.Tutorial04LocalHelpers"
             "lake build bench.dist.tutorials.T04.Proofs.HostReturnGrid bench.dist.tutorials.T04.Contract bench.dist.tutorials.T04.Correct tests.lean.dist.Tutorial04FullGrid tests.lean.dist.Tutorial04HostReturnGrid bench.dist.tutorials.T04.Proofs.WholeLaunch bench.dist.tutorials.T04.Proofs.WholePath bench.dist.tutorials.T04.Proofs.WholeView bench.dist.tutorials.T04.Proofs.WholeStageCore bench.dist.tutorials.T04.Proofs.WholeStageRow0 bench.dist.tutorials.T04.Proofs.WholeStageRow1 bench.dist.tutorials.T04.Proofs.WholeStageRow2 bench.dist.tutorials.T04.Proofs.WholeStageRow3 bench.dist.tutorials.T04.Proofs.WholeStageRow4 bench.dist.tutorials.T04.Proofs.WholeStage bench.dist.tutorials.T04.Proofs.WholeStageCopy0Row0 bench.dist.tutorials.T04.Proofs.WholeStageCopy0Row1 bench.dist.tutorials.T04.Proofs.WholeStageCopy0Row2 bench.dist.tutorials.T04.Proofs.WholeStageCopy0Row3 bench.dist.tutorials.T04.Proofs.WholeStageCopy0Row4 bench.dist.tutorials.T04.Proofs.WholeStageCopy1Row0 bench.dist.tutorials.T04.Proofs.WholeStageCopy1Row1 bench.dist.tutorials.T04.Proofs.WholeStageCopy1Row2 bench.dist.tutorials.T04.Proofs.WholeStageCopy1Row3 bench.dist.tutorials.T04.Proofs.WholeStageCopy1Row4 bench.dist.tutorials.T04.Proofs.WholeStageCopy0 bench.dist.tutorials.T04.Proofs.WholeStageCopy1 bench.dist.tutorials.T04.Proofs.WholeStageCopy bench.dist.tutorials.T04.Proofs.WholeInit bench.dist.tutorials.T04.Proofs.WholeSim bench.dist.tutorials.T04.Proofs.WholeCorrect bench.dist.tutorials.T04.Proofs.WholeDrop tests.lean.dist.Tutorial04WholeLaunch")
  commands+=("lake build bench.dist.tutorials.T01.Proofs.StepBound bench.dist.tutorials.T02.Proofs.StepBound bench.dist.tutorials.T04.Proofs.QuantStepBound bench.dist.tutorials.T05.Proofs.K10StepBound bench.dist.tutorials.T05.Proofs.K10Progress bench.dist.tutorials.T05.Proofs.K11StepBound bench.dist.tutorials.T05.Proofs.K11Progress bench.dist.tutorials.T06.Proofs.StepBound bench.dist.moe.all_to_all_single_2d.Proofs.StepBound")
  commands+=("lake build bench.dist.tutorials.T03.Proofs.StepBound bench.dist.tutorials.T04.Proofs.StepBound")
  commands+=("lake build bench.dist.tutorials.T07.Proofs.StepBound bench.dist.tutorials.T08.Proofs.StepBound bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.StepBound bench.dist.moe.moe_reduce_rs.Proofs.StepBound")
  commands+=("lake build bench.dist.moe.moe_reduce_ar.Proofs.ScaledStepBound bench.dist.moe.moe_reduce_ar.Proofs.UnifiedStepBound tests.lean.dist.FiniteT05 tests.lean.dist.FiniteTrust")
  commands+=("lake build bench.dist.tutorials.T06.Proofs.OtherStepBounds")
  commands+=("lake build bench.dist.tutorials.T01.Proofs.OwnRank tests.lean.dist.Tutorial01OwnRank")
  commands+=("lake build bench.dist.tutorials.T02.Proofs.OwnRank tests.lean.dist.Tutorial02OwnRank")
  commands+=("lake build bench.dist.tutorials.T05.Proofs.OwnRank tests.lean.dist.Tutorial05OwnRank")
  commands+=("lake build VeriTile.Staging.Dist.DeadlockSpec VeriTile.Staging.Dist.DeadlockEpoch tests.lean.Dist.Deadlock tests.lean.Dist.DeadlockAtomic")
  commands+=("lake build VeriTile.Dist.RankJob tests.lean.dist.RankJobEarly tests.lean.dist.RankJobMiddle tests.lean.dist.RankJobLate tests.lean.dist.RankJobD6 tests.lean.dist.RankJobT04 tests.lean.dist.RankJobT06T08 tests.lean.dist.RankJobD4D5 tests.lean.dist.RankJobD3")
  commands+=("lake build bench.dist.moe.moe_reduce_rs.Proofs.PairReference bench.dist.moe.moe_reduce_ar.Proofs.PairReference")
  commands+=("lake build bench.dist.moe.moe_reduce_rs.Proofs.PairLaunch bench.dist.moe.moe_reduce_ar.Proofs.PairPost")
  commands+=("lake build tests.lean.dist.GeometryPair")
  commands+=("lake build bench.dist.tutorials.T05.Client"
             "lake build bench.dist.tutorials.T05.Correct"
             "lake build tests.lean.dist.Tutorial05Aligned tests.lean.dist.Tutorial05PhysicalCompletion tests.lean.dist.Tutorial05PhysicalJudgment tests.lean.dist.Tutorial05QuotedLaunch tests.lean.dist.Tutorial05SourceOrderedRanks"
             "lake build tests.lean.dist.Tutorial05PersistentRoles"
             "lake build bench.dist.tutorials.T05.Proofs.RankedBarrier bench.dist.tutorials.T05.Proofs.ActiveBarrier bench.dist.tutorials.T05.RankedBarrierClient")
  commands+=("lake build bench.dist.tutorials.T06.Proofs.NativeRounds tests.lean.dist.Tutorial06NativeRounds")
  commands+=("lake build bench.dist.tutorials.T06.Proofs.NativeBank bench.dist.tutorials.T06.Proofs.NativeBankWords bench.dist.tutorials.T06.Proofs.NativeBankRun bench.dist.tutorials.T06.Proofs.NativeEpochs bench.dist.tutorials.T06.Proofs.NativeSite bench.dist.tutorials.T06.Proofs.NativeWorld tests.lean.dist.Tutorial06NativeBank tests.lean.dist.Tutorial06NativeWorld")
  commands+=("lake build bench.dist.tutorials.T06.Proofs.EpochWords tests.lean.dist.Tutorial06EpochWords")
  commands+=("lake build bench.dist.tutorials.T06.Proofs.NativeInterleaving tests.lean.dist.Tutorial06NativeInterleaving")
  commands+=("lake build bench.dist.tutorials.T06.Kernels"
             "lake build tests.lean.dist.Tutorial06Handoff"
             "lake build bench.dist.tutorials.T06.Proofs.LocalReduction bench.dist.tutorials.T06.Proofs.SourceWords tests.lean.dist.Tutorial06LocalReduction"
             "lake build bench.dist.tutorials.T06.Proofs.HostOrder"
             "lake build bench.dist.tutorials.T06.Contract tests.lean.dist.HostBarrierPrefixT06 bench.dist.tutorials.T06.Proofs.WorldRun bench.dist.tutorials.T06.Proofs.BarrierSweep bench.dist.tutorials.T06.Proofs.CompletedEvents bench.dist.tutorials.T06.Proofs.PhysicalValues bench.dist.tutorials.T06.Proofs.RaceFree bench.dist.tutorials.T06.Proofs.PhaseSafety bench.dist.tutorials.T06.Proofs.Fallback bench.dist.tutorials.T06.Proofs.FinalOutput bench.dist.tutorials.T06.Correct tests.lean.dist.Tutorial06Correct bench.dist.tutorials.T06.Proofs.FinalSchedule tests.lean.dist.Tutorial06FinalSchedule bench.dist.tutorials.T06.Proofs.FinalFour tests.lean.dist.Tutorial06FourFinal"
             "lake build tests.lean.dist.T06SymbolicGrid"
             "lake build tests.lean.dist.T06Nodes"
             "lake build tests.lean.dist.T06NodesJoin"
             "lake build tests.lean.dist.T06OrderedJoin"
             "lake build tests.lean.dist.T06NodesTagged"
             "lake build tests.lean.dist.T06SymbolicJoin"
             "lake build tests.lean.dist.T06SymbolicWitness"
             "lake build bench.dist.tutorials.T06.Proofs.BarrierOrder tests.lean.dist.Tutorial06BarrierOrder bench.dist.tutorials.T06.Proofs.ReturnToReader tests.lean.dist.Tutorial06Stream"
             "lake build bench.dist.tutorials.T06.Proofs.Placement tests.lean.dist.Tutorial06Placement"
             "lake build bench.dist.tutorials.T06.Proofs.SourcePipeline tests.lean.dist.Tutorial06SourcePipeline"
             "lake build bench.dist.tutorials.T06.Proofs.SignedOutputs tests.lean.dist.Tutorial06SignedOutputs"
             "lake build bench.dist.tutorials.T06.Proofs.ScatterRounds bench.dist.tutorials.T06.Proofs.OrderedK12 bench.dist.tutorials.T06.Proofs.FourStream tests.lean.dist.Tutorial06FourStream bench.dist.tutorials.T06.Proofs.SourceStages tests.lean.dist.Tutorial06ScatterCut tests.lean.dist.Tutorial06SourceStages"
             "lake build bench.dist.tutorials.T06.Proofs.StreamPrefix bench.dist.tutorials.T06.Proofs.StreamCompletion tests.lean.dist.Tutorial06StreamComplete bench.dist.tutorials.T06.Proofs.SignedStream tests.lean.dist.Tutorial06SignedStream"
             "lake build bench.dist.tutorials.T06.Proofs.StreamSafety tests.lean.dist.Tutorial06StreamSafety"
             "lake build bench.dist.tutorials.T06.Proofs.StreamJudgment tests.lean.dist.Tutorial06StreamJudgment"
             "lake build bench.dist.tutorials.T06.Proofs.WorldAcquires bench.dist.tutorials.T06.Proofs.FourPrefix bench.dist.tutorials.T06.Proofs.FourCompletion bench.dist.tutorials.T06.Proofs.FourSafety bench.dist.tutorials.T06.Proofs.FourRace bench.dist.tutorials.T06.Proofs.FourJudgment tests.lean.dist.Tutorial06FourJudgment bench.dist.tutorials.T06.Proofs.ErasedWorld tests.lean.dist.Tutorial06ErasedWorld bench.dist.tutorials.T06.Proofs.ReachableAdmission tests.lean.dist.Tutorial06ReachableAdmission bench.dist.tutorials.T06.Proofs.ShardBarrier tests.lean.dist.Tutorial06ShardBarrier bench.dist.tutorials.T06.Proofs.ShardBarrierAdmitted tests.lean.dist.Tutorial06ShardBarrierAdmitted bench.dist.tutorials.T06.Proofs.WholeGrid bench.dist.tutorials.T06.Proofs.WholeGridNegative tests.lean.dist.Tutorial06WholeGrid"
             "lake build bench.dist.tutorials.T06.Proofs.HostShardResult tests.lean.dist.Tutorial06HostShard"
             "lake build tests.lean.dist.Tutorial06HostStream"
             "lake build tests.lean.dist.Tutorial06NativeGrid"
             "lake build bench.dist.tutorials.T06.Proofs.FullHost bench.dist.tutorials.T06.Proofs.FullHostInv bench.dist.tutorials.T06.Proofs.FullHostStep bench.dist.tutorials.T06.Proofs.FullHostDRF bench.dist.tutorials.T06.Proofs.FullHostNegative tests.lean.dist.Tutorial06FullHost tests.lean.dist.Tutorial06FullHostGrid"
             "lake build bench.dist.tutorials.T06.Proofs.HostOrder tests.lean.dist.Tutorial06HostCopyRun")
  commands+=("lake build bench.dist.tutorials.T07.Kernels"
             "lake build bench.dist.tutorials.T07.Proofs.GemmSegment"
             "lake build tests.lean.dist.T07GemmSegment"
             "lake build bench.dist.tutorials.T07.Proofs.Concurrent tests.lean.dist.T07Concurrent"
             "lake build bench.dist.tutorials.T07.Proofs.PublicationSources bench.dist.tutorials.T07.Proofs.Publication tests.lean.dist.T07Publication bench.dist.tutorials.T07.Proofs.Routing tests.lean.dist.T07Routing tests.lean.dist.T07DirectReturn"
             "lake build bench.dist.tutorials.T07.Proofs.SupportedShape tests.lean.dist.T07SupportedShape"
             "lake build bench.dist.tutorials.T07.Proofs.RelayOrder bench.dist.tutorials.T07.Proofs.PersistentTurns bench.dist.tutorials.T07.Proofs.AllSchedules bench.dist.tutorials.T07.Correct tests.lean.dist.T07AllSchedules"
             "lake build bench.dist.tutorials.T07.Proofs.AllSchedulesOwnRank tests.lean.dist.T07AllSchedulesOwnRank"
             "lake build bench.dist.tutorials.T07.FP16Exact tests.lean.dist.T07FP16Exact")
  commands+=("lake build bench.dist.tutorials.T08.Kernels bench.dist.tutorials.T08.K19 bench.dist.tutorials.T08.K21 bench.dist.tutorials.T08.K20 bench.dist.tutorials.T08.Proofs.K20Suffix bench.dist.tutorials.T08.K20Repaired bench.dist.tutorials.T08.Proofs.K20Repaired bench.dist.tutorials.T08.Contract bench.dist.tutorials.T08.Correct bench.dist.tutorials.T08.Proofs.ProducerMath tests.lean.dist.Tutorial08Overlap bench.dist.tutorials.T08.K19Repair bench.dist.tutorials.T08.Proofs.CounterPublication tests.lean.dist.Tutorial08CounterRepair bench.dist.tutorials.T08.Proofs.MeshHandoff bench.dist.tutorials.T08.Proofs.ScatterBarrier tests.lean.dist.Tutorial08MeshHandoff bench.dist.tutorials.T08.Proofs.ProducerRun bench.dist.tutorials.T08.Proofs.PublicationFootprint bench.dist.tutorials.T08.Proofs.MeshPublication tests.lean.dist.Tutorial08ProducerSchedule bench.dist.tutorials.T08.Proofs.RingReuse tests.lean.dist.Tutorial08RingReuse bench.dist.tutorials.T08.Proofs.RingReuseN tests.lean.dist.Tutorial08RingReuseN4 bench.dist.tutorials.T08.Proofs.CombinedHandoff tests.lean.dist.Tutorial08CombinedHandoff bench.dist.tutorials.T08.Proofs.RingHandoffLaunch bench.dist.tutorials.T08.Proofs.RingHandoffInv bench.dist.tutorials.T08.Proofs.RingHandoffStep bench.dist.tutorials.T08.Proofs.RingHandoff tests.lean.dist.Tutorial08RingHandoff bench.dist.tutorials.T08.K21RepairedRing tests.lean.dist.Tutorial08RepairedRingSource tests.lean.dist.Tutorial0408InterpCompare tests.lean.dist.TutorialsRepaired001InterpCompare bench.dist.tutorials.T08.Proofs.RingHandoffNLaunch bench.dist.tutorials.T08.Proofs.RingHandoffNInv bench.dist.tutorials.T08.Proofs.RingHandoffNStep bench.dist.tutorials.T08.Proofs.RingHandoffN tests.lean.dist.Tutorial08RingHandoffN bench.dist.tutorials.T08.Proofs.K21RepairedRingLaunch bench.dist.tutorials.T08.Proofs.K21RepairedRingInv bench.dist.tutorials.T08.Proofs.K21RepairedRingStep bench.dist.tutorials.T08.Proofs.K21RepairedRingProofs bench.dist.tutorials.T08.Proofs.K21RepairedRingNegative tests.lean.dist.Tutorial08RepairedRingLaunch bench.dist.tutorials.T08.Proofs.RingNStepBound tests.lean.dist.Tutorial08RingNStepBound bench.dist.tutorials.T08.Proofs.RingHandoffOwnRank tests.lean.dist.Tutorial08RingHandoffOwnRank")
  commands+=("lake build tests.lean.dist.Tutorial08PlanSequence")
  commands+=("lake build tests.lean.dist.HostBarrierSingletonWitness")
  commands+=("lake build NanoGPTLayerNorm")
  commands+=("lake build NanoGPTAdamW")
  commands+=("lake build NanoGPTCausalForward")
  commands+=("lake build NanoGPTGELU")
  commands+=("lake build tests.lean.GeluFormulaSync")
  commands+=("lake build NanoGPTLinear")
  commands+=("lake build NanoGPTGradClip")
  commands+=("lake build NanoGPTAllReduceTritonDist tests.lean.dist.NanoGPTAllReduceTritonDist")
  commands+=("lake build NanoGPTCrossEntropy")
  commands+=("lake build NanoGPTGenerateTopK")
  commands+=("lake build tests.lean.dist.TopKComparisonControl")
  commands+=("lake build NanoGPTGenerateSample")
  commands+=("lake build NanoGPTResidual")
  commands+=("lake build NanoGPTEmbedding")
  commands+=("lake build NanoGPTDropout")
  commands+=("lake build NanoGPTEquivBatch1")
  commands+=("lake build TileScaleAllToAllVdev2DOffset")
  commands+=("lake build TileScaleGroupGemm")
  commands+=("lake build TileScaleAllToAllVdev2DOffsetProof")
  commands+=("lake build EquivMoeVdev2DOffset")
  commands+=("lake build TileScaleGroupGemmProof")
  commands+=("lake build EquivMoeAllgatherGroupGemm")
  commands+=("lake build TileScaleDeepEPV1")
  commands+=("lake build DistLitmusGpu")
  commands+=("lake build TileScaleMoeReduceRSProof")
  commands+=("lake build EquivMoeReduceRS")
  commands+=("lake build TileScaleMoeReduceAR")
  commands+=("lake build EquivMoeReduceAR")
  commands+=("lake build TileLangElementwiseExamples")
  commands+=("lake build TileLangRowReductions")
  commands+=("lake build TileLangSoftmaxExamples")
  commands+=("lake build TileLangFamilyExamples")
  commands+=("lake build TileLangFusedMoE")
  commands+=("lake build TileScaleAllGatherGemm")
  commands+=("lake build TileScaleAllGatherGemmProof")
  commands+=("lake build TileScaleGemmReduceScatter")
  commands+=("lake build TileScaleAllToAllVdev2DOffsetInterNode")
  commands+=("lake build EquivMoeVdev2DOffsetInterNode")
  commands+=("lake build TileLangLogSumExpExample")
  commands+=("lake build TileLangPairedExamples")
  commands+=("lake build TileLangWelfordExample")
  commands+=("lake build TileLangFlatVectorAddExample")
  commands+=("lake build TileLangFloatDTypeAddExample")
  commands+=("lake build TileLangAdamUpdateExample")
  commands+=("lake build TileLangFloatDTypeSoftmaxExample")
  commands+=("lake build TileLangFusedLayerNormExample")
  commands+=("lake build TileLangT04Local")
  commands+=("lake build TileScaleGemmReduceScatterProof")
  commands+=("lake build TileScaleP2P")
  commands+=("lake build TileScaleK13RingReduceTMA")
  commands+=("lake build TileScaleK17AGGemm")
  commands+=("lake build TileScaleK19GemmRS")
  commands+=("lake build EquivOverlap")
  commands+=("lake build NanoGPTEquivBatch2")
  commands+=("lake build tests.lean.Dist.CrossFrontendPair")
  # Build every root lean_lib registration and audit each gate-built test and bench module.
  declare -A covered=()
  for command in "${commands[@]}"; do
    if [[ $command == "lake build "* ]]; then
      for module in ${command#lake build }; do
        covered["$module"]=1
      done
    elif [[ $command == "python3 scripts/check_fork_target.py "* ]]; then
      target=${command#python3 scripts/check_fork_target.py }
      covered["${target%% *}"]=1
    fi
  done
  registered=$($profile_python scripts/registered_lean_modules.py "${!covered[@]}") || exit 1
  # A helper that exits 0 with no output would drop every batch (#962).
  [ -n "$registered" ] || { echo "registered_lean_modules.py listed no module" >&2; exit 1; }
  missing=()
  for module in $registered; do
    [[ -v covered[$module] ]] || missing+=("$module")
  done
  # Bound simultaneous uncached elaborations and keep each failure attributable.
  for ((i=0; i<${#missing[@]}; i+=16)); do
    commands+=("lake build ${missing[*]:i:16}")
  done
  # Class B (#1456): Lean readers (lake env lean, or Python over it) that build nothing. They run in the pool
  # after the last build, when every .olean they read is final, longest first (gate times of 2026-12-10).
  readers=("python3 -B bench/dist/moe/all_to_all_vdev_2d_offset/check_sources.py --elaboration"
           "lake env lean tests/lean/InterpBridgeCensus.lean"
           "python3 -B -m unittest scripts.tilelang.test_tir_correspondence"
           "lake env lean tests/lean/TileLangSyntax.lean"
           "lake env lean tests/lean/DSLKeywords.lean"
           "lake env lean tests/lean/equiv/CellJudgment.lean"
           "lake env lean tests/lean/TileLangAlloc.lean"
           "lake env lean tests/lean/tilelang/counterparts/LayerNorm.lean"
           "lake env lean tests/lean/equiv/EquivSpecStubs.lean"
           "python3 bench/dist/tutorials/T03/check_sources.py"
           "python3 scripts/test_trust_kernel_labels.py ElaboratedLabels"
           "bash bench/nanogpt/layernorm/triton/check.sh"
           "lake env lean tests/lean/equiv/JudgmentBlindNat.lean"
           "lake env lean tests/lean/equiv/JudgmentClients.lean"
           "lake env lean tests/lean/TileLangPinnedRoots.lean"
           "python3 bench/dist/tutorials/T05/check_sources.py"
           "lake env lean tests/lean/equiv/WrongSoftmax.lean"
           "lake env lean tests/lean/equiv/AgGemmOverlap.lean"
           "lake env lean tests/lean/equiv/T07ChunkedOverlap.lean"
           "lake env lean tests/lean/equiv/GridTiles.lean"
           "lake env lean tests/lean/TileLangParams.lean"
           "lake env lean tests/lean/TileLangCounterparts.lean"
           "lake env lean tests/lean/TileLangManualAcceptance.lean"
           "lake env lean tests/lean/GridAtomicVacuity.lean"
           "lake env lean tests/lean/tilelang/PinnedCounterparts2.lean"
           "lake env lean tests/lean/GapPolicy.lean"
           "python3 bench/dist/tutorials/T08/check_sources.py --whole"
           "python3 bench/dist/tutorials/T04/check_sources.py"
           "python3 -B -m unittest discover -s experiments/interp_gpu/tutorial_04_08_interp -p test_*.py"
           "python3 -B -m unittest discover -s experiments/interp_gpu/tutorials_repaired_001_interp -p test_*.py"
           "lake env lean tests/lean/equiv/JudgmentBlindFp32.lean"
           "lake env lean tests/lean/dist/P2PBytes.lean"
           "python3 -B bench/dist/moe/moe_reduce_rs/check_sources.py --repair-controls"
           "python3 scripts/check_trust_kernel_labels.py"
           "python3 scripts/check_stream_join_text.py"
           "lake env lean tests/lean/dist/Tutorial05.lean"
           "lake env lean tests/lean/dist/P2PTransferViews.lean"
           "lake env lean tests/lean/dist/P2PPutViews.lean"
           "lake env lean tests/lean/TileLangPrecedence.lean"
           "lake env lean tests/lean/TileLangParallel.lean"
           "lake env lean tests/lean/Dist/EventInstances.lean"
           "python3 bench/dist/tutorials/T01/check_sources.py"
           "python3 bench/dist/moe/moe_reduce_ar/check_sources.py"
           "python3 -B scripts/tilelang/tir_correspondence.py --check"
           "python3 -B bench/nanogpt/gelu/tilelang/check_correspondence.py --typed"
           "python3 -B bench/nanogpt/adamw/tilelang/check_correspondence.py --typed"
           "python3 -B bench/nanogpt/layernorm/tilelang/check_correspondence.py --typed"
           "python3 -B bench/nanogpt/cross_entropy/tilelang/check_correspondence.py --typed"
           "python3 -B bench/nanogpt/grad_clip/tilelang/check_correspondence.py --typed"
           "python3 -B bench/nanogpt/embedding/tilelang/check_correspondence.py --typed"
           "python3 -B bench/tilelang/examples/elementwise/check_correspondence.py --typed"
           "python3 -B bench/tilelang/fusedmoe/check_correspondence.py --typed"
           "python3 -B bench/nanogpt/attention/tilelang/Forward/check_correspondence.py --typed"
           "python3 -B bench/nanogpt/attention/tilelang/Backward/check_correspondence.py --typed"
           "python3 -B bench/nanogpt/linear/tilelang/Forward/check_correspondence.py --typed"
           "python3 -B bench/nanogpt/linear/tilelang/Backward/check_correspondence.py --typed"
           "python3 -B bench/nanogpt/dropout/tilelang/check_correspondence.py --typed"
           "python3 -B bench/nanogpt/generate/topk/tilelang/check_correspondence.py --typed"
           "python3 -B bench/nanogpt/generate/sample/tilelang/check_correspondence.py --typed"
           "python3 -B bench/tilelang/examples/logsumexp/check_correspondence.py --typed"
           "python3 -B bench/tilelang/examples/welford/check_correspondence.py --typed"
           "python3 -B bench/tilelang/examples/flat_vector_add/check_correspondence.py --typed"
           "python3 -B bench/tilelang/examples/float_dtype_add/check_correspondence.py --typed"
           "python3 -B bench/tilelang/examples/adam_update/check_correspondence.py --typed"
           "python3 -B bench/tilelang/examples/float_dtype_softmax/check_correspondence.py --typed"
           "python3 -B bench/tilelang/examples/fused_layernorm/check_correspondence.py --typed"
           "python3 -B bench/tilelang/tutorials/T04_local/check_correspondence.py --typed"
           "python3 -B scripts/test_check_assumption_citers.py TrustReportProbes"
           "lake env lean tests/lean/dist/ScopeCheckTutorial01.lean"
           "lake env lean tests/lean/TileLangTransfer.lean"
           "lake env lean tests/lean/TileLangTileOps.lean"
           "lake env lean tests/lean/TileLangExec.lean"
           "lake env lean tests/lean/TileLangExecFootprint.lean"
           "lake env lean tests/lean/TileScaleCursorNested.lean"
           "lake env lean tests/lean/TileScaleCursorMetaWorker.lean"
           "lake env lean tests/lean/TileScaleCursorMetaWorkerExt.lean"
           "lake env lean tests/lean/TileScaleNestedLaunchAt.lean"
           "lake env lean tests/lean/TileScaleCursorLoop.lean"
           "lake env lean tests/lean/TileScaleVectorizedDesugar.lean"
           "lake env lean tests/lean/TileScaleLaunchP3P5.lean"
           "lake env lean tests/lean/TileScaleLaunchP5Gaps.lean"
           "lake env lean tests/lean/TileScaleUnifiedLaunch.lean"
           "lake env lean tests/lean/TileScaleClearedRowsGuard.lean"
           "lake env lean tests/lean/TileScaleCursorLoopCellHeader.lean"
           "lake env lean tests/lean/TileScaleStepScoped.lean"
           "lake env lean tests/lean/TileScaleBlockSendScoped.lean"
           "lake env lean tests/lean/TileScaleCursorWhile.lean"
           "lake env lean tests/lean/TileScaleWarpOps.lean"
           "lake env lean tests/lean/TileScaleShuffleElect.lean"
           "lake env lean tests/lean/TileScaleThreadReturn.lean"
           "lake env lean tests/lean/TileScaleThreadReturnLaunch.lean"
           "lake env lean tests/lean/TileScaleScalarRewrite.lean"
           "lake env lean tests/lean/TileScaleCastRewrite.lean"
           "lake env lean tests/lean/TileScaleLoopControl.lean"
           "lake env lean tests/lean/TileScaleLaunchRewrite.lean"
           "lake env lean tests/lean/TileScaleScalarAlloc.lean"
           "lake env lean tests/lean/TileScaleMemCutFresh.lean"
           "lake env lean tests/lean/TileScaleWarpShuffle.lean"
           "lake env lean tests/lean/TileScaleWalkFacts.lean"
           "lake env lean tests/lean/TileScaleWarpSyncCut.lean"
           "lake env lean tests/lean/TileScaleLoopBarrier.lean"
           "lake env lean tests/lean/TileScaleCursorPutBlock.lean"
           "lake env lean tests/lean/TileScalePutBlockCutMeta.lean"
           "lake env lean tests/lean/TileScaleCursorGetBlock.lean"
           "lake env lean tests/lean/TileScaleBlockTransferProgram.lean"
           "lake env lean tests/lean/TileScaleUint32GuardCut.lean"
           "lake env lean tests/lean/TileScaleUint32StoreCut.lean"
           "lake env lean tests/lean/TileScaleCursorFenceSys.lean"
           "lake env lean tests/lean/TileScaleCursorGetWarp.lean"
           "lake env lean tests/lean/TileScaleCursorPeerCopy.lean"
           "lake env lean tests/lean/TileScaleGetBlockRaceAndLoop.lean"
           "lake env lean tests/lean/TileScaleCursorMultimem.lean"
           "lake env lean tests/lean/TileScaleLocalNormalCopy.lean"
           "lake env lean tests/lean/TileScaleWalkFootprintExtra.lean"
           "lake env lean tests/lean/TileScaleKernelLoweredAllocs.lean"
           "lake env lean tests/lean/TileScalePreludeMax.lean"
           "lake env lean tests/lean/TileScaleArgs.lean"
           "lake env lean tests/lean/TileLangSync.lean"
           "lake env lean tests/lean/TileLangMacro.lean"
           "lake env lean tests/lean/TileLangLower.lean"
           "lake env lean tests/lean/TileLangLoops.lean"
           "lake env lean tests/lean/FrozenTileLangSyntax.lean"
           "python3 bench/dist/tutorials/T06/check_host_schedule.py"
           "python3 bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/check_sources.py"
           "lake env lean tests/lean/TileLangScalarPaths.lean"
           "lake env lean tests/lean/TileLangExpr.lean"
           "lake env lean tests/lean/TileLangErase.lean"
           "lake env lean tests/lean/TileLangEraseGemm.lean"
           "lake env lean tests/lean/TileLangReduce.lean"
           "lake env lean tests/lean/TileLangAtomic.lean"
           "lake env lean tests/lean/TileLangCopy.lean"
           "lake env lean tests/lean/TileLangGemm.lean"
           "lake env lean tests/lean/TileLangGemmSupportSm90.lean"
           "lake env lean tests/lean/InterpSymbolic.lean"
           "python3 -B -m unittest discover -s scripts/equiv -p test_*.py"
           "python3 -B scripts/eval/reuse_rate.py --check-lean"
           "python3 -B scripts/equiv/make_speedup_table.py --check")
  for command in "${readers[@]}"; do
    commands+=("$command"); pooled["$command"]=lean
  done
  # A Lean reader that wrote a file fails here (#1456).
  commands+=("bash scripts/check_tree_clean.sh")
  # The compiled audit covers every gate-built tests.lean and bench module, library members included (#1032).
  audited=$($profile_python scripts/registered_lean_modules.py --audit "${!covered[@]}") || exit 1
  [ -n "$audited" ] || { echo "registered_lean_modules.py --audit listed no module" >&2; exit 1; }
  commands+=("python3 scripts/check_test_sorry.py --compiled ${audited//$'\n'/ }")
fi
if [ "$list" = 1 ]; then
  printf '%s\n' "${commands[@]}"
  exit 0
fi

# Up to this many commands run at once (#742, #969), in the #969 group and in the #1456 pools
# alike; the default 4 is the owner's bound of 2026-12-10. 1 runs every command in order.
jobs=${VERITILE_GATE_JOBS:-4}
[[ $jobs =~ ^([1-9]|[1-5][0-9]|6[0-4])$ ]] || { echo "VERITILE_GATE_JOBS must be an integer from 1 to 64, not '$jobs'" >&2; exit 2; }
# Consecutive serial `lake build` commands run as one Lake call of up to this many targets; most are
# no-op builds, and one call saves Lake's start-up per command. 1 runs each command alone.
batch=${VERITILE_GATE_BUILD_BATCH:-16}
[[ $batch =~ ^[1-9][0-9]*$ ]] || { echo "VERITILE_GATE_BUILD_BATCH must be a positive integer, not '$batch'" >&2; exit 2; }
# Each pooled Lean reader gets an equal share of the gate's Lean threads: LEAN_NUM_THREADS, else its CPUs.
reader_threads=$(( ${LEAN_NUM_THREADS:-$(nproc)} / jobs ))
[ "$reader_threads" -ge 1 ] || reader_threads=1
# The fixed-check schedule changes dispatch only. Keep the manifest, indices and report order.
[ "$lean" = 1 ] && [ "$jobs" -gt 1 ] || fixed=0
declare -A copies=(["python3 scripts/check_frozen_witnesses.py"]=witnesses
                   ["python3 scripts/test_fork_targets.py"]=fork-tests)
fingerprint="python3 scripts/check_frozen_statements.py"
early=()
if [ "$fixed" = 1 ]; then
  for index in "${!commands[@]}"; do
    command=${commands[$index]}
    if [[ -n ${copies[$command]:-} || $command == *"check_sources.py --elaboration" ]]; then
      early+=("$index")
    fi
  done
fi
log=$(mktemp -d)
# One comparator snapshot (a copy of the project with .lake) shared by the four --replay commands.
replay=$(mktemp -d)
# The PID of each concurrent job, which is also its process group, by command index until reported.
# The gate only probes these with signal 0: an ended group's ID may belong to someone else by now.
pids=()
# Send signal $1 to the process groups that follow, then give them up to 5 s to end.
halt() {
  local signal=$1; shift
  kill -"$signal" -- "$@" 2>/dev/null
  for _ in {1..50}; do kill -0 -- "$@" 2>/dev/null || break; sleep 0.1; done
}
# The groups of the running job shells, also one not yet in pids. Each is an unreaped child of
# the gate, so no other process can hold its group ID.
running() { jobs -rp | sed 's/^/-/'; }
# Stop the concurrent jobs still running before removing the snapshot: INT first, so Python
# unwinds its with-blocks and test cleanups, then TERM what is left after 5 s. Then wait for the
# jobs that recorded no exit code, which their guards stop.
stop() {
  local index groups=($(running)) orphans=()
  if [ ${#groups[@]} -gt 0 ]; then
    halt INT "${groups[@]}"
    groups=($(running))
    [ ${#groups[@]} = 0 ] || kill -TERM -- "${groups[@]}" 2>/dev/null
  fi
  wait
  for index in "${!pids[@]}"; do [ -e "$log/$index.exit" ] || orphans+=("-${pids[$index]}"); done
  [ ${#orphans[@]} = 0 ] || halt 0 "${orphans[@]}"
}
# A second interrupt during the stop must not skip removing the snapshot.
trap 'trap "" INT TERM HUP; stop; rm -rf "$replay"' EXIT
trap 'exit 130' INT TERM
# The contiguous #969 group reads an already-created judge and already-built
# signed roots/runner. Extra FP/benchmark builds cannot race the snapshot;
# check_frozen_statements still checks identity and freshness of every imported
# olean. The fork probes are exclusive to their checkout.
# The #1456 pools hold the commands in `pooled`: class A before the first build, class B after the last.
concurrent() {
  [ "$lean" = 1 ] || return 1
  [ -z "${pooled[$1]:-}" ] || return 0
  case "$1" in
    *--replay|"python3 scripts/check_frozen_statements.py"|\
    "bash tests/interp/run_regression.sh"|"bash tests/interp/run_family_a1.sh"|\
    "uv run --no-project --python 3.11 --script experiments/interp_gpu/specs/examples/run.py"|\
    "uv run --no-project --python 3.11 --script tests/interp/check_family_a2.py"|\
    "uv run --no-project --python 3.11 --script tests/interp/check_family_b1.py"|\
    "uv run --no-project --python 3.11 --script tests/interp/check_family_b2.py"|\
    "uv run --no-project --python 3.11 --script tests/interp/check_family_c1.py"|\
    "uv run --no-project --python 3.11 --script tests/interp/check_family_c2.py"|\
    "uv run --no-project --python 3.11 --script tests/interp/check_family_tags.py"|\
    "python3 tests/interp/check_example_mismatches.py"|"lake env lean --run tests/interp/ReshapeOrder.lean"|\
    "python3 tests/interp/fixtures/vector_add_cases.py --check"|"python3 tests/interp/fixtures/tensor_examples.py --check"|\
    *"unittest discover -s scripts -p test_fp_*.py") return 0 ;;
  esac
  local suite
  for suite in "${python_suites[@]}"; do [ "$1" != "$suite" ] || return 0; done
  return 1
}
run() {
  local index=$1 code test_args=() copy=""
  if [ "$fixed" = 1 ]; then
    copy=${copies[${commands[$index]}]:-}
    if [ -n "$copy" ]; then
      cd "$replay/$copy" 2>"$log/$index.log" || { echo 1 >"$log/$index.exit"; return; }
    fi
  fi
  # An explicit merge-lane base can skip only the fingerprint command.
  # The impact decision is fail-closed and its result is separately reported.
  if [[ ${commands[$index]} == "python3 scripts/check_frozen_statements.py" && -n "$lane_base" ]]; then
    if python3 scripts/check_frozen_impact.py --base "$lane_base" >"$log/$index.impact" 2>&1 &&
       grep -q '^\[SKIP\] ' "$log/$index.impact" &&
       cp "$log/$index.impact" "$log/$index.log" && touch "$log/$index.skip"; then
      echo 0 >"$log/$index.exit"
      return
    fi
  fi
  # Unquoted on purpose: each entry is a plain command line without shell syntax.
  if [[ ${commands[$index]} == "python3 scripts/prepare_parallel_gate.py" ]]; then
    VERITILE_PREPARE_FIXED=$fixed VERITILE_REPLAY_WORKSPACE=$replay ${commands[$index]} >"$log/$index.log" 2>&1
  elif [[ ${commands[$index]} == *--replay ]]; then
    VERITILE_REPLAY_WORKSPACE=$replay ${commands[$index]} >"$log/$index.log" 2>&1
  elif [[ ${commands[$index]} == "python3 -B -m unittest discover -s scripts/equiv -p test_*.py" ]]; then
    if [ "$lean" = 0 ]; then
      VERITILE_NO_LEAN=1 ${commands[$index]} >"$log/$index.log" 2>&1
    else
      VERITILE_REQUIRE_LEAN_BIN=1 ${commands[$index]} >"$log/$index.log" 2>&1
    fi
  else
    ${commands[$index]} >"$log/$index.log" 2>&1
  fi
  code=$?
  # Direct runs such as InterpSymbolic and InterpBridgeCensus need a file for bare #print axioms.
  if [[ ${commands[$index]} == "lake env lean tests/lean/"*.lean ]]; then
    test_args=(--test-file "${commands[$index]#lake env lean }")
  fi
  python3 scripts/check_test_sorry.py ${test_args[@]+"${test_args[@]}"} "$log/$index.log" >>"$log/$index.log" 2>&1 || [ "$code" != 0 ] || code=1
  if [ -n "$copy" ]; then
    bash scripts/check_tree_clean.sh >>"$log/$index.log" 2>&1 || [ "$code" != 0 ] || code=1
  fi
  echo "$code" >"$log/$index.exit"
}
# Run the serial builds $1 to $2 as one Lake call. If it fails, or its log fails the same check a single
# build's log gets, run each build alone, so the log names the failing target and each records its own code.
run_builds() {
  local index targets=()
  for ((index=$1; index<=$2; index++)); do targets+=(${commands[$index]#lake build }); done
  if lake build "${targets[@]}" >"$log/$1.batch.log" 2>&1 &&
     python3 scripts/check_test_sorry.py "$log/$1.batch.log" >>"$log/$1.batch.log" 2>&1; then
    for ((index=$1; index<=$2; index++)); do
      echo "built in one Lake call with commands $1 to $2: $log/$1.batch.log" >"$log/$index.log"
      echo 0 >"$log/$index.exit"
    done
  else
    for ((index=$1; index<=$2; index++)); do run "$index"; done
  fi
}
# SIGKILL of the gate skips its traps; each job group then stops itself within a second.
# kill -0 also succeeds on a zombie, a killed gate that its parent has not reaped yet.
alive() { kill -0 $$ 2>/dev/null && [[ $(ps -o stat= -p $$ 2>/dev/null) != Z* ]]; }
# Runs in job $2's group beside its shell $1. When the gate dies, or the shell dies without
# recording an exit code, the guard TERMs its own group, and so the command left in it.
guard() {
  # Stay alive on a by-name TERM. The job shell can die before recording
  # its result even if the gate itself never handles TERM (see #1784).
  local index=$2
  trap "" INT
  trap ': > "$log/$index.term"' TERM
  while alive && kill -0 "$1" 2>/dev/null; do sleep 1; done
  if ! alive || [ ! -s "$log/$index.exit" ]; then
    trap "" TERM  # Do not count our own cleanup signal as a cancellation.
    kill -TERM 0
  fi
}
# Print the commands before index $1 in command order; all of them have finished. A job that
# died before recording its exit code prints `exit ?` and fails the gate too, and the gate waits
# up to 5 s for its guard to stop its command, which may still run, before the next command starts.
report() {
  local code
  while [ "$next" -lt "$1" ]; do
    code=$(cat "$log/$next.exit" 2>/dev/null)
    if [ -z "$code" ] && [ -n "${pids[$next]:-}" ]; then
      halt 0 "-${pids[$next]}"
      # The guard records an external TERM before stopping its group.
      [ ! -e "$log/$next.term" ] || exit 130
    fi
    unset "pids[$next]"
    echo "exit ${code:-?}  ${commands[$next]}"
    if [ -e "$log/$next.skip" ]; then
      skipped=$((skipped + 1))
      grep '^\[SKIP\]' "$log/$next.impact" | sed 's/^/    /'
    elif [ -e "$log/$next.impact" ]; then
      grep '^\[RUN\]' "$log/$next.impact" | sed 's/^/    /' ||
        echo "    [RUN] impact decision was inconclusive"
    fi
    if [ "$code" != 0 ]; then
      failed=$((failed + 1))
      # The tail can miss an earlier error, so first its distinct error: lines (#1299).
      awk '/error:/ && !seen[$0]++ && ++n <= 40; END { if (n > 40) print "… " n - 40 " more" }' \
        "$log/$next.log" | sed 's/^/    /'
      tail -n 20 "$log/$next.log" | sed 's/^/    /'
    fi
    next=$((next + 1))
  done
}
# A pooled command; it never joins a build batch.
pooled_here() { [ "$jobs" -gt 1 ] && concurrent "$1"; }
launch() {
  local index=$1 kind=$2
  # Count the running jobs: after an earlier pool, wait -n may return for a job that already ended (#1482).
  while [ "$(jobs -rp | wc -l)" -ge "$jobs" ]; do wait -n; done
  set -m; { job=$BASHPID; guard "$job" "$index" >/dev/null 2>&1 &
            [ "$kind" != lean ] || export LEAN_NUM_THREADS=$reader_threads
            run "$index"; } </dev/null & pids[index]=$!; set +m
}
failed=0 skipped=0 next=0 last=-1
for index in "${!commands[@]}"; do
  [ "$index" -gt "$last" ] || continue
  last=$index
  # A pre-dispatched job remains in pids until its original report position.
  [ -z "${pids[$index]:-}" ] || continue
  if pooled_here "${commands[$index]}"; then
    if [ "$fixed" = 1 ] && [ "${commands[$index]}" = "$fingerprint" ]; then
      launch "$index" lean
      for other in "${early[@]}"; do launch "$other" lean; done
    else
      launch "$index" "${pooled[${commands[$index]}]:-}"
    fi
  else
    wait; report "$index"
    # Join the following serial builds while the targets stay within the batch; any other command ends the batch.
    if [[ ${commands[$index]} == "lake build "* ]]; then
      targets=(${commands[$index]#lake build })
      while [[ ${commands[last + 1]:-} == "lake build "* ]] && ! pooled_here "${commands[last + 1]}" &&
            more=(${commands[last + 1]#lake build }) && [ $((${#targets[@]} + ${#more[@]})) -le "$batch" ]; do
        targets+=("${more[@]}"); last=$((last + 1))
      done
    fi
    if [ "$last" -gt "$index" ]; then run_builds "$index" "$last"; else run "$index"; fi
    # A failed preparation must still fail the gate. Run every remaining
    # command in its original place rather than using a partial snapshot.
    if [[ ${commands[$index]} == "python3 scripts/prepare_parallel_gate.py" && $(cat "$log/$index.exit") != 0 ]]; then
      fixed=0
    fi
    report $((last + 1))
  fi
done
wait; report ${#commands[@]}
echo "logs: $log"

if [ "$status" = 1 ]; then
  state=success; [ "$failed" = 0 ] || state=failure
  scope="full"; [ "$lean" = 1 ] || scope="documents and Python only"
  [ "$skipped" = 0 ] || scope="$scope, $skipped approved skip(s)"
  gh api -X POST "repos/VeriInfra-Lab/VeriTile-2/statuses/$(git rev-parse HEAD)" \
    -f state="$state" -f context=local-gate \
    -f description="${#commands[@]} commands, $failed failed ($scope)" -q .state
fi
[ "$failed" = 0 ]
