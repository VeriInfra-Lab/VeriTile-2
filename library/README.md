# Library-only dependency view

Downstream packages that own copies of `bench/examples` can select this Git
subdirectory in their Lake dependency:

```toml
[[require]]
name = "veritile"
git = "https://github.com/VeriInfra-Lab/VeriTile.git"
rev = "<pinned-commit>"
subDir = "library"
```

This view uses the same library sources, module names, toolchain, Mathlib
lockfile and build directory as the root package. It omits from module
discovery only the targets whose module names a downstream benchmark package
also owns, so the downstream package can provide its own modules without
same-name ambiguity:

- `TritonBenchSpecExamples`, the worked examples under `bench/examples`;
- `TritonBenchG`, the copies under `bench/tritonbench_g`;
- `InterpFamilyA1`–`InterpFamilyC2` and the `veritile-run` executable, which
  import those copies.

The copies under `bench/tritonbench_g` are a frozen snapshot of the interpreter
corpus. They were taken from VeriTileBench at `39f6669c` with a provenance
header and are not refreshed from VeriTileBench. They exist only for the
interpreter family tests in the root package; the maintained versions live in
VeriTileBench. The root package and its CI examples retain their existing
configuration.

`lakefile.toml` is a generated view of `../lakefile.toml`: copy the root
configuration, remove the targets listed above, and set `srcDir`, `buildDir`
and `manifestFile` to the parent paths shown in this file. Run
`python3 -m unittest scripts.test_library_dependency_profile` after changing
the root configuration; the regression requires the exact intended difference.
