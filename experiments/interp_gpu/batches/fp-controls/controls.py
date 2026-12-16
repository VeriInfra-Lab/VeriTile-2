"""Build three requests and launch the two sequential controls for #1676."""
import argparse
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import tempfile

HERE = Path(__file__).resolve().parent
BATCHES = HERE.parent
SEQ = BATCHES / "seq-full-001"
ENTRY = "experiments/interp_gpu/batches/fp-controls/controls.py::launch"
FUSION, DOT, TINY = "fp-fusion-001", "fp-dot-001", "fp-subnormal-001"
SPEC = "C2/chunk_bwd_dqkg"
PINS = {
    "batch.json": "c98e62830d865feecd3d23c97052f17ec907b41b64d73afa551b510535089a80",
    "launch.py": "b2c62d1d0c2ce1e7ed207900fb1ab3e2482e7f9c83a6adf640eb443d10a08e71",
    "references.json": "ee0091d8b62828d736f345da65f0eecd35e580c822c9e127a88082cc769c7fad",
}
OPTIONS = {"default": {}, "no-fusion": {"enable_fp_fusion": False},
           "ieee": {"input_precision": "ieee"}}
PREFIX = "FP_CONTROL "


def pinned(file):
    data = (SEQ / file).read_bytes()
    if hashlib.sha256(data).hexdigest() != PINS[file]:
        raise ValueError(f"seq-full-001 changed: {file}")
    return data


def request(name):
    if name not in (FUSION, DOT, TINY):
        raise ValueError(name)
    base = json.loads(pinned("batch.json"))
    tests = []
    if name == TINY:
        import subnormal
        tests.append(subnormal.test())
    else:
        for case in base["tests"]:
            if name == DOT and case["id"] not in (SPEC + "/normal", SPEC + "/boundary"):
                continue
            for mode in ("default", "no-fusion" if name == FUSION else "ieee"):
                cfg = dict(case["launch"], control=mode, compile_options=OPTIONS[mode])
                tests.append(dict(case, id=mode + "/" + case["id"], entry=ENTRY, launch=cfg))
    return dict(base, batch_id=name, tests=tests,
                requires=dict(base["requires"], env="triton-3.7.1"),
                notes=["H800. Record the effective options. Judge on the development side."])


def ieee_source(data):
    """Operate on bytes so inspect.getsource sees exactly the program being launched."""
    fn, = [f for f in ast.parse(data).body if isinstance(f, ast.FunctionDef)
           and f.name == "chunk_simple_gla_bwd_kernel_dqkg"]
    dots = sorted((node.lineno, node.end_col_offset) for node in ast.walk(fn)
                  if isinstance(node, ast.Call) and ast.unparse(node.func) == "tl.dot"
                  and not node.keywords and len(node.args) == 2 and node.end_lineno == node.lineno)
    if [n for n, _ in dots] != [74, 75, 76, 89, 90]:
        raise ValueError("expected the five pinned dot sites")
    lines = data.splitlines(keepends=True)
    for n, end in dots:
        line = lines[n - 1]
        lines[n - 1] = line[:end - 1] + b', input_precision="ieee"' + line[end - 1:]
    return b"".join(lines)


class Controlled:
    """Apply the switch at every stage, including adapters with a hard-coded False."""

    def __init__(self, name, kernel, mode):
        self.name, self.kernel, self.mode = name, kernel, mode

    def __getitem__(self, grid):
        def run(*args, **kwargs):
            kwargs.pop("enable_fp_fusion", None)
            if self.mode == "no-fusion":
                kwargs["enable_fp_fusion"] = False
            compiled = self.kernel[grid](*args, **kwargs)
            meta = compiled.metadata
            print(PREFIX + json.dumps(dict(kernel=self.name, mode=self.mode,
                                          enable_fp_fusion=meta.enable_fp_fusion,
                                          default_dot_input_precision=meta.default_dot_input_precision,
                                          num_warps=meta.num_warps, num_stages=meta.num_stages)),
                  flush=True)
            return compiled
        return run


def launch(inputs, outputs, launch):
    if os.environ.get("TRITON_F32_DEFAULT"):
        raise ValueError("unset TRITON_F32_DEFAULT for the dot precision controls")
    mode = launch["control"]
    if mode not in OPTIONS or launch["compile_options"] != OPTIONS[mode]:
        raise ValueError("unrecognized floating-point control")
    if mode == "ieee" and launch["spec"] != SPEC:
        raise ValueError("IEEE override outside the registered dot kernel")

    # A private module per invocation keeps the historical adapters and all
    # specialization/hash checks intact without changing other entry points.
    pinned("launch.py")
    spec = importlib.util.spec_from_file_location("fp_seq_adapter", SEQ / "launch.py")
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)
    load = adapter.load

    with tempfile.TemporaryDirectory(prefix="fp-dot-") as tmp:
        def controlled(path, data, names):
            if mode == "ieee":
                data = ieee_source(data)
                path = Path(tmp) / path.name
                path.write_bytes(data)
            return {k: Controlled(k, v, mode) for k, v in load(path, data, names).items()}

        adapter.load = controlled
        adapter.run(inputs, outputs, launch)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    for name in (FUSION, DOT, TINY):
        batch = request(name)
        path = BATCHES / name / "batch.json"
        text = json.dumps(batch, separators=(",", ":")).replace('},{"id":', '},\n{"id":') + "\n"
        if args.check:
            if text != path.read_text():
                raise SystemExit(f"regenerate {path}")
        else:
            path.parent.mkdir(exist_ok=True)
            path.write_text(text)
        print(name, len(batch["tests"]))
