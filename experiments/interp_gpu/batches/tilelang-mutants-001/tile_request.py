"""Single-device E.1 request. Materialize only the checked-in generator's pinned sources."""
from difflib import unified_diff
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import tempfile

from eval import mutate
from interp import gen_inputs

HERE = Path(__file__).resolve().parent
BATCH = "tilelang-mutants-001"
ENTRY = f"experiments/interp_gpu/batches/{BATCH}/tile_request.py"
E1 = "a6a5fa6c3975484d6fcb65b0457172ee937cd0beceda2b442d533919bcd67b4a"
STAGE, GLOBAL = "stage-modulus", "global-operand"


def adapt(operator, text):
    """Separate construction/compilation from launch; leave the selected kernel syntax intact."""
    text = mutate.replace_once(
        text, "import tilelang.language as T",
        'from gpurun.run import import_installed_module\nT = import_installed_module("tilelang.language")')
    if operator == STAGE:
        header = ("# Source: tile-ai/tilelang@35850c06875bcc84751417982bf7b4d662bafdbc "
                  "examples/warp_specialize/example_warp_specialize_gemm_barrierpipe_stage2.py:1-95\n"
                  "# Licence: MIT\n"
                  "# Changes: explicit import, E.1 parity variant and separate compile/launch adapter.\n")
        return header + text + '''

def prepare(inputs, outputs, launch):
    return matmul.compile(inputs["a"], inputs["b"], 128, 128, 64)


def invoke(kernel, inputs, outputs):
    outputs["out"].copy_(kernel(inputs["a"], inputs["b"]))
'''
    # Change only tail_gemm, not the first gemm or the fragment-copy probe.
    before, sep, tail = text.partition("def tail_gemm(")
    tail = tail.replace('tilelang.compile(kernel)(inputs["a"], inputs["b"], outputs["out"])',
                        'return tilelang.compile(kernel)', 1)
    return before + sep + tail + '''

def prepare(inputs, outputs, launch):
    return tail_gemm(inputs, outputs, launch)


def invoke(kernel, inputs, outputs):
    kernel(inputs["a"], inputs["b"], outputs["out"])
'''


def sources():
    records = mutate.generate()
    if sha256(records).hexdigest() != E1 or records != mutate.OUTPUT.read_bytes():
        raise ValueError("E.1 source, generator or proposal drift")
    for op, path, control, mutant, *_ in mutate.variants():
        if op in (STAGE, GLOBAL):
            original = (mutate.ROOT / path).read_bytes()
            for variant, text in (("control", control), ("mutant", mutant)):
                adapted = adapt(op, text)
                name = f"{op}/{variant}"
                patch = "".join(unified_diff(original.decode().splitlines(True), adapted.splitlines(True),
                                             fromfile="a/" + path, tofile=f"b/{name}.py", n=0))
                launch = dict(operator=op, variant=variant, source_sha256=sha256(original).hexdigest(),
                              entry_sha256=sha256(adapted.encode()).hexdigest())
                if op == GLOBAL:
                    launch.update(block_m=64, dtype="float16", accum="float16")
                yield name, launch, adapted, patch


def tensor(name, shape, seed):
    gen = {"class": "normal", "seed": seed}
    return dict(name=name, dtype="fp16", shape=shape, gen=gen,
                sha256=gen_inputs.generate("fp16", shape, gen).sha256())


def request():
    tests, patches = [], []
    for name, launch, _, patch in sources():
        m, n, k = (128, 128, 256) if launch["operator"] == STAGE else (63, 128, 32)
        tests.append(dict(id=name, frontend="tilelang", entry=ENTRY + "::run", launch=launch,
                          inputs=[tensor("a", [m, k], 41), tensor("b", [k, n], 43)],
                          outputs=[dict(name="out", dtype="fp16", shape=[m, n], sentinel="0x7e01")],
                          reference=dict(kind="torch", entry=ENTRY + "::reference"), repeats=1))
        patches.append(patch)
    batch = dict(protocol=1, batch_id=BATCH, mode="compare", supersedes=None,
                 requires=dict(sm=90, gpus=1, env="tilelang"), timeout_s=600,
                 notes=["One visible H800, TileLang 35850c0. Run each entry in its own process.",
                        "The global B operand may fail compilation. Preserve the logs and run all tests."],
                 tests=tests)
    return batch, "".join(patches)


class E1CompileRejected(Exception):
    """gpurun.child_main maps this exception to COMPILE_ERROR_EXIT."""


def run(inputs, outputs, launch):
    # Use inspectable Python files for TileLang. Never load code or patches from the manifest.
    source, = [text for _, expected, text, _ in sources() if expected == launch]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "tile_probe.py"
        path.write_text(source, encoding="utf-8")
        spec = importlib.util.spec_from_file_location("tile_probe", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        try:
            kernel = module.prepare(inputs, outputs, launch)
        except Exception as exc:
            raise E1CompileRejected("TileLang preparation failed") from exc
        module.invoke(kernel, inputs, outputs)


def reference(inputs, outputs, launch):
    a, b = inputs["a"], inputs["b"]
    outputs["out"].copy_(a @ b if launch["operator"] == STAGE else a.float() @ b.float())


if __name__ == "__main__":
    batch, patches = request()
    (HERE / "batch.json").write_text(json.dumps(batch, indent=2) + "\n")
    (HERE / "entries.diff").write_text(patches)
