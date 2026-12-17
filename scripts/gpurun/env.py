"""Describe the software stack of this machine and compare it with a request."""
import importlib
import importlib.metadata
import os
from pathlib import Path
import platform
import subprocess

# environment name -> (module, text its version must contain, exact match)
PINS = {
    'triton': ('triton', '3.5.1', True),
    'triton-3.7.1': ('triton', '3.7.1', True),
    'triton-dist': ('triton_dist', 'git7908e4e', False),
    'triton-dist-nvshmem-380': ('triton_dist', 'git7908e4e', False),
    'tilelang': ('tilelang', 'git35850c0', False),
    'tilescale': ('tilelang', 'git71e7145', False),
    'tilescale-deepep': ('tilelang', 'git9ba8a60', False),
}
# env.json key -> module or distribution. NVSHMEM is two packages with unrelated
# version numbers: the library (a distribution without a module version) and
# its Python bindings (module `nvshmem`).
VERSIONS = {'torch': 'torch', 'triton': 'triton', 'triton_dist': 'triton_dist', 'tilelang': 'tilelang',
            'nvshmem_library': 'nvidia-nvshmem-cu12', 'nvshmem_bindings': 'nvshmem'}
# Distributions that carry a module's version under another name.
DISTRIBUTIONS = {'nvshmem': ('nvshmem4py-cu12',)}


def module_version(name):
    """Version of an importable module or installed distribution, or None."""
    try:
        version = getattr(importlib.import_module(name), '__version__', None)
        if version:
            return str(version)
    except Exception:  # a broken install must not stop the report
        pass
    for distribution in (name, name.replace('_', '-'), *DISTRIBUTIONS.get(name, ())):
        try:
            return importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            continue
    return None


def os_release():
    try:
        for line in Path('/etc/os-release').read_text().splitlines():
            if line.startswith('PRETTY_NAME='):
                return line.split('=', 1)[1].strip('"')
    except OSError:
        pass
    return platform.system()


def gpus():
    """Model and compute capability of each visible GPU, plus driver and CUDA."""
    info = {'gpus': [], 'cuda': None, 'driver': None}
    try:
        import torch
        info['cuda'] = torch.version.cuda
        for index in range(torch.cuda.device_count()):
            major, minor = torch.cuda.get_device_capability(index)
            info['gpus'].append({'name': torch.cuda.get_device_name(index), 'sm': major * 10 + minor})
    except Exception:
        pass
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'],
                             capture_output=True, text=True, timeout=30)
        info['driver'] = out.stdout.splitlines()[0].strip() if out.returncode == 0 and out.stdout else None
    except (OSError, subprocess.TimeoutExpired):
        pass
    return info


def collect():
    """Everything env.json reports. No host name, user name or path."""
    return {'python': platform.python_version(), 'os': os_release(), 'kernel': platform.release(),
            'nodes': int(os.environ.get('GPURUN_NODES', 1)),  # set by the operator; a request cannot raise it
            'versions': {key: module_version(name) for key, name in VERSIONS.items()}, **gpus()}


def mismatches(requires, env):
    """Reasons why this machine must not run a batch with these requirements."""
    reasons = []
    if requires.get('nodes', 1) > env.get('nodes', 1):
        reasons.append(f"needs {requires['nodes']} nodes; GPURUN_NODES allows {env.get('nodes', 1)}")
    wanted = requires.get('gpus', 0)
    sm = requires.get('sm')
    usable = [g for g in env.get('gpus', []) if sm is None or g.get('sm') == sm]
    if len(usable) < wanted or (sm is not None and not usable):
        reasons.append(f"needs {max(wanted, 1)} GPU(s)" + (f' with sm_{sm}' if sm is not None else '')
                       + f"; found {[g.get('sm') for g in env.get('gpus', [])]}")
    name = requires.get('env')
    if name == 'triton-3.7.1':
        if wanted != 1:
            reasons.append("triton-3.7.1 requires a single-GPU request")
        # Triton-distributed bundles a patched Triton with the same release number.
        if env.get('versions', {}).get('triton_dist') is not None:
            reasons.append("triton-3.7.1 requires standalone Triton without triton-dist")
    if name == 'triton-dist-nvshmem-380':
        # This checks the library distribution, not the independently versioned bindings.
        library = env.get('versions', {}).get('nvshmem_library')
        if library != '3.8.0':
            reasons.append(f"environment {name!r} pins nvshmem_library == 3.8.0; found {library}")
    if name is not None:
        if name not in PINS:
            reasons.append(f'unknown environment {name!r}')
        else:
            module, text, exact = PINS[name]
            version = env.get('versions', {}).get(module)
            if version is None or (version != text if exact else text not in version):
                reasons.append(f"environment {name!r} pins {module} {'==' if exact else 'containing'} "
                               f'{text}; found {version}')
    return reasons
