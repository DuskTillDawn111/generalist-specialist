"""Export a self-contained filesystem layout without changing historical bytes.

The optional CPU environment preserves original absolute paths inside a container,
including the exact interpreter and BLAS. GPU model weights are separate assets.
"""

import ast
import io
import json
import os
from pathlib import Path
import tarfile

from .registry import ROOT, PACKAGE, bindings, read, sha, verify

CPU_ENV = Path("/root/autodl-tmp/gsdeploy-assets/envs/pwas-cpu")
PAPER_ENV = Path("/root/autodl-tmp/gsdeploy-assets/envs/pwas-paper-baselines")
BASE_ENV = Path("/root/miniconda3")


def _files(folder):
    for base, dirs, names in os.walk(folder, followlinks=True):
        dirs[:] = sorted(
            d for d in dirs if d not in ("__pycache__", ".git", ".pytest_cache")
        )
        for name in sorted(names):
            p = Path(base) / name
            if p.is_file() and p.suffix not in (".pyc", ".pyo"):
                yield p


def collect(history=False, environment=False):
    files = set()

    def add(path):
        path = Path(path)
        if not path.is_absolute():
            path = ROOT / path
        if not path.is_file():
            raise FileNotFoundError(
                "Required reproducibility file missing: " + str(path)
            )
        files.add(path)
        # Scientific manifests bind both symlink aliases and real external paths.
        files.add(path.resolve())

    for path, _, _ in bindings(history):
        add(path)
    for path in _files(ROOT / "gsdeploy"):
        add(path)
    for path in (
        "README.md",
        "AGENTS.md",
        "pyproject.toml",
        "configs/stage1-optimizer-current.json",
        "configs/dynamic-scheduler-current.json",
        "configs/gsdeploy-current.json",
        "configs/formal-deployment-current.json",
        "configs/optimizer-current.json",
        "configs/predictor-current.json",
        "artifacts/official-algorithms-20261207/manifest.json",
    ):
        add(path)
    # Full sealed input records used by the native adapter (no services/results).
    batch = ROOT / "gsdeploy_gpu_temporal_repeats_20261206"
    for name in (
        "samples.json",
        "protocol.json",
        "protocol-receipt.json",
        "native-admission.json",
        "implementation-freeze.json",
        "inputs/MAF1.json",
        "inputs/MAF2.json",
        "deployments/MAF1.json",
        "deployments/MAF2.json",
    ):
        add(batch / name)
    # Resolve local Python imports transitively. Dynamic-file loaders remain
    # covered by the scientific source/input/archive bindings above.
    todo = [p for p in files if p.suffix == ".py" and p.is_relative_to(ROOT)]
    visited = set()
    while todo:
        path = todo.pop()
        if path in visited:
            continue
        visited.add(path)
        try:
            tree = ast.parse(path.read_bytes())
        except (SyntaxError, UnicodeError):
            continue
        names = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names.extend(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    parent = path.parent
                    for _ in range(node.level - 1):
                        parent = parent.parent
                    if parent.is_relative_to(ROOT):
                        module = ".".join(parent.relative_to(ROOT).parts)
                        module += ("." + node.module) if node.module else ""
                    else:
                        continue
                else:
                    module = node.module or ""
                names.append(module)
                names.extend(module + "." + a.name for a in node.names if a.name != "*")
        for name in names:
            parts = name.split(".")
            for i in range(1, len(parts) + 1):
                stem = ROOT.joinpath(*parts[:i])
                for candidate in (stem.with_suffix(".py"), stem / "__init__.py"):
                    if candidate.is_file() and candidate not in files:
                        add(candidate)
                        todo.append(candidate)
    if environment:
        # Preserve the exact original Python, its stdlib and CPU numerical libs.
        for p in BASE_ENV.glob("bin/python*"):
            if p.is_file():
                add(p)
        for p in _files(BASE_ENV / "lib/python3.10"):
            if "site-packages" not in p.parts:
                add(p)
        for p in BASE_ENV.glob("lib/libpython3.10*"):
            add(p)
        for prefix in (PAPER_ENV, CPU_ENV):
            add(prefix / "pyvenv.cfg")
            for p in prefix.glob("bin/python*"):
                add(p)
        # Retain the original paper-env packages and .pth order unchanged.
        for p in _files(PAPER_ENV / "lib/python3.10/site-packages"):
            add(p)
        cpu_site = CPU_ENV / "lib/python3.10/site-packages"
        patterns = (
            "numpy*",
            "scipy*",
            "sklearn*",
            "scikit_learn*",
            "joblib*",
            "threadpoolctl*",
        )
        for pattern in patterns:
            for p in cpu_site.glob(pattern):
                if p.is_dir():
                    for f in _files(p):
                        add(f)
                elif p.is_file():
                    add(p)
    return sorted(files, key=str)


def export(output, history=False, environment=False, plan=False):
    receipt = verify(history)
    files = collect(history, environment)
    result = dict(
        status="PLAN",
        files=len(files),
        bytes=sum(p.stat().st_size for p in files),
        includes_history=history,
        includes_original_cpu_environment=environment,
        includes_gpu_weights=False,
        verification=receipt,
    )
    if plan:
        return result
    output = Path(output).resolve()
    allowed = ROOT / "artifacts/reproduction-distributions"
    if not output.is_relative_to(allowed) or output == allowed:
        raise ValueError("Bundle output must be below " + str(allowed))
    output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive create prevents overwriting either a previous bundle or history.
    with output.open("xb") as stream:
        with tarfile.open(
            fileobj=stream, mode="w:gz", dereference=True, compresslevel=3
        ) as archive:

            def content(name, payload):
                blob = payload.encode()
                info = tarfile.TarInfo(name)
                info.size = len(blob)
                info.mode = 0o644
                archive.addfile(info, io.BytesIO(blob))

            inventory = {}
            for path in files:
                name = "rootfs/" + str(path).lstrip("/")
                archive.add(path, arcname=name, recursive=False)
                inventory[name] = sha(path)
            content(
                "BUNDLE-MANIFEST.json",
                json.dumps(dict(result, sha256=inventory), indent=2) + "\n",
            )
            content("Dockerfile", DOCKERFILE)
            content("README.txt", BUNDLE_README)
    result.update(
        status="EXPORTED",
        output=str(output),
        sha256=sha(output),
        archive_bytes=output.stat().st_size,
    )
    output.with_suffix(output.suffix + ".sha256").write_text(
        result["sha256"] + "  " + output.name + "\n"
    )
    return result


DOCKERFILE = """FROM ubuntu:22.04
RUN apt-get update && apt-get install -y --no-install-recommends \\
    build-essential libgomp1 libssl3 zlib1g libbz2-1.0 libffi8 liblzma5 libsqlite3-0 \\
    && rm -rf /var/lib/apt/lists/*
COPY rootfs/ /
WORKDIR /root/autodl-tmp/generalist-specialist-project
ENV OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
ENTRYPOINT ["/root/autodl-tmp/gsdeploy-assets/envs/pwas-paper-baselines/bin/python", "-B", "-m", "gsdeploy.official"]
CMD ["verify"]
"""
BUNDLE_README = """GSDeploy reproduction filesystem bundle

Extract into a NEW DIRECTORY, never onto the host filesystem root.
Read gsdeploy/official/README.md inside rootfs/root/autodl-tmp/generalist-specialist-project.
BUNDLE-MANIFEST.json contains the SHA256 of every payload file.

For a bundle exported with --cpu-environment:
  docker build -t gsdeploy-reproduction .
  docker run --rm gsdeploy-reproduction verify
  docker run --rm gsdeploy-reproduction doctor --stage I
An explicit deploy command starts a NEW 256-evaluation experiment.
Bind-mount a fresh output directory if you need to retain its results.

The image preserves the old absolute paths, Python and BLAS, rather than editing
scientific seals. Container build and scientific execution have NOT been run as
part of code organization. GPU weights/worker environments and NVIDIA driver
are separate prerequisites; this is not a complete GPU runtime image.
"""
