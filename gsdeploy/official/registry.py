"""Selection and SHA verification, without importing scientific runtimes."""

import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = Path(__file__).resolve().parent
MANIFEST = PACKAGE / "manifest.json"
PROVENANCE = PACKAGE / "provenance"
POINTERS = (
    "configs/stage1-optimizer-current.json",
    "configs/dynamic-scheduler-current.json",
    "configs/gsdeploy-current.json",
)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def checked(path, expected):
    if sha(path) != expected:
        raise RuntimeError("SHA256 mismatch: " + str(path))


def manifest():
    m = read(MANIFEST)
    digest = sha(MANIFEST)
    for name in POINTERS:
        pointer = read(ROOT / name)
        if pointer.pop("selection_manifest_sha256", None) != digest:
            raise RuntimeError("Official manifest mismatch: " + name)
        if pointer != m["current_pointers"][name]:
            raise RuntimeError("Official pointer differs from its seal: " + name)
    return m


def legacy_selection():
    return read(PROVENANCE / "selection-20261207.json")


def bindings(history=False):
    """Yield (file, expected SHA, reason), resolving only named old snapshots."""
    m = manifest()
    old = legacy_selection()
    snapshots = {}
    for group in (old["preserved_files"], m["historical_snapshots"]):
        for name, snapshot in group.items():
            snapshots.setdefault(name, []).append(snapshot)

    def entry(path, expected, historical=False):
        path = Path(path)
        if not path.is_absolute():
            path = ROOT / path
        name = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else None
        options = snapshots.get(name, []) if historical else []
        snapshot = next((s for s in options if s["sha256"] == expected), None)
        if snapshot is not None:
            path = ROOT / snapshot["snapshot"]
        return path, expected, name

    for path, expected in m["bindings"].items():
        yield entry(path, expected)
    for group in ("source_bindings", "documentation_bindings", "core_source_sha256"):
        for path, expected in old[group].items():
            yield entry(path, expected, historical=True)
    for snapshot in old["preserved_files"].values():
        yield entry(snapshot["snapshot"], snapshot["sha256"])
    for snapshot in m["historical_snapshots"].values():
        yield entry(snapshot["snapshot"], snapshot["sha256"])
    containers = old["scientific_seals"] + (
        old["historical_evidence"] if history else []
    )
    for container in containers:
        path = ROOT / container["path"]
        yield entry(path, container["sha256"])
        # Check the container before trusting any embedded bindings.
        checked(path, container["sha256"])
        data = read(path)
        for group in container["groups"]:
            for name, value in data[group].items():
                expected = value if isinstance(value, str) else value["sha256"]
                if container.get("relative_to_manifest"):
                    name = path.parent / name
                yield entry(name, expected, historical=True)
    candidate = read(ROOT / old["stage_I"]["scientific_manifest"])
    yield entry(
        "configs/stage1-optimizer-current.json",
        candidate["formal_stage1_pointer_sha256"],
        historical=True,
    )
    for path, expected in old["evidence_anchors"].items():
        yield entry(path, expected)
    # The v6 environment's BLAS binding is an execution prerequisite too.
    v6 = read(ROOT / "artifacts/unified-predictor-v6-sealed-20261202/manifest.json")
    env = ROOT / v6["environment"]["path"]
    yield entry(env, v6["environment"]["sha256"])
    checked(env, v6["environment"]["sha256"])
    for path, expected in read(env)["blas"].items():
        yield entry(path, expected)


def audit_sources():
    """Prove all relocated ASTs equal originals after declared wiring edits."""
    source_map = read(PROVENANCE / "source-map.json")
    for row in source_map["files"]:
        original = ROOT / row["original_snapshot"]
        checked(original, row["source_sha256"])
        checked(ROOT / row["target"], row["sha256"])
        text = original.read_text()
        for old, new in row["replacements"]:
            if old not in text:
                raise RuntimeError("Invalid source relocation: " + row["target"])
            text = text.replace(old, new)
        expected = ast.dump(ast.parse(text), include_attributes=False)
        actual = ast.dump(
            ast.parse((ROOT / row["target"]).read_text()), include_attributes=False
        )
        if actual != expected:
            raise RuntimeError("Scientific AST differs: " + row["target"])
    return len(source_map["files"])


def verify(history=False):
    count = 0
    cache = {}
    for path, expected, _ in bindings(history):
        key = str(path)
        if key not in cache:
            cache[key] = sha(path)
        if cache[key] != expected:
            raise RuntimeError("Sealed binding mismatch: " + key)
        count += 1
    modules = audit_sources()
    return dict(
        status="PASS",
        stage_I="GS-KGS",
        stage_II="GS-PGS (Path10-FastView)",
        verified_bindings=count,
        checked_files=len(cache),
        relocated_modules=modules,
        scientific_AST="equal after declared import/path relocation",
        history=history,
        new_experiments=0,
        new_predictions=0,
    )


def show():
    m = manifest()
    return dict(
        framework="GSDeploy",
        stage_I=m["stage_I"],
        stage_II=m["stage_II"],
        evidence_scope=m["evidence_scope"],
        source_map="gsdeploy/official/provenance/source-map.json",
    )


def fresh_output(path):
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    path = path.resolve()
    allowed = ROOT / "artifacts/official-algorithm-runs"
    if path == allowed or not path.is_relative_to(allowed):
        raise ValueError("Use a fresh output below " + str(allowed))
    path.mkdir(parents=True, exist_ok=False)
    return path
