"""I/O and immutable inputs. No search and no GPU initialization."""

import os

os.environ.update(
    CUDA_VISIBLE_DEVICES="",
    OMP_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    PYTHONDONTWRITEBYTECODE="1",
)
import sys, json, gzip, hashlib, csv, time, math
from pathlib import Path
from copy import deepcopy, copy

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "artifacts/official-algorithm-runs/support"
sys.dont_write_bytecode = True
BASE = ROOT / "experiments/formal_temporal_scheduling_lexicographic_full_20261203"
EPS = 1e-10


def read(p):
    p = Path(p)
    return json.loads(
        gzip.decompress(p.read_bytes()) if p.suffix == ".gz" else p.read_bytes()
    )


def default(v):
    if hasattr(v, "tolist"):
        return v.tolist()
    if hasattr(v, "item"):
        return v.item()
    raise TypeError(str(type(v)))


def write(p, v):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    b = json.dumps(
        v, ensure_ascii=False, separators=(",", ":"), allow_nan=False, default=default
    ).encode()
    if p.suffix == ".gz":
        b = gzip.compress(b, mtime=0)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_bytes(b)
    tmp.replace(p)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def digest(v):
    return hashlib.sha256(
        json.dumps(
            v, sort_keys=True, separators=(",", ":"), default=default, allow_nan=False
        ).encode()
    ).hexdigest()


def table(folder, name, rows):
    d = OUT / folder
    d.mkdir(parents=True, exist_ok=True)
    write(d / (name + ".json"), rows)
    if rows:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with (d / (name + ".csv")).open("w") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(
                {
                    k: (
                        json.dumps(v, ensure_ascii=False, default=default)
                        if isinstance(v, (list, dict))
                        else v
                    )
                    for k, v in r.items()
                }
                for r in rows
            )


def setup(ds):
    from tools.unified_ocr_quality_20261203.science import layout_for, validate_rows

    scene = read(BASE / f"inputs/{ds}-540.json.gz")
    dep = read(BASE / f"deployments/{ds}.json")
    layout = layout_for(dep["replicas"])
    validate_rows(layout, scene["rows"], scene["horizon_ms"], mode="real_maf_temporal")
    assert (
        len(scene["rows"]) == 540
        and scene["horizon_ms"] == 3600000
        and layout.validate() <= 32768
    )
    return scene, dep, layout


def structure(layout):
    g = {
        t: [m for m in layout.legal[t] if layout.role(m) == "generalist"]
        for t in layout.tasks
    }
    s = {
        t: [m for m in layout.legal[t] if layout.role(m) == "specialist"]
        for t in layout.tasks
    }
    return dict(
        generalists=g,
        specialists=s,
        flexible=[t for t in g if g[t] and s[t]],
        exclusive=[t for t in g if g[t] and not s[t]],
        coverage={
            m: [t for t in layout.tasks if m in layout.legal[t]]
            for m in layout.replicas
        },
    )


def ledger(kind, label):
    p = OUT / "analysis/call-ledger.json"
    v = read(p) if p.exists() else []
    formal = sum(r["category"] == "formal" for r in v)
    audit = sum(r["category"] == "audit" for r in v)
    assert (
        formal + (kind == "formal") <= 192
        and audit + (kind == "audit") <= 96
        and len(v) < 288
    )
    v.append(
        dict(
            index=len(v) + 1,
            category=kind,
            label=label,
            status="STARTED",
            time_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        )
    )
    write(p, v)
    return len(v)


def ledger_done(index, seconds):
    p = OUT / "analysis/call-ledger.json"
    v = read(p)
    v[index - 1].update(status="COMPLETED", seconds=seconds)
    write(p, v)


def verify():
    from tools.unified_predictor_20261202.registry import verify as pv
    from tools.workprior_full_sealed_20261203.registry import verify as ov

    a = pv()
    b = ov()
    for p, h in read(OUT / "FREEZE.json")["bindings"].items():
        if sha(p) != h:
            raise RuntimeError("Frozen binding mismatch: " + p)
    return dict(
        status="PASS",
        predictor=a,
        optimizer=b,
        bindings=len(read(OUT / "FREEZE.json")["bindings"]),
    )
