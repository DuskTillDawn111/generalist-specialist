"""Verify current selection and explicitly preserved historical bindings.

Historical resolution applies only to checksum verification. It never changes
imports, model inputs, candidate generation, prediction or scheduling decisions.
"""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SELECTION = ROOT / 'artifacts/official-algorithms-20261207'
MANIFEST = SELECTION / 'manifest.json'
POINTERS = ('configs/stage1-optimizer-current.json',
            'configs/dynamic-scheduler-current.json', 'configs/gsdeploy-current.json')


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def checked(path, expected):
    if sha(path) != expected:
        raise RuntimeError('SHA256 mismatch: ' + str(path))


def manifest():
    digest = sha(MANIFEST)
    m = read(MANIFEST)
    for name in POINTERS:
        pointer = read(ROOT / name)
        if pointer.pop('selection_manifest_sha256', None) != digest:
            raise RuntimeError('Official selection manifest mismatch: ' + name)
        if pointer != m['current_pointers'][name]:
            raise RuntimeError('Official selection differs from its seal: ' + name)
    return m


def verify(history=False):
    m = manifest()
    cache = {}
    resolved = set()

    def check(path, expected, historical=False):
        path = Path(path)
        if not path.is_absolute():
            path = ROOT / path
        name = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else None
        previous = m['preserved_files'].get(name) if historical else None
        if previous is not None and previous['sha256'] == expected:
            path = ROOT / previous['snapshot']
            resolved.add(name)
        key = str(path)
        if key not in cache:
            cache[key] = sha(path)
        if cache[key] != expected:
            raise RuntimeError('Sealed binding mismatch: ' + key)

    for group in ('source_bindings', 'documentation_bindings', 'core_source_sha256'):
        for path, expected in m[group].items():
            check(path, expected)
    for entry in m['preserved_files'].values():
        check(entry['snapshot'], entry['sha256'])
    containers = list(m['scientific_seals'])
    if history:
        containers += m['historical_evidence']
    binding_count = 0
    for entry in containers:
        check(entry['path'], entry['sha256'])
        data = read(ROOT / entry['path'])
        for group in entry['groups']:
            for path, value in data[group].items():
                expected = value if isinstance(value, str) else value['sha256']
                # Artifact manifests use names relative to their own directory.
                base = ROOT / entry['path']
                if entry.get('relative_to_manifest'):
                    path = base.parent / path
                check(path, expected, historical=True)
                binding_count += 1
    # The candidate seal additionally binds the former formal Stage I pointer.
    candidate = read(ROOT / m['stage_I']['scientific_manifest'])
    check('configs/stage1-optimizer-current.json',
          candidate['formal_stage1_pointer_sha256'], historical=True)
    for path, expected in m['evidence_anchors'].items():
        check(path, expected)
    return dict(status='PASS', version=m['version'],
                stage_I='GS-KGS', stage_II='GS-PGS (Path10-FastView)',
                verified_bindings=binding_count, checked_files=len(cache),
                historical_paths_resolved_to_snapshots=sorted(resolved),
                verification_scope='source/input/snapshot seals' if not history else
                                   'source/input/snapshot seals and historical delivery bindings',
                new_experiments=0, new_predictions=0)


def show():
    m = manifest()
    return dict(version=m['version'], names=m['names'],
                stage_I=m['stage_I'], stage_II=m['stage_II'],
                evidence_scope=m['evidence_scope'],
                core_source_sha256=m['core_source_sha256'])


def fresh_output(path):
    path = Path(path).resolve()
    allowed = ROOT / 'artifacts/official-algorithm-runs'
    if path == allowed or not path.is_relative_to(allowed):
        raise ValueError('Use a fresh output below ' + str(allowed))
    path.mkdir(parents=True, exist_ok=False)
    return path
