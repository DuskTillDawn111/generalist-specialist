"""Check a downloaded filesystem bundle without importing GSDeploy or NumPy."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_bundle(archive, expected_sha256, extract_to=None):
    archive = Path(archive)
    actual = sha256(archive)
    if actual != expected_sha256:
        raise ValueError("Archive SHA256 mismatch")
    with tarfile.open(archive, "r:gz") as bundle:
        members = bundle.getmembers()
        names = [member.name for member in members]
        if len(names) != len(set(names)):
            raise ValueError("Duplicate archive member")
        for member in members:
            name = PurePosixPath(member.name)
            if not member.isfile() or name.is_absolute() or ".." in name.parts:
                raise ValueError("Invalid archive member: " + member.name)
        manifest = json.load(bundle.extractfile("BUNDLE-MANIFEST.json"))
        inventory = manifest["sha256"]
        if not inventory or any(not name.startswith("rootfs/") for name in inventory):
            raise ValueError("Invalid payload inventory")
        metadata = {"BUNDLE-MANIFEST.json", "Dockerfile", "README.txt"}
        if set(names) != set(inventory) | metadata:
            raise ValueError("Archive members differ from payload inventory")
        destination = None
        if extract_to is not None:
            destination = Path(extract_to).absolute()
            # Never overwrite an existing checkout, previous extraction or link.
            destination.mkdir(parents=True, exist_ok=False)
            destination = destination.resolve()
        for member in members:
            digest = hashlib.sha256()
            target = None
            if destination is not None:
                path = destination / member.name
                path.parent.mkdir(parents=True, exist_ok=True)
                target = path.open("xb")
            try:
                with bundle.extractfile(member) as stream:
                    for block in iter(lambda: stream.read(1024 * 1024), b""):
                        digest.update(block)
                        if target is not None:
                            target.write(block)
            finally:
                if target is not None:
                    target.close()
            if member.name in inventory and digest.hexdigest() != inventory[member.name]:
                raise ValueError("Payload SHA256 mismatch: " + member.name)
            if destination is not None:
                (destination / member.name).chmod(member.mode & 0o777)
    return dict(
        status="PASS",
        archive_sha256=actual,
        archive_bytes=archive.stat().st_size,
        checked_payload_files=len(inventory),
        extracted_to=str(destination) if destination else None,
        new_experiments=0,
        new_predictions=0,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--extract-to", help="A NEW directory; never an existing checkout")
    args = parser.parse_args()
    print(json.dumps(verify_bundle(args.archive, args.sha256, args.extract_to), indent=2))


if __name__ == "__main__":
    main()
