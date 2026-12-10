"""Bootstrap the portable benchmark without overwriting saved local results."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tarfile
import venv

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-install", action="store_true")
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 13) and not args.skip_install:
        raise SystemExit("Use Python 3.13: python3.13 output/paper_benchmark_2026-12-10/setup.py")
    archive = HERE / "seed_data.tar.gz"
    expected = json.loads((HERE / "seed_manifest.json").read_text())
    if hashlib.sha256(archive.read_bytes()).hexdigest() != expected["archive_sha256"]:
        raise SystemExit("Seed archive checksum mismatch")
    extracted = skipped = 0
    weight_conflicts = []
    with tarfile.open(archive, "r:gz") as source:
        for member in source:
            relative = PurePosixPath(member.name)
            if (relative.is_absolute() or ".." in relative.parts or not member.isfile()
                    or not relative.parts or relative.parts[0] != "output"):
                raise RuntimeError(f"Unexpected archive member: {member.name}")
            target = ROOT / member.name
            data = source.extractfile(member).read()
            if hashlib.sha256(data).hexdigest() != expected["files"][member.name]:
                raise RuntimeError(f"Seed file checksum mismatch: {member.name}")
            if target.exists():
                # Evolved benchmark caches are deliberately preserved; immutable
                # source/instance/reference files must remain byte-identical.
                immutable = ("/chordal_fresh_2026-11-10/" in member.name
                             or "/verified_optima_2026-12-10/" in member.name)
                if immutable and hashlib.sha256(target.read_bytes()).hexdigest() != expected["files"][member.name]:
                    raise RuntimeError(f"Existing immutable input differs: {member.name}")
                if "/paper_benchmark_2026-12-10/weights/" in member.name:
                    existing = json.loads(target.read_text())
                    incoming = json.loads(data)
                    if existing["weights"] != incoming["weights"]:
                        weight_conflicts.append(dict(instance=target.stem,
                            preserved_weights=existing["weights"], seed_weights=incoming["weights"]))
                skipped += 1
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as stream:
                stream.write(data)
            extracted += 1
    print(f"Seed restored: {extracted} files; preserved: {skipped} existing files", flush=True)
    if weight_conflicts:
        (HERE / "setup_weight_conflicts.json").write_text(json.dumps(weight_conflicts,indent=2)+"\n")
        print(f"Preserved {len(weight_conflicts)} existing Chitty coefficient pairs differing from the seed; "
              "see setup_weight_conflicts.json for cross-computer analysis.",flush=True)
    if not args.skip_install:
        environment = HERE / ".venv"
        if not (environment / "pyvenv.cfg").exists():
            venv.EnvBuilder(with_pip=True).create(environment)
        python = environment / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
        subprocess.run([str(python), "-m", "pip", "install", "-r", str(HERE / "requirements.lock")], check=True)
        # Repair diagnostics from any early runner without rerunning sampling.
        subprocess.run([str(python), str(HERE / "repair_objectives.py")], check=True)
        subprocess.run([str(python), str(HERE / "benchmark.py"), "status"], check=True)
    print("Ready. Run the Toshiba command from README.md.", flush=True)


if __name__ == "__main__":
    main()
