"""Package portable inputs/checkpoints, without credentials or environments."""
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import re
import tarfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OLD = HERE.parent / "chordal_fresh_2026-11-10"
OPT = HERE.parent / "verified_optima_2026-12-10"


def inspect(value, path):
    if isinstance(value, dict):
        for key, item in value.items():
            if re.fullmatch(r"token|api_key|apikey|authorization|password|secret|access_token", key, re.I) and item:
                raise RuntimeError(f"Credential-valued field found in {path}")
            inspect(item, path)
    elif isinstance(value, list):
        for item in value:
            inspect(item, path)


def main():
    files = [OLD / name for name in ("run.py", "toshiba.py", "compare_chitty.py", "locked_budget.json",
                                    "protocol.json", "panels.json", "size.csv")]
    for directory in ("instances", "references", "main", "toshiba/jobs", "chitty_matched_original/cases"):
        files.extend((OLD / directory).glob("*.json"))
    files.extend((OPT / "instances").glob("*.json"))
    files.extend(OPT / name for name in ("audit.json", "summary.json", "optima.csv"))
    for directory in ("openjij/runs", "toshiba/runs", "openjij/models", "toshiba/models", "sizes", "weights"):
        files.extend((HERE / directory).glob("*.json"))
    for name in ("protocol.json", "plan.json", "reuse_audit.json", "validation.json", "model_sizes.csv",
                 "openjij/status.json", "openjij/summary.csv", "toshiba/status.json", "toshiba/summary.csv"):
        files.append(HERE / name)
    for name in ("formulation_audit.json", "objective_repair_report.json"):
        if (HERE / name).exists():
            files.append(HERE / name)
    manifest = {}
    counts = Counter()
    archive_path = HERE / "seed_data.tar.gz"
    with tarfile.open(archive_path, "w:gz", compresslevel=6) as archive:
        for path in sorted(set(files)):
            relative = str(path.relative_to(ROOT))
            data = path.read_bytes()
            if path.suffix == ".json":
                inspect(json.loads(data), relative)
            manifest[relative] = hashlib.sha256(data).hexdigest()
            member = archive.gettarinfo(str(path), arcname=relative)
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))
            for solver in ("openjij", "toshiba"):
                if path.parent == HERE / solver / "runs":
                    counts[solver] += 1
    result = dict(archive_sha256=hashlib.sha256(archive_path.read_bytes()).hexdigest(),
                  file_count=len(manifest), saved_runs=dict(counts), files=manifest)
    (HERE / "seed_manifest.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps({k: v for k, v in result.items() if k != "files"}, indent=2))
    print(f"Archive: {archive_path.stat().st_size/2**20:.2f} MiB")


if __name__ == "__main__":
    main()
