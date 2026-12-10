"""Bundle finished Toshiba outputs and shared coefficients for the other computer."""
from datetime import datetime, timezone
from pathlib import Path
import tarfile

here = Path(__file__).resolve().parent
root = here.parents[1]
stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
output = here / f"toshiba_results_{stamp}.tar.gz"
files = [here / "protocol.json"]
if (here / "plan.json").exists():
    files.append(here / "plan.json")
if (here / "setup_weight_conflicts.json").exists():
    files.append(here / "setup_weight_conflicts.json")
files += list((here / "weights").glob("*.json"))
for directory in ("runs", "models", "errors"):
    files += list((here / "toshiba" / directory).glob("*.json"))
for name in ("status.json", "summary.csv"):
    if (here / "toshiba" / name).exists():
        files.append(here / "toshiba" / name)
with tarfile.open(output, "w:gz") as archive:
    for path in sorted(files):
        archive.add(path, arcname=str(path.relative_to(root)), recursive=False)
print(output)
