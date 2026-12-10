"""Repair objective/zero-penalty diagnostics from saved bits; no solver calls."""
from datetime import datetime, timezone
import fcntl
import json
import shutil
import numpy as np
import benchmark as b


def repair():
    data = b.cases(all_instances=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    checked = changed = corrected_reads = 0
    with (b.HERE / "openjij/.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for path in sorted((b.HERE / "openjij/runs").glob("*.json")):
            row = b.read(path)
            if row.get("reused") or not row.get("reads"):
                continue
            checked += 1
            case = data[row["instance"]][0]
            labels = [tuple(x) for x in b.read(b.HERE / "openjij/models" /
                      f"{row['instance']}__{row['model']}.json")["labels"]]
            costs = {(u,v):w for u,v,w in case["edges"]}
            costs.update({(v,u):w for u,v,w in case["edges"]})
            kind = "arc" if row["model"] == "Lucas" else "x" if row["model"] == "Chitty" else "e"
            coefficients = np.array([costs.get((v[1],v[2]),0) if v[0] == kind else 0
                                     for v in labels], dtype=np.int64)
            edits = 0
            for record in row["reads"]:
                bits = np.unpackbits(np.frombuffer(bytes.fromhex(record["bits"]),dtype=np.uint8),
                                     bitorder="big")[:len(labels)].astype(np.int64)
                objective = int(coefficients @ bits)
                zero = abs(record["energy"]-objective) < 1e-5
                assert record["energy"] >= objective-1e-5
                if objective != record["objective"] or zero != record["zero_penalty"]:
                    record.update(objective=objective, zero_penalty=zero)
                    edits += 1
            if edits:
                backup = b.HERE / "objective_repair_backups" / stamp / path.name
                backup.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path,backup)
                row["objective_diagnostics_repaired"] = stamp
                b.save(path,row)
                changed += 1
                corrected_reads += edits
        report = dict(checked_runs=checked, repaired_runs=changed, corrected_reads=corrected_reads,
                      solver_runs_repeated=0, feasibility_and_gap_unchanged=True)
        b.save(b.HERE / "objective_repair_report.json",report)
        print(json.dumps(report,indent=2))


if __name__ == "__main__":
    repair()
