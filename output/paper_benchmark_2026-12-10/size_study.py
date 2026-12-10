"""Full 106-instance size study; exact counts without solving large QUBOs."""
from collections import Counter
import csv
from math import comb

import benchmark as b


def counts(case,model):
    n,m,t = case["n"],len(case["edges"]),len(case["terminals"])
    degree = Counter(v for u,v,_ in case["edges"] for v in (u,v))
    if model == "Chitty":
        return m*(4*t-3), (t-1)*(sum(d*(2*d-1) for d in degree.values())+5*m)
    depth = n//2
    variables = n*(depth+1)+(n-t)+m*(2*depth+1)
    couplings = (n*comb(depth+1,2)+comb(n,2)+(n-t)*(depth+1)
                 +depth*sum(comb(d,2) for d in degree.values())
                 +m*comb(2*depth,2)+6*m*depth)
    return variables,couplings


def main():
    data = b.cases(all_instances=True)
    rows = []
    with (b.OLD / "size.csv").open() as stream:
        for row in csv.DictReader(stream):
            rows.append(dict(instance=row["id"],model=row["model"],family=row["family"],
                             n=int(row["n"]),variables=int(row["variables"]),
                             couplings=int(row["couplings"]),method="legacy constructed QUBO count"))
    for case_id,(case,_) in data.items():
        for model in ("Chitty","Lucas"):
            variables,couplings = counts(case,model)
            rows.append(dict(instance=case_id,model=model,family=case["family"],n=case["n"],
                             variables=variables,couplings=couplings,method="exact coefficient-support formula"))
    assert len(rows) == len({(r["instance"],r["model"]) for r in rows}) == 636
    # Compare closed forms against all 102 independently audited constructed
    # Chitty/Lucas QUBOs, not just one representative model.
    audit = b.read(b.HERE / "formulation_audit.json")
    indexed = {(r["instance"],r["model"]):r for r in rows}
    for result in audit["results"]:
        row = indexed[result["instance"],result["model"]]
        assert row["variables"] == result["variables"] and row["couplings"] == result["couplings"]
    path = b.HERE / "model_sizes_full.csv"
    with path.open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Full size study: {len(rows)} model counts; all 306 constructed audit counts match")


if __name__ == "__main__":
    main()
