"""Run the training-only popularity control on raw KuaiRand-Pure CSVs."""
import argparse
import json
import numpy as np
from .feeds import dcg20, histories, periods, popularity, read_standard, truth_for


def run(root):
    train, val, test, dropped = periods(*read_standard(root))
    order = popularity(train)
    catalog, seen = set(order), histories(train)
    output = {"overlapping_future_rows_removed": dropped, "train_impressions": len(train)}
    for name, frame in [("validation", val), ("test", test)]:
        truth = truth_for(frame, catalog, seen)
        scores = []
        for u, relevant in truth.items():
            if relevant:
                blocked = seen.get(u, set())
                from itertools import islice
                top = list(islice((v for v in order if v not in blocked), 20))
                scores.append(dcg20(top, relevant))
        output[name] = {"users": len(truth), "scored": len(scores),
                        "ndcg20": float(np.mean(scores)) if scores else None}
    return output


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data_dir")
    print(json.dumps(run(cli.parse_args().data_dir), indent=2))
