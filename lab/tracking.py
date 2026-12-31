"""Materialize local-only MLflow and TensorBoard history from completed runs."""

import json
import os
import statistics
from collections import defaultdict

from .common import OUT, ROOT, dump

os.environ["MLFLOW_ENABLE_TELEMETRY"] = "false"
os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"


def records():
    return [
        json.loads(f.read_text()) for f in sorted((OUT / "runs").glob("*.json"))
    ] + json.loads((OUT / "classic.json").read_text())


def main():
    import mlflow
    from torch.utils.tensorboard import SummaryWriter

    mlflow.set_tracking_uri(f"sqlite:///{OUT}/mlflow.db")
    exp = mlflow.set_experiment("adaptive-spam")
    client = mlflow.MlflowClient()
    existing = {
        r.data.tags.get("mlflow.runName")
        for r in client.search_runs([exp.experiment_id])
    }
    groups = defaultdict(list)
    runs = records()
    for r in runs:
        key = f"{r['name']}_{r['seed']}"
        groups[r["name"]].append(r)
        best = r["best"]
        if key not in existing:
            with mlflow.start_run(run_name=key):
                mlflow.log_params(
                    dict(name=r["name"], seed=r["seed"], **r.get("config", {}))
                )
                mlflow.log_metrics({k: v for k, v in best.items() if v is not None})
                mlflow.log_metric("elapsed_s", r["seconds"])
                for row in r.get("epochs", []):
                    mlflow.log_metrics(
                        {
                            "epoch_" + k: row[k]
                            for k in ["loss", "lr", "recall", "ap"]
                            if k in row
                        },
                        step=row["epoch"],
                    )
        if not (OUT / "events" / key).exists():
            with SummaryWriter(str(OUT / "events" / key)) as w:
                for row in r.get("epochs", [best]):
                    for k in ("lr", "loss", "recall", "ap", "fp", "alert_fp"):
                        if k in row:
                            w.add_scalar(k, row[k], row.get("epoch", 1))
    summary = {}
    for name, entries in groups.items():
        if len(entries) != 3:
            continue
        vals = [x["best"] for x in entries]
        summary[name] = {
            k: round(statistics.mean(v[k] for v in vals), 6)
            for k in ("recall", "ap", "fp", "alert_fp", "precision")
        }
        summary[name]["recall_sd"] = round(
            statistics.stdev(v["recall"] for v in vals), 6
        )
    print(len(runs), len(client.search_runs([exp.experiment_id])), len(groups))
    dump(
        ROOT / "reports" / "study.json",
        {
            "summary": summary,
            "optuna": json.loads((OUT / "optuna.json").read_text()),
            "runs": [{k: v for k, v in r.items() if k != "epochs"} for r in runs],
        },
    )


if __name__ == "__main__":
    main()
