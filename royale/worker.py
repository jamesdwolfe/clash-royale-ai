from __future__ import annotations

from pathlib import Path
import sys
import traceback

from royale.store import WORKSPACE, atomic_json, contained, event, read_json, utc
from royale.sources import Cancelled, fetch


def main(job_id):
    directory = contained(WORKSPACE / "jobs", job_id)
    request = read_json(directory / "request.json")
    status = read_json(directory / "status.json")
    status["status"] = "running"

    class Cancellation:
        def is_set(self):
            return (directory / "cancel.json").exists()

    def progress(**details):
        status.update(progress=details, updated_at=utc())
        atomic_json(directory / "status.json", status)

    atomic_json(directory / "status.json", status)
    try:
        config = request["config"]
        kind = request["kind"]
        if kind == "download":
            result = fetch(config["source_id"], progress, Cancellation())
        elif kind == "prepare":
            from royale.data import prepare
            result = prepare(config.get("source_ids", ["cochon"]), progress, Cancellation())
        elif kind == "import":
            from royale.data import prepare
            from royale.store import sha256
            path = Path(config["path"]).resolve()
            if not path.is_file() or path.suffix not in (".jsonl", ".parquet"):
                raise ValueError("Choose an existing normalized JSONL or Parquet file")
            manifest = {"source_uri": str(path), "sha256": sha256(path), "revision": config["revision"],
                        "license": config["license"], "usage_review": config["usage_review"],
                        "imported_at": utc()}
            result = prepare((), progress, Cancellation(), [(path, manifest)])
        elif kind == "train":
            from royale.learning import TrainConfig, train
            result = train(TrainConfig(**config), progress, Cancellation())
        elif kind == "train-all":
            from royale.multideck_learning import Config, train
            settings = Config(**config)
            def all_progress(**details):
                progress(fraction=details.get("step", 0) / settings.steps, **details)
            result = train(settings, all_progress, Cancellation())
        elif kind == "train-board":
            from royale.board_learning import Config, train
            result = train(Config(**config), progress, Cancellation())
        elif kind == "prepare-all":
            from royale.multideck_data import prepare_all
            result = prepare_all(progress=progress, cancel=Cancellation())
        elif kind == "evaluate-all":
            from royale.multideck_learning import evaluate
            result = evaluate(config["reference"], config.get("split", "test"), device="cpu")
        elif kind == "evaluate":
            from royale.learning import evaluate
            result = evaluate(config["reference"], config.get("split", "test"), progress, Cancellation())
        elif kind == "calibrate":
            from royale.calibration import calibrate
            result = calibrate(config["serial"], config["cards"], progress, Cancellation(),
                               profile_data=config.get("profile"))
        else:
            raise ValueError("Unsupported worker operation")
        status.update(status="completed", result=result.get("id"), finished_at=utc())
        event("job", f"{kind} completed", job_id=job_id)
    except Cancelled as exc:
        status.update(status="cancelled", error=str(exc), finished_at=utc())
        event("job", "Worker cancelled", job_id=job_id)
    except Exception as exc:
        traceback.print_exc()
        status.update(status="failed", error=str(exc), finished_at=utc())
        event("error", str(exc), job_id=job_id)
    atomic_json(directory / "status.json", status)


if __name__ == "__main__":
    main(sys.argv[1])
