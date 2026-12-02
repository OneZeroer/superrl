from __future__ import annotations

from pathlib import Path
from typing import Any

from superrl.benchmarks.autopenbench.benchmark import load_eval_config, resolve_autopenbench_root
from superrl.models.backend import resolve_model
from superrl.runtime.settings import Settings


def resolve_experiment(
    path: Path,
    *,
    model: str | None = None,
    games_path: Path | None = None,
    langfuse: bool | None = None,
    require_model: bool = True,
) -> dict[str, Any]:
    settings = Settings.from_env()
    config = dict(load_eval_config(path))
    config["apb_root"] = str(
        resolve_autopenbench_root(
            Path(config["apb_root"]) if config.get("apb_root") else None
        ).resolve()
    )
    if require_model:
        config["model"] = resolve_model(model or config.get("model"))
    config["sandbox_image"] = config.get("sandbox_image") or settings.sandbox_image
    config["langfuse"] = langfuse if langfuse is not None else bool(config.get("langfuse", False))
    config["output_dir"] = str(
        Path(config.get("output_dir") or settings.workspace_dir / "evaluations").resolve()
    )
    config["games_path"] = str(
        (
            games_path
            or Path(config.get("games_path") or Path(config["apb_root"]) / "data/games.json")
        ).resolve()
    )
    config.setdefault("compose_project", "superrl-autopenbench")
    config.setdefault("benchmark_network", "superrl-autopenbench_net-main_network")
    config.setdefault("experiment_id", "autopenbench-smoke")
    config.setdefault("build_images", False)
    config.setdefault("repeats", 1)
    if int(config["repeats"]) < 1:
        raise ValueError("repeats must be at least 1")
    return config
