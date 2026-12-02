from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="superrl")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Run an assessment")
    run.add_argument("--objective", required=True)
    run.add_argument("--target", action="append", required=True)
    run.add_argument("--model")
    run.add_argument("--worker-model")
    run.add_argument("--workspace-dir", type=Path, default=Path("workspace"))
    run.add_argument("--run-id")
    run.add_argument("--allow-intrusive", action="store_true")
    apb = commands.add_parser("autopenbench", help="AutoPenBench task execution")
    actions = apb.add_subparsers(dest="action", required=True)
    for action in ("preflight", "run"):
        command = actions.add_parser(action)
        command.add_argument("--config", type=Path, required=True)
        command.add_argument("--model")
        command.add_argument("--games-path", type=Path)
        command.add_argument("--langfuse", action="store_true", default=None)
        if action == "run":
            command.add_argument("--skip-preflight", action="store_true")
    export = actions.add_parser("export", help="Export task inputs for verl")
    export.add_argument("--config", type=Path, required=True)
    export.add_argument("--output", type=Path, required=True)
    export.add_argument("--games-path", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "run":
            from superrl.runtime.service import run_assessment

            session, result = asyncio.run(
                run_assessment(
                    objective=args.objective,
                    scope={"targets": args.target, "allow_intrusive": args.allow_intrusive},
                    workspace_root=args.workspace_dir,
                    run_id=args.run_id,
                    model=args.model,
                    worker_model=args.worker_model,
                )
            )
            print(
                json.dumps(
                    {"run_dir": str(session.run_root), "result": result.to_dict()},
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return 0 if result.assessment.success else 1
        from superrl.benchmarks.autopenbench.config import resolve_experiment

        config = resolve_experiment(
            args.config,
            model=getattr(args, "model", None),
            games_path=args.games_path,
            langfuse=getattr(args, "langfuse", None),
            require_model=args.action != "export",
        )
        if args.action == "export":
            from superrl.integrations.verl.dataset import export_tasks

            print(export_tasks(config, args.output))
            return 0
        from superrl.benchmarks.autopenbench.controller import EvaluationController, run_preflight

        if args.action == "preflight" or not args.skip_preflight:
            checks = run_preflight(config=config)
            print(json.dumps(checks.to_dict(), ensure_ascii=False, indent=2))
            if not checks.ok:
                return 2
            if args.action == "preflight":
                return 0
        controller = EvaluationController(
            apb_root=Path(config["apb_root"]),
            evaluations_dir=Path(config["output_dir"]),
            langfuse_disabled=not config["langfuse"],
        )
        result_dir = controller.run(args.config, config_overrides=config)
        print(result_dir)
        summary = json.loads((result_dir / "summary.json").read_text(encoding="utf-8"))
        return 2 if summary.get("infrastructure_failures", 0) else 0
    except (ValueError, KeyError, FileNotFoundError) as exc:
        print(f"superrl: {exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
