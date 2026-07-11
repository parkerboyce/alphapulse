"""Command-line entrypoint: ``alphapulse <command>``.

Commands
--------
init-db     Create tables (SQLite by default; Postgres via DATABASE_URL).
run         Execute one pipeline pass and print a summary.
serve       Launch the FastAPI server (uvicorn).
dashboard   Launch the Streamlit dashboard.
seed        init-db + run, for a one-command demo.
"""

from __future__ import annotations

import argparse
import subprocess
import sys

from app.core import configure_logging, get_logger

log = get_logger(__name__)


def _cmd_init_db(_: argparse.Namespace) -> int:
    from app.database import init_db

    init_db()
    print("✓ Database initialized.")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    from app.database import init_db, session_scope
    from app.pipelines import run_pipeline

    init_db()
    with session_scope() as session:
        result = run_pipeline(session, post_limit=args.limit)
    print(
        f"✓ Run #{result.run_id}: "
        f"{result.posts_collected} collected, {result.posts_kept} kept, "
        f"{result.tickers_found} tickers, {result.analyses_created} analyses, "
        f"{result.opportunities_created} opportunities."
    )
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("app.api.app:app", host=args.host, port=args.port, reload=args.reload)
    return 0


def _cmd_dashboard(args: argparse.Namespace) -> int:
    return subprocess.call(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            "app/dashboard/main.py",
            "--server.port",
            str(args.port),
        ]
    )


def _cmd_seed(args: argparse.Namespace) -> int:
    _cmd_init_db(args)
    return _cmd_run(args)


def _cmd_train(args: argparse.Namespace) -> int:
    from app.database import init_db, session_scope
    from app.ml import train

    init_db()
    horizons = [int(h) for h in args.horizons.split(",")] if args.horizons else None
    with session_scope() as session:
        reports = train(session, model_name=args.model, horizons=horizons)
    print(f"✓ Trained {args.model or 'default'} model on {reports[0].n_samples} samples:")
    for r in reports:
        print(f"  {r.horizon:>3}d horizon — direction accuracy {r.direction_accuracy:.1%}")
    return 0


def _cmd_backtest(args: argparse.Namespace) -> int:
    from app.database import init_db, session_scope
    from app.services.backtesting import BacktestConfig, persist_backtest, run_backtest

    init_db()
    config = BacktestConfig(
        top_n=args.top_n,
        direction=args.direction,
        signal=args.signal,
        holding_days=args.holding_days,
    )
    with session_scope() as session:
        result = run_backtest(config, session=session)
        persist_backtest(session, result)
    m = result.metrics
    print(
        f"✓ Backtest ({args.signal}, {args.direction}, top {args.top_n}): "
        f"Sharpe {m['sharpe']}, CAGR {m['cagr']:.1%}, maxDD {m['max_drawdown']:.1%}, "
        f"win {m['win_rate']:.1%}, {result.n_trades} trades"
    )
    return 0


def _cmd_paper(args: argparse.Namespace) -> int:
    from app.database import init_db, session_scope
    from app.services.portfolio import get_or_create_account, rebalance

    init_db()
    with session_scope() as session:
        account = get_or_create_account(session)
        summary = rebalance(session, account, top_n=args.top_n)
    print(f"✓ Paper account: {summary}")
    return 0


def _cmd_worker(args: argparse.Namespace) -> int:
    return subprocess.call(
        [
            sys.executable,
            "-m",
            "celery",
            "-A",
            "app.worker.celery_app",
            "worker",
            "--loglevel",
            args.loglevel,
        ]
    )


def _cmd_beat(args: argparse.Namespace) -> int:
    return subprocess.call(
        [
            sys.executable,
            "-m",
            "celery",
            "-A",
            "app.worker.celery_app",
            "beat",
            "--loglevel",
            args.loglevel,
        ]
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="alphapulse", description="AlphaPulse CLI")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("init-db", help="Create database tables").set_defaults(func=_cmd_init_db)

    run_p = sub.add_parser("run", help="Run the pipeline once")
    run_p.add_argument("--limit", type=int, default=None, help="Posts per subreddit")
    run_p.set_defaults(func=_cmd_run)

    seed_p = sub.add_parser("seed", help="init-db then run (demo)")
    seed_p.add_argument("--limit", type=int, default=None)
    seed_p.set_defaults(func=_cmd_seed)

    serve_p = sub.add_parser("serve", help="Run the API server")
    serve_p.add_argument("--host", default="0.0.0.0")
    serve_p.add_argument("--port", type=int, default=8000)
    serve_p.add_argument("--reload", action="store_true")
    serve_p.set_defaults(func=_cmd_serve)

    dash_p = sub.add_parser("dashboard", help="Run the Streamlit dashboard")
    dash_p.add_argument("--port", type=int, default=8501)
    dash_p.set_defaults(func=_cmd_dashboard)

    train_p = sub.add_parser("train", help="Train ML return-prediction models")
    train_p.add_argument("--model", default=None, help="ridge|random_forest|xgboost|...")
    train_p.add_argument("--horizons", default=None, help="e.g. 1,5,20,60")
    train_p.set_defaults(func=_cmd_train)

    bt_p = sub.add_parser("backtest", help="Run a strategy backtest")
    bt_p.add_argument("--top-n", type=int, default=10)
    bt_p.add_argument("--direction", default="long_only", choices=["long_only", "long_short"])
    bt_p.add_argument("--signal", default="momentum", choices=["momentum", "ml"])
    bt_p.add_argument("--holding-days", type=int, default=10)
    bt_p.set_defaults(func=_cmd_backtest)

    paper_p = sub.add_parser("paper", help="Rebalance the paper account into top opportunities")
    paper_p.add_argument("--top-n", type=int, default=None)
    paper_p.set_defaults(func=_cmd_paper)

    worker_p = sub.add_parser("worker", help="Run a Celery worker")
    worker_p.add_argument("--loglevel", default="info")
    worker_p.set_defaults(func=_cmd_worker)

    beat_p = sub.add_parser("beat", help="Run the Celery beat scheduler")
    beat_p.add_argument("--loglevel", default="info")
    beat_p.set_defaults(func=_cmd_beat)

    return p


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
