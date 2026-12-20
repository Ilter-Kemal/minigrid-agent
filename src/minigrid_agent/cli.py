"""Command line: train one env, sweep all of them, tabulate results."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

from minigrid_agent.envs import UNSOLVABLE, all_env_ids
from minigrid_agent.results import Result

# Each backend keeps its own results so one never overwrites the other;
# `report` takes the better of the two per env.
RUNS = {"torch": Path("runs"), "jax": Path("runs-jax")}
BACKEND_LABEL = {"torch": "PyTorch on MiniGrid", "jax": "JAX on Navix"}


def _use_apple_gpu_if_present() -> None:
    """JAX has no official Apple GPU support; the experimental `jax-mps`
    plugin is ~4x faster than CPU here and matches it bit-for-bit on this
    project's env code (tests/test_backend_parity.py). Respect an explicit
    JAX_PLATFORMS."""
    on_apple_silicon = platform.system() == "Darwin" and platform.machine() == "arm64"
    if not on_apple_silicon or "JAX_PLATFORMS" in os.environ:
        return
    try:  # the plugin has no importable top-level module; ask for the distribution
        importlib.metadata.distribution("jax-mps")
    except importlib.metadata.PackageNotFoundError:
        return
    os.environ["JAX_PLATFORMS"] = "mps"


def _run_one(backend: str, env_id: str, max_frames: int, seed: int, runs: Path) -> Result:
    out_dir = runs / env_id
    out_dir.mkdir(parents=True, exist_ok=True)
    if backend == "jax":
        from minigrid_agent.jx.train import Config, train

        return train(Config(env_id, max_frames=max_frames, seed=seed), out_dir)

    import torch

    from minigrid_agent.train import Config, train

    # One thread per training process: the sweep parallelises across envs.
    torch.set_num_threads(1)
    return train(Config(env_id, max_frames=max_frames, seed=seed), out_dir)


def _previous(runs: Path, env_id: str) -> dict | None:
    path = runs / env_id / "result.json"
    return json.loads(path.read_text()) if path.exists() else None


def _needs_run(runs: Path, env_id: str, max_frames: int) -> bool:
    """Skip envs already solved, or already tried with at least this budget."""
    previous = _previous(runs, env_id)
    if previous is None:
        return True
    return not previous["result"]["solved"] and previous["config"]["max_frames"] < max_frames


def _candidates(backend: str) -> list[str]:
    if backend == "torch":
        return all_env_ids()
    from minigrid_agent.jx.navix_env import navix_id

    return [env_id for env_id in all_env_ids() if navix_id(env_id)]


def sweep(args: argparse.Namespace) -> None:
    runs = args.runs or RUNS[args.backend]
    frames = args.frames or {"torch": 1_000_000, "jax": 20_000_000}[args.backend]
    # The GPU is one shared device; CPU training wants one process per core.
    workers = args.workers or {"torch": 11, "jax": 2}[args.backend]
    if args.backend == "jax":
        _use_apple_gpu_if_present()
    env_ids = [e for e in (args.envs or _candidates(args.backend)) if _needs_run(runs, e, frames)]
    if args.skip_solved_elsewhere:
        other = RUNS["torch" if args.backend == "jax" else "jax"]
        env_ids = [e for e in env_ids if not ((_previous(other, e) or {}).get("result", {}).get("solved"))]
    print(f"[{args.backend}] training {len(env_ids)} envs, {frames:,} frames each, {workers} workers", flush=True)
    with ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(_run_one, args.backend, e, frames, args.seed, runs): e for e in env_ids}
        for done, future in enumerate(as_completed(futures), 1):
            env_id = futures[future]
            try:
                r = future.result()
                status = (
                    f"{'SOLVED' if r.solved else 'unsolved'} eval={r.eval_success:.2f} "
                    f"train={r.train_success:.2f} frames={r.frames:,} {r.seconds:.0f}s"
                )
            except Exception as error:  # noqa: BLE001 - one broken env must not sink the sweep
                status = f"ERROR {error!r}"
                (runs / env_id / "error.txt").write_text(repr(error))
            print(f"[{done}/{len(env_ids)}] {env_id}: {status}", flush=True)
    report(args)


def _best(env_id: str) -> tuple[str, dict] | None:
    found = [(b, p["result"]) for b, runs in RUNS.items() if (p := _previous(runs, env_id))]
    return max(found, key=lambda item: item[1]["eval_success"]) if found else None


def report(args: argparse.Namespace) -> None:
    rows, solved, missing = [], 0, []
    for env_id in all_env_ids():
        best = _best(env_id)
        if best is None:
            missing.append(env_id)
            continue
        backend, r = best
        solved += r["solved"]
        rows.append(
            f"| {env_id} | {'yes' if r['solved'] else 'no'} | {r['eval_success']:.2f} "
            f"| {r['eval_mean_steps']:.0f} | {r['frames']:,} | {r['seconds']:.0f} | {BACKEND_LABEL[backend]} |"
        )
    lines = [
        "# Results",
        "",
        f"Solved: **{solved} / {len(rows)}** trained envs "
        "(>= 90% success over 100 held-out episodes on the real MiniGrid env, whichever way the agent was trained).",
        "",
        "| Env | Solved | Eval success | Mean steps | Training frames | Seconds | Trained with |",
        "|---|---|---|---|---|---|---|",
        *rows,
        "",
    ]
    if missing:
        lines += ["Not yet trained: " + ", ".join(missing), ""]
    lines += ["Excluded: " + "; ".join(f"{k} ({v})" for k, v in UNSOLVABLE.items()), ""]
    args.out.write_text("\n".join(lines))
    print(f"solved {solved}/{len(rows)}; wrote {args.out}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="minigrid-agent")
    commands = parser.add_subparsers(dest="command", required=True)

    def common(command: argparse.ArgumentParser) -> None:
        command.add_argument("--backend", choices=["torch", "jax"], default="torch")
        command.add_argument("--runs", type=Path, help="results directory (default: per backend)")
        command.add_argument("--frames", type=int, help="frame budget per env")
        command.add_argument("--seed", type=int, default=0)

    one = commands.add_parser("train", help="train a single env")
    one.add_argument("env")
    common(one)

    many = commands.add_parser("sweep", help="train every env not yet solved")
    many.add_argument("envs", nargs="*")
    common(many)
    many.add_argument("--workers", type=int)
    many.add_argument(
        "--skip-solved-elsewhere", action="store_true", help="skip envs the other backend already solved"
    )
    many.add_argument("--out", type=Path, default=Path("RESULTS.md"))

    table = commands.add_parser("report", help="write RESULTS.md from both backends' results")
    table.add_argument("--out", type=Path, default=Path("RESULTS.md"))

    commands.add_parser("list", help="list env ids")

    args = parser.parse_args()
    if args.command == "train":
        if args.backend == "jax":
            _use_apple_gpu_if_present()
        frames = args.frames or {"torch": 2_000_000, "jax": 20_000_000}[args.backend]
        result = _run_one(args.backend, args.env, frames, args.seed, args.runs or RUNS[args.backend])
        print(json.dumps(asdict(result), indent=2))
    elif args.command == "sweep":
        sweep(args)
    elif args.command == "report":
        report(args)
    else:
        print("\n".join(all_env_ids()))
