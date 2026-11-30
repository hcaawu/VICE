"""Run the paper's VICE experiments and save the Team Score Sum curves.

Examples:
    python experiments/run_paper.py                      # all problems and methods
    python experiments/run_paper.py -p abcdxy_3x2        # one problem, all methods
    python experiments/run_paper.py -p abcde_3x3 -m vice --iters 2000
"""

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vice import METHODS, PROBLEMS, config_for, run  # noqa: E402


def run_one(job):
    problem_name, method, iters, seed, out_dir = job
    problem = PROBLEMS[problem_name]
    start = time.time()
    result = run(problem, config_for(method, problem), max_iter=iters, seed=seed)
    np.savez_compressed(out_dir / f"{problem_name}_{method}.npz",
                        tss=np.array(result.tss), solutions=np.array(result.solutions, dtype=int))
    summary = dict(problem=problem_name, method=method, iterations=len(result.tss),
                   final_tss=result.tss[-1], max_tss=problem.max_team_score_sum,
                   solutions_found_at=result.solutions, top_compositions=result.top_compositions,
                   seconds=round(time.time() - start, 1))
    print(f"{problem_name:<14} {method:<10} final TSS {result.tss[-1]:5.1f}/{problem.max_team_score_sum:<3} "
          f"solutions at {result.solutions}  ({summary['seconds']}s)", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-p", "--problem", nargs="+", choices=list(PROBLEMS), default=list(PROBLEMS))
    parser.add_argument("-m", "--method", nargs="+", choices=list(METHODS), default=list(METHODS))
    parser.add_argument("--iters", type=int, default=None, help="iterations (default: the paper's setting)")
    parser.add_argument("--seed", type=int, default=3, help="random seed (the paper used 3)")
    parser.add_argument("--out", type=Path, default=Path("results"), help="output directory")
    parser.add_argument("-j", "--jobs", type=int, default=1, help="parallel processes")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    jobs = [(p, m, args.iters, args.seed, args.out) for p in args.problem for m in args.method]
    if args.jobs > 1:
        with Pool(args.jobs) as pool:
            summaries = pool.map(run_one, jobs)
    else:
        summaries = [run_one(job) for job in jobs]

    summary_path = args.out / "summary.json"
    existing = json.loads(summary_path.read_text()) if summary_path.exists() else []
    keys = {(s["problem"], s["method"]) for s in summaries}
    merged = [s for s in existing if (s["problem"], s["method"]) not in keys] + summaries
    summary_path.write_text(json.dumps(merged, indent=2))


if __name__ == "__main__":
    main()
