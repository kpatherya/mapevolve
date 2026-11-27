"""python -m policy_benchmark <command> [options]

  validate   check the manifest (and, with an image folder, files and hashes)
  split      check the dev / held-out split shared with the frozen MEI cases (--build to rebuild)
  prepare    make the upright, GPS-free copies that are sent to models
  collect    classify every case with Jev and run every pool model on it (cached; costs money)
  read       fill in the verdict form for each answer (cached; costs a little)
  report     score every policy and write policy_benchmark/results/
  handcheck  export the answers people should check by hand
  explain    walk example cases through every step (Jev, action, router tables, every policy and model)
"""

from __future__ import annotations

import sys


def main() -> int:
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        return 0
    cmd, rest = sys.argv[1], sys.argv[2:]
    if cmd == "validate":
        from policy_benchmark.validate import main as run
    elif cmd == "explain":
        from policy_benchmark.explain import main as run
    elif cmd == "split":
        from policy_benchmark.final_split import main as run
    elif cmd == "prepare":
        from policy_benchmark.prepare import main as run
    elif cmd == "collect":
        from policy_benchmark.collect import main as run
    elif cmd == "read":
        from policy_benchmark.extract import main as run
    elif cmd == "report":
        from policy_benchmark.report import main as run
    elif cmd == "handcheck":
        from policy_benchmark.handcheck import main as run
    else:
        print(f"unknown command {cmd!r}\n{__doc__}")
        return 2
    return run(rest)


if __name__ == "__main__":
    sys.exit(main())
