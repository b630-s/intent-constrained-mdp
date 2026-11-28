"""Run the experiments and make the figures.

    python run_all.py            # all experiments, then figures
    python run_all.py e1 e4      # selected experiments, then figures
    python run_all.py --plots    # figures only, from results/*.json
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import experiments  # noqa: E402
import plots  # noqa: E402
import sensitivity  # noqa: E402

EXPERIMENTS = {**experiments.ALL, "e8": sensitivity.e8_sensitivity}


def record_environment():
    """Write software versions, machine and code revision next to the results."""
    import json
    import platform
    import subprocess
    import matplotlib
    import numpy
    import scipy
    try:
        rev = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                             cwd=Path(__file__).resolve().parent).stdout.strip()
        # source files only: results/ and figures/ are rewritten by this run
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", ".", ":!results", ":!figures"],
                                    capture_output=True, text=True,
                                    cwd=Path(__file__).resolve().parent).stdout.strip())
    except OSError:
        rev, dirty = None, None
    env = {"python": platform.python_version(), "numpy": numpy.__version__,
           "scipy": scipy.__version__, "matplotlib": matplotlib.__version__,
           "platform": platform.platform(), "machine": platform.processor(),
           "source_revision": rev, "source_uncommitted_changes": dirty}
    out = experiments.RESULTS / "environment.json"
    out.write_text(json.dumps(env, indent=2))
    print(f"wrote {out}")


def main(argv):
    if "--plots" not in argv:
        record_environment()
        keys = [a for a in argv if a in EXPERIMENTS] or list(EXPERIMENTS)
        for k in keys:
            t0 = time.perf_counter()
            print(f"== {k}", flush=True)
            EXPERIMENTS[k]()
            print(f"   {time.perf_counter() - t0:.1f}s", flush=True)
        # E10 scores recorded parser outputs; recording them needs an API key
        # and is done separately with `python parser_study.py run`.
        import parser_study
        if parser_study.OUTPUTS.exists():
            print("== e10", flush=True)
            parser_study.evaluate()
    plots.main()


if __name__ == "__main__":
    main(sys.argv[1:])
