"""Night check of task 51: how often does the rule choose B when A and B are truly the SAME?   Findings: reports/V18_CLOUD_Night_Checks.txt

python scripts/v18_night_ab_check.py FOLDER_WITH_v18_ab_rule.py [HARM_STEP]      about half a minute on 4 cores

Uses the made-up scores of v18_ab_rule.py and adds two things that its simulation leaves out: student pages stand a little higher in ALL FOUR readers, and every reader has its own luck with student pages."""
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, sys.argv[1]); import v18_ab_rule as R  # noqa: E402
STEP = float(sys.argv[2]) if len(sys.argv) > 2 else R.HARM_STEP


def one(job):
    both, luck, s = job; R.HARM_STEP = STEP; r = np.random.default_rng([52, s]); d = R.made(np.random.default_rng([51, s]))
    for v in "AB":
        for reader in d[v]:
            lift = both + (r.normal(0, luck) if luck else 0)
            for p in reader["real"]: p[2] += lift * (p[1] == "student")
    return R.decide(d, draws=200)["decision"] == "B"


if __name__ == "__main__":
    for both, luck in ((0., 0.), (.7, 0.), (.7, .25), (.7, .4), (1.2, 0.), (1.2, .25), (1.2, .4)):
        with Pool(4) as p: print(f"students higher by {both} in A and in B, own luck {luck}: B chosen in {100 * np.mean(p.map(one, [(both, luck, s) for s in range(200)], chunksize=10)):.1f} of 100")
