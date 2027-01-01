"""Task AA (26): counts in, an honest sentence out.   Rules: docs/v18_say_plan.md

python scripts/v18_say.py people --people 100 --flagged 0 --no-answer 4 --kind "phone photos" --date "3 May 2027" --largest-group 10
python scripts/v18_say.py tool --tool "Qwen-Image-2512" --pages 72 --caught 0 --no-answer 7 --prompts "our own prompts" --detector "this site's detector" --date "31 December 2026"
python scripts/v18_say.py tables          the tables of the report, and the simulation that checks the sentences -> results/v18_say.json
Nothing it prints goes online by itself. Only the owner decides that."""
import argparse, json, re
from functools import lru_cache
from math import comb, exp, lgamma
from pathlib import Path

import numpy as np

ALIKE, SIZES = .3, (20, 50, 100, 150)
FORBIDDEN = re.compile(r"(?<!\d)0 ?%|accura|reliab|detects? AI|\bsafe|proven|guarantee|never wrong", re.I)


@lru_cache(None)
def group(p, size, alike):
    """Chance of 0, 1, 2 ... flagged people in one group whose members are alike (beta-binomial)."""
    if size == 1: return np.array([1 - p, p])
    if alike <= 0: return np.array([comb(size, k) * p ** k * (1 - p) ** (size - k) for k in range(size + 1)])
    a, b = p * (1 - alike) / alike, (1 - p) * (1 - alike) / alike; B = lambda x, y: lgamma(x) + lgamma(y) - lgamma(x + y); return np.array([comb(size, k) * exp(B(k + a, size - k + b) - B(a, b)) for k in range(size + 1)])


def few(k, n, p, size=1, alike=ALIKE):
    """Chance of k or fewer flagged among n people who come in groups of this size."""
    d = np.array([1.])
    for s in [size] * (n // size) + ([n % size] if n % size else []): d = np.convolve(d, group(p, s, alike if s > 1 else 0))[:k + 1]
    return float(d.sum())


@lru_cache(None)
def one_in(k, n, size=1):
    """N of "up to 1 in N people"."""
    lo, hi = 1e-9, 1 - 1e-9
    for _ in range(40): m = (lo + hi) / 2; lo, hi = (m, hi) if few(k, n, m, size) > .05 else (lo, m)
    return int(1 / hi)


def check(text):
    """Rules 4 and 5."""
    if len(text.split()) > 30: raise SystemExit("stopped: more than 30 words. Use shorter names: " + text)
    if FORBIDDEN.search(text): raise SystemExit("stopped: a word that is not allowed: " + text)
    for part in re.split(r"[.,:;()]", text):
        if re.search(r"\d+ (people )?(were )?flagged|caught \d+", part) and not re.search(r"\d+ of \d+", part): raise SystemExit("stopped: a part of the sentence, cut out, says more than the whole: " + part)
    return text


def need(**k):
    for a, v in k.items():
        if v is None or v == "": raise SystemExit(f"stopped: {a.replace('_', ' ')} is missing. Without it the sentence would hide something")


def people(people=None, flagged=None, no_answer=None, kind=None, date=None, largest_group=None, pages=None, release=False):
    need(people=people, flagged=flagged, no_answer=no_answer, kind=kind, date=date, largest_group=largest_group)
    if pages is not None and pages <= people: raise SystemExit("stopped: fewer pages than people? Count people, not pages")
    n = people - no_answer
    if not 0 <= flagged <= n or no_answer < 0 or not 1 <= largest_group <= people: raise SystemExit("stopped: these counts do not fit together")
    if re.search(r"page", kind, re.I): raise SystemExit('stopped: say what kind of picture (scans, phone photos), and count people, not pages')
    if release and people < 100: raise SystemExit("stopped: no release sentence below 100 people")
    who = f"{date}, {kind}, {no_answer} without an answer"
    if people < 50: return check(f"Tried on only {people} people ({who}): too few to say how often people are wrongly flagged. Here: {flagged} of {n} people.")
    N = one_in(flagged, n, largest_group); rate = f"Up to 1 in {N} people" if N > 1 else "More than half of all people"; return check(f"{rate} could be wrongly flagged. Test: {flagged} of {n} people flagged ({who})." + (" Too few for a release." if people < 100 else ""))


def tool(tool=None, pages=None, caught=None, no_answer=None, prompts=None, detector=None, date=None, short=False):
    need(tool=tool, pages=pages, caught=caught, no_answer=no_answer, prompts=prompts, detector=detector, date=date)
    if not 0 <= caught <= pages - no_answer: raise SystemExit("stopped: these counts do not fit together")
    told = f"caught {caught} of {pages} {tool} pages ({date}, {prompts}, {no_answer} without an answer). Other tools may be missed."; return check(f"{detector[0].upper() + detector[1:]} {told}" if short else f"AI pages can be missed: {detector} {told}")


TEACHERS = "A flag is a reason to talk, never proof: where few pages are AI, half or more of the flagged pages can be by real people."


def tables():
    res = {"up to 1 in N people, each on their own": {f"{n} people": {f"{k} flagged": one_in(k, n) for k in range(4)} for n in SIZES}, "the same, people in groups of ten": {f"{n} people": {f"{k} flagged": one_in(k, n, 10) for k in range(4)} for n in SIZES}}
    res["of 100 flagged pages, how many are AI, if 60% of AI pages are caught"] = {f"{int(a * 100)}% of the pages are AI": {f"{f:.1%} of real pages flagged": round(100 * .6 * a / (.6 * a + f * (1 - a))) for f in (.03, .058, .14)} for a in (.05, .2, .5)}
    rng, worst = np.random.default_rng(26), {}
    for n in SIZES[1:]:
        for size, alike in ((1, 0.), (10, 0.), (10, .1), (10, .3), (10, .5)):
            low = (1., 0.)
            for p in (.002, .005, .01, .015, .02, .025, .03, .04, .05, .06, .08, .1, .13, .16, .2, .25, .3, .4):
                P = np.full((10000, n // size), p) if not alike else rng.beta(p * (1 - alike) / alike, (1 - p) * (1 - alike) / alike, (10000, n // size)); k = rng.binomial(size, P).sum(1); N = np.array([one_in(int(v), n, size) for v in range(k.max() + 1)])[k]; low = min(low, (float(((p <= 1 / N) | (N == 1)).mean()), p))
            worst[f"{n} people, " + ("each on their own" if size == 1 else f"groups of ten, alike {alike}")] = {"true in": round(low[0], 4), "worst at a true rate of": low[1]}
    res["simulation, 10,000 tests each: the sentence is true in (lowest over 18 true rates)"] = worst; res["rule 3 holds up to alike 0.3"] = all(v["true in"] >= .95 - .0022 for k, v in worst.items() if "0.5" not in k)          # 0.0022: one standard error of the simulation
    res["sentences"] = {f"{n} people, {k} flagged" + (", groups of ten" if g > 1 else ""): people(n, k, 0, "phone photos", "3 May 2027", g) for n in SIZES for k in range(4) for g in (1, 10)}; V9 = dict(tool="Qwen-Image-2512", pages=72, caught=0, no_answer=7, prompts="our own prompts", detector="this site's detector", date="31 December 2026"); res["V9, two wordings"] = [tool(**V9), tool(**V9, short=True)]; res["for teachers"] = TEACHERS
    Path("results/v18_say.json").write_text(json.dumps(res, indent=1) + "\n"); print(json.dumps(res, indent=1)); return res


def main(argv=None):
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="do", required=True); q = sub.add_parser("people"); [q.add_argument(a, type=int) for a in ("--people", "--flagged", "--no-answer", "--largest-group", "--pages")]; q.add_argument("--kind"); q.add_argument("--date"); q.add_argument("--release", action="store_true")
    q = sub.add_parser("tool"); [q.add_argument(a, type=int) for a in ("--pages", "--caught", "--no-answer")]; [q.add_argument(a) for a in ("--tool", "--prompts", "--detector", "--date")]; q.add_argument("--short", action="store_true"); sub.add_parser("tables"); o = vars(ap.parse_args(argv)); do = o.pop("do")
    if do == "tables": return tables()
    s = {"people": people, "tool": tool}[do](**o); print(s); return s


if __name__ == "__main__":
    main()
