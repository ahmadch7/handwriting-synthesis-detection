"""Task 52: short texts written by people before 2022, for new AI pages. This checks the file; it writes nothing.

python scripts/v18_people_texts.py [data/v18_people_texts.json] [--against OTHER.json ...]      ends with 1 if a rule is broken

--against   other texts of ours (any JSON with texts in "text" or "lines"): no six words in a row may be shared with them either
The rules: 120 texts, 15 to 30 words, whole sentences, an open licence, a year before 2022, a source, no six words in a row twice, no numbers of people, mail or web addresses,
nothing about illness or faith. A name cannot be recognised by a rule, so every capital letter inside a sentence must be on the list KNOWN, which was read by eye."""
import json, re, sys
from collections import Counter
from pathlib import Path

LICENCES = {"CC0", "CC BY 4.0", "CC BY-SA 4.0", "MIT", "Unlicense", "public domain"}
NEVER = re.compile(r"\S+@\S+|https?:|www\.|\d{3,}|\b(cancer|disease|illness|sick|dementia|depress\w*|disorder|suicid\w*|patients?|diabet\w*|church|pray\w*|god|jesus|christ\w*|muslim\w*|islam\w*|jew\w*|bible|orthodox|hindu\w*|covid\w*|sex\w*)\b", re.I)
KNOWN = set("""I I'm I'd I've I'll I'm Q 0V 2.5V 5V EQ FM C Oscillator HUF Karta Article State TeX LaTeX GDP GNP R&D Dirac Sea PA Cramer's V Pearson's
Granny Smiths Toontown READMEs Slack TL New York City Amelia CPAN Perl PSI Stan's Schrader Croatia Asia Asian Slovenia Austria Switzerland Turkish Luxembourg Liechtenstein Pilot Butte T LoR
Nintendo IV Method Initial Rates X Greek Levins Saute Bush Bay""".split())
MANY, LEAST, MOST, SHARED = 120, 15, 30, 6


def words(t): return re.findall(r"[a-z0-9']+", t.lower())


def runs(t, n=SHARED): w = words(t); return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def capitals(t):
    """Words with a capital letter that do not start a sentence and are not known."""
    out = []
    for s in re.split(r"(?<=[.!?:;])\s+[\"'(-]*|^[\"'(-]*", t): out += [w for w in (x.strip("\"'(),.;:!?-") for x in s.split()[1:]) if re.search(r"[A-Z]", w) and w not in KNOWN]
    return out


def other_texts(f):
    def walk(x):
        if isinstance(x, dict):
            if isinstance(x.get("text"), str): yield x["text"]
            if isinstance(x.get("lines"), list): yield " ".join(map(str, x["lines"]))
            for v in x.values(): yield from walk(v) if isinstance(v, (dict, list)) else ()
        elif isinstance(x, list):
            for v in x: yield from walk(v)
    return list(walk(json.loads(Path(f).read_text(encoding="utf-8"))))


def check(X, against=(), many=MANY):
    """The broken rules as sentences; empty when all is well."""
    bad = [] if len(X) == many else [f"{len(X)} texts instead of {many}"]; seen = {}; old = {r for t in against for r in runs(t)}
    if len({x.get("id") for x in X}) != len(X): bad.append("an id stands twice")
    for x in X:
        i, t = x.get("id"), x.get("text", ""); n = len(t.split()); say = lambda why: bad.append(f"{i}: {why}")
        if set(x) != {"id", "text", "kind", "source", "licence", "year"}: say("other fields than agreed"); continue
        if not LEAST <= n <= MOST: say(f"{n} words")
        if not re.match(r"[A-Z\"']", t) or not re.search(r"[.!?][\"')]?$", t) or t != " ".join(t.split()): say("not whole sentences, or odd spaces")
        if not t.isascii(): say("characters the drawing tools may not know")
        if x["kind"] not in ("study", "ordinary"): say("kind")
        if x["licence"] not in LICENCES: say(f"licence {x['licence']!r}")
        if not isinstance(x["year"], int) or x["year"] >= 2022: say(f"year {x['year']!r}")
        if not x["source"]: say("no source")
        if m := NEVER.search(t): say(f"not allowed: {m[0]!r}")
        if c := capitals(t): say(f"a name? {c}")
        for r in runs(t):
            if r in seen: say(f"shares six words with {seen[r]}: {' '.join(r)!r}"); break
            if r in old: say(f"shares six words with another set: {' '.join(r)!r}"); break
        seen |= {r: i for r in runs(t)}
    return bad


if __name__ == "__main__":
    a = sys.argv[1:]; k = a.index("--against") if "--against" in a else len(a); f = a[0] if k else "data/v18_people_texts.json"; X = json.loads(Path(f).read_text(encoding="utf-8")); bad = check(X, [t for o in a[k + 1:] for t in other_texts(o)])
    print(len(X), "texts;", dict(Counter(x["kind"] for x in X)), dict(Counter(x["licence"] for x in X)), len({x["source"].split(" at ")[0] for x in X}), "sources, years", min(x["year"] for x in X), "to", max(x["year"] for x in X)); print("\n".join(bad) or "all rules hold"); sys.exit(bool(bad))
