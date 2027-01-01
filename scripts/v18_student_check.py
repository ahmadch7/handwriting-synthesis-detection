"""Task AE (30a): checks the bank of student texts.

python scripts/v18_student_check.py data/v18_student_texts.json          the whole bank, with split and overlaps
python scripts/v18_student_check.py --part student_parts/A.json          one part while it is being written (no split, no totals)

One text = {"id", "split": "train"|"practice", "level": "school"|"high school"|"college", "subject", "language": "en"|"fr"|"es"|"de"|"it"|"nl", "title", "text", "worked": true|false, "mistakes": [...], "sums": [...], "looks": [3]}
  text      25 to 60 words, at least 5 lines (\\n). Crossed-out writing stands between ~~ and ~~, the right version follows it
  mistakes  everything that is wrong or crossed out ON PURPOSE: {"written": as it stands in the text, "right": what it should be, "kind": "spelling"|"sum"|"grammar"|"crossed out"|"unfinished"}
  sums      every sum that the text states, so that a program can check it: {"left": "0.5*1200*15**2", "right": "135000", "ok": true}. ok false = wrong on purpose, then it is in mistakes too. ~ 1% rounding is allowed
  looks     neat, everyday, hurried: {"style", "pen", "paper", "hand", "photo"}"""
import ast, json, math, re, sys
from collections import Counter
from pathlib import Path

LEVELS, LANGS, KINDS, STYLES = ("school", "high school", "college"), ("en", "fr", "es", "de", "it", "nl"), ("spelling", "sum", "grammar", "crossed out", "unfinished"), ("neat", "everyday", "hurried")
NEGATIVE = re.compile(r"\b(not|no|never|without|none|nothing|avoid|isn't|doesn't|don't|free of|lacks?|un(?:tidy|even|ruled|lined))\b", re.I)          # picture tools draw the word after "not"; "uneven", "unlined" and so on are allowed below
ALLOWED = re.compile(r"\bun(?:tidy|even|ruled|lined)\b", re.I)
TITLES = re.compile(r"\b(Mr|Mrs|Ms|Miss|Dr|Prof|Professor|Herr|Frau|Madame|Monsieur|Señor|Señora|Signor|Signora|Meneer|Mevrouw)\.? [A-ZÉÄÖÜ]")
words = lambda t: re.findall(r"[^\W_]+(?:['’][^\W_]+)*", t.lower())


def value(s):
    """Arithmetic only: numbers, + - * / **, brackets and a few functions."""
    F = {k: getattr(math, k) for k in ("sqrt", "sin", "cos", "tan", "log", "log10", "exp", "radians", "degrees", "asin", "acos", "atan", "factorial", "comb")} | {"abs": abs, "round": round, "pi": math.pi, "e": math.e}; O = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b, ast.Div: lambda a, b: a / b, ast.Pow: lambda a, b: a ** b, ast.Mod: lambda a, b: a % b, ast.FloorDiv: lambda a, b: a // b}
    def go(n):
        if isinstance(n, ast.Expression): return go(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)): return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in O: return O[type(n.op)](go(n.left), go(n.right))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)): return -go(n.operand) if isinstance(n.op, ast.USub) else go(n.operand)
        if isinstance(n, ast.Name) and n.id in F: return F[n.id]
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in F: return F[n.func.id](*map(go, n.args))
        raise ValueError(f"not arithmetic: {s}")
    return float(go(ast.parse(str(s), mode="eval")))


def one(x):
    """What is wrong with one text."""
    bad = []; say = bad.append; need = ("id", "level", "subject", "language", "title", "text", "worked", "mistakes", "sums", "looks"); miss = [k for k in need if k not in x]
    if miss: return [f"missing {miss}"]
    n = len(x["text"].split()); lines = [l for l in x["text"].split("\n") if l.strip()]
    if not 25 <= n <= 60: say(f"{n} words, 25 to 60 are wanted")
    if len(lines) < 5: say(f"{len(lines)} lines, at least 5 are wanted")
    if max(map(len, lines)) > 75: say("a line is longer than 75 characters")
    if x["level"] not in LEVELS or x["language"] not in LANGS or not isinstance(x["worked"], bool): say("level, language or worked is not allowed")
    if x["text"].count("~~") % 2: say("~~ is not closed")
    for m in x["mistakes"]:
        if set(m) != {"written", "right", "kind"} or m["kind"] not in KINDS: say(f"a mistake needs written, right and a known kind: {m}")
        elif m["written"] not in x["text"]: say(f"this mistake does not stand in the text: {m['written']!r}")
    for c in re.findall(r"~~(.+?)~~", x["text"], re.S):
        if not any(c.strip() in m["written"] or m["written"].strip("~ ") in c for m in x["mistakes"] if m["kind"] in ("crossed out", "sum")): say(f"crossed out, but not in mistakes: {c!r}")
    for s in x["sums"]:
        try: a, b = value(s["left"]), value(s["right"]); right = math.isclose(a, b, rel_tol=.011, abs_tol=1e-9)
        except Exception as e: say(f"a sum cannot be read: {s} ({e})"); continue
        if right != s["ok"]: say(f"{s['left']} is {a:.6g}, {s['right']} is written, marked {'right' if s['ok'] else 'wrong'}")
    if any(not s.get("ok", True) for s in x["sums"]) and not any(m["kind"] in ("sum", "crossed out") for m in x["mistakes"]): say("a wrong sum is not in mistakes")
    if x["worked"] and not x["sums"]: say("a worked problem without sums")
    if TITLES.search(x["text"] + " " + x["title"]): say("a person's name with a title")
    if [l.get("style") for l in x["looks"]] != list(STYLES): say("looks must be neat, everyday, hurried")
    for l in x["looks"]:
        if set(l) != {"style", "pen", "paper", "hand", "photo"} or not all(str(l.get(k, "")).strip() for k in ("pen", "paper", "hand", "photo")): say("a look needs pen, paper, hand and photo")
        t = " ".join(str(v) for v in l.values()); hit = [w for w in NEGATIVE.findall(t) if not ALLOWED.search(w)]
        if hit: say(f"a look says what is NOT wanted: {hit}")
    return bad


def six(t): w = words(t.replace("~~", " ")); return {tuple(w[i:i + 6]) for i in range(len(w) - 5)}


def overlaps(X, others=()):
    """Six words in a row that two texts share, or a text and an older list of mine."""
    seen, out = {}, []
    for name, t in others:
        for s in six(t): seen.setdefault(s, name)
    for x in X:
        for s in six(x["text"]):
            if s in seen and seen[s] != x["id"]: out.append((x["id"], seen[s], " ".join(s)))
            seen.setdefault(s, x["id"])
    return out


def mine():
    """My older lists. The sealed 80 prompts are NOT opened and not compared."""
    sys.path.insert(0, str(Path(__file__).resolve().parent)); import v18_letters_make as M, v18_sheets as S
    return [("v18_letters_make", t) for t in (*M.TEXTS, *M.PRINT)] + [("v18_sheets", f"{a} {b}") for a, b in S.TOPICS]


def main(argv=None):
    a = argv or sys.argv[1:]; part = "--part" in a; f = Path([x for x in a if x != "--part"][0]); X = json.loads(f.read_text(encoding="utf-8")); n = 0; say = lambda *t: print(*t)
    for x in X:
        for b in one(x): say(x.get("id"), "-", b); n += 1
    for i, c in Counter(x["id"] for x in X).items():
        if c > 1: say("the id is there twice:", i); n += 1
    for i, j, s in overlaps(X, [] if part else mine()): say(f"{i} and {j} share six words: {s}"); n += 1
    looks = Counter(json.dumps(l, sort_keys=True) for x in X for l in x["looks"]); twice = sum(c - 1 for c in looks.values()); n += twice; say("looks that are there twice:", twice) if twice else None; c = lambda k: dict(Counter(x[k] for x in X))
    if not part:
        t = sum(x["split"] == "train" for x in X); p = sum(x["split"] == "practice" for x in X); foreign = sum(x["language"] != "en" for x in X) / len(X); worked = sum(x["worked"] for x in X) / len(X)
        for ok, why in ((len(X) == 400 and t == 300 and p == 100, f"{len(X)} texts, {t} train, {p} practice; 400, 300, 100 are wanted"), (.18 <= foreign <= .22, f"{foreign:.0%} in another language, one in five is wanted"), (.3 <= worked <= .4, f"{worked:.0%} worked problems, a third is wanted"), (min(c("level").values()) >= .25 * len(X), "a level has under a quarter"), (len(c("subject")) >= 18, "under 18 subjects")):
            if not ok: say(why); n += 1
    say(f"{len(X)} texts |", c("level"), c("language"), "| worked", sum(x["worked"] for x in X), "| with a mistake on purpose", sum(bool(x["mistakes"]) for x in X), "| subjects", len(c("subject"))); say("ALL CHECKS PASSED" if not n else f"{n} PROBLEMS"); return n


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
