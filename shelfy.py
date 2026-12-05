"""
Shelfy - find any PDF instantly.

Setup:   pip install pypdf
Usage:
  python shelfy.py index ~/Documents/Notes   # scan + auto-tag + shelve PDFs
  python shelfy.py search "newton force"     # fast search (also learns your vocabulary)
  python shelfy.py open 3                    # open PDF with id 3
  python shelfy.py shelves                   # bookshelf view, in sequence
  python shelfy.py vocab add torque entropy  # teach it your important words
Edit shelves.json to define your own shelves and their subject words.
"""
import sqlite3, re, sys, os, json, math, subprocess, platform
from collections import Counter
from pathlib import Path
from pypdf import PdfReader

DB, SHELVES = "shelfy.db", "shelves.json"
STOP = set("""the a an and or of to in is are was were be for on with as by at from that this it its into than
then which who what when where how not can will have has had also such these those their there they you your
we our if but so do does did may more most other some any all one two page figure""".split())
DEFAULT_SHELVES = {
    "Physics": ["force", "energy", "velocity", "momentum", "wave", "optics"],
    "Maths": ["integral", "matrix", "derivative", "theorem", "equation", "vector"],
    "Programming": ["function", "loop", "array", "pointer", "class", "algorithm"],
    "Chemistry": ["reaction", "molecule", "acid", "bond", "organic", "mole"],
}


def db():
    c = sqlite3.connect(DB)
    c.executescript("""
    CREATE TABLE IF NOT EXISTS docs(id INTEGER PRIMARY KEY, path TEXT UNIQUE, title TEXT,
                                    shelf TEXT, keywords TEXT, mtime REAL);
    CREATE VIRTUAL TABLE IF NOT EXISTS fts USING fts5(title, keywords, body);
    CREATE TABLE IF NOT EXISTS vocab(word TEXT PRIMARY KEY, weight INTEGER DEFAULT 1);
    """)
    return c


def words(text):
    return [w for w in re.findall(r"[a-zA-Z][a-zA-Z\-]{2,}", text.lower()) if w not in STOP]


def natural(s):  # "Unit 2" < "Unit 10"
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def load_shelves():
    if not os.path.exists(SHELVES):
        json.dump(DEFAULT_SHELVES, open(SHELVES, "w"), indent=2)
    return json.load(open(SHELVES))


def extract(path, max_pages=40):
    try:
        r = PdfReader(path)
        return " ".join((p.extract_text() or "") for p in r.pages[:max_pages])
    except Exception:
        return ""


def make_keywords(text, title, vocab, n=12):
    cnt = Counter(words(text))
    for w in words(title.replace("_", " ")):
        cnt[w] += 5  # filename words matter
    # words you care about get boosted (up to 6x)
    score = {w: c * (1 + min(vocab.get(w, 0), 5)) for w, c in cnt.items()}
    return [w for w, _ in sorted(score.items(), key=lambda x: -x[1])[:n]]


def pick_shelf(text, shelves):
    cnt, best, best_score = Counter(words(text)), "Unsorted", 0
    for name, terms in shelves.items():
        s = sum(cnt[t] for t in terms)
        if s > best_score:
            best, best_score = name, s
    return best


def index(folder):
    c, shelves = db(), load_shelves()
    vocab = dict(c.execute("SELECT word, weight FROM vocab"))
    new = 0
    for p in Path(folder).expanduser().rglob("*.pdf"):
        mt = p.stat().st_mtime
        row = c.execute("SELECT id, mtime FROM docs WHERE path=?", (str(p),)).fetchone()
        if row and row[1] == mt:
            continue
        text = extract(str(p))
        title = p.stem
        kws = make_keywords(text, title, vocab)
        shelf = pick_shelf(text + " " + title, shelves)
        if row:
            c.execute("DELETE FROM fts WHERE rowid=?", (row[0],))
            c.execute("UPDATE docs SET title=?, shelf=?, keywords=?, mtime=? WHERE id=?",
                      (title, shelf, ", ".join(kws), mt, row[0]))
            did = row[0]
        else:
            did = c.execute("INSERT INTO docs(path,title,shelf,keywords,mtime) VALUES(?,?,?,?,?)",
                            (str(p), title, shelf, ", ".join(kws), mt)).lastrowid
        c.execute("INSERT INTO fts(rowid,title,keywords,body) VALUES(?,?,?,?)",
                  (did, title, " ".join(kws), text))
        new += 1
        print(f"  [{shelf}] {title}  ->  {', '.join(kws[:5])}")
    c.commit()
    print(f"\nIndexed {new} new/updated PDFs.")


def search(query):
    c = db()
    terms = words(query)
    for t in terms:  # learn vocabulary from what you search
        c.execute("INSERT INTO vocab(word) VALUES(?) ON CONFLICT(word) DO UPDATE SET weight=weight+1", (t,))
    c.commit()
    if not terms:
        return print("Type some words to search.")
    q = " OR ".join(f'"{t}"*' for t in terms)
    rows = c.execute("""SELECT d.id, d.shelf, d.title, d.keywords FROM fts
                        JOIN docs d ON d.id = fts.rowid
                        WHERE fts MATCH ? ORDER BY bm25(fts, 5.0, 10.0, 1.0) LIMIT 10""", (q,)).fetchall()
    if not rows:
        return print("No match. Try a related word.")
    for i, shelf, title, kws in rows:
        print(f"#{i:<3} [{shelf}] {title}\n     tags: {kws}")
    print("\nOpen one with:  python shelfy.py open <id>")


def open_pdf(i):
    row = db().execute("SELECT path FROM docs WHERE id=?", (i,)).fetchone()
    if not row:
        return print("No PDF with that id.")
    p, sysname = row[0], platform.system()
    if sysname == "Windows":
        os.startfile(p)
    elif sysname == "Darwin":
        subprocess.run(["open", p])
    else:
        subprocess.run(["xdg-open", p])


def show_shelves():
    c = db()
    shelves = sorted({r[0] for r in c.execute("SELECT shelf FROM docs")})
    for s in shelves:
        books = sorted(c.execute("SELECT id, title FROM docs WHERE shelf=?", (s,)).fetchall(),
                       key=lambda b: natural(b[1]))
        print(f"\n=== {s.upper()} SHELF ({len(books)}) " + "=" * 20)
        print(" ".join(f"|{t[:14]}|" for _, t in books))
        for i, t in books:
            print(f"   #{i:<3} {t}")


def vocab_cmd(args):
    c = db()
    if args[:1] == ["add"]:
        for w in args[1:]:
            c.execute("INSERT INTO vocab(word,weight) VALUES(?,3) ON CONFLICT(word) DO UPDATE SET weight=weight+3", (w.lower(),))
        c.commit()
        print("Added. Re-run `index` (delete shelfy.db first) to retag old PDFs.")
    else:
        for w, wt in c.execute("SELECT word, weight FROM vocab ORDER BY weight DESC LIMIT 30"):
            print(f"{w:<20}{wt}")


if __name__ == "__main__":
    a = sys.argv[1:]
    cmds = {"index": lambda: index(a[1]), "search": lambda: search(" ".join(a[1:])),
            "open": lambda: open_pdf(int(a[1])), "shelves": show_shelves, "vocab": lambda: vocab_cmd(a[1:])}
    if not a or a[0] not in cmds:
        print(__doc__)
    else:
        cmds[a[0]]()
