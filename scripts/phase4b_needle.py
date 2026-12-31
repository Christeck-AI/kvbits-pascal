#!/usr/bin/env python3
"""Phase 4b needle gate (RULER-style, ES/EN separate).
Families: s (single), mk (multi-key), mv (multi-value), vt (variable tracking).
Cells: lang x length(8k/32k/64k target prompt tokens), n=40/cell (10/family),
depths spread 5-95%. Same prompts for exact and codec (paired, seed fixed).
Filler: public-domain corpus on test-machine (Quijote ES / Pride EN), slices rotated by
trial so prompts differ; needle inserted at depth fraction of filler chars.
Resumable: appends jsonl, skips trial ids already present.
Usage: phase4b_needle.py LABEL OUTFILE.jsonl [lengths_csv]
"""
import json, os, pathlib, random, sys, time, urllib.request, zlib

BASE = "http://127.0.0.1:8080/v1/chat/completions"
CORPUS = pathlib.Path.home() / "$WORKDIR/kvbits-pascal/corpus"
CHARS_PER_TOK = {"es": 3.49, "en": 4.14}   # EN measured needle trial usage; ES scaled by same ratio vs 4a

def corpus_text(lang):
    name = "quijote_es.txt" if lang == "es" else "pride_en.txt"
    t = (CORPUS / name).read_text(encoding="utf-8", errors="ignore")
    i = t.find("*** START")
    if i >= 0:
        t = t[t.find("\n", i) + 1:]
    return t

TEXT = {lang: corpus_text(lang) for lang in ("es", "en")}

def filler(lang, nchars, offset):
    t = TEXT[lang]
    out = []
    pos = offset % len(t)
    while sum(len(x) for x in out) < nchars:
        take = min(nchars - sum(len(x) for x in out), len(t) - pos)
        out.append(t[pos:pos + take])
        pos = 0
    return "".join(out)

WORDS = {
    "es": ["zorro", "luna", "rio", "piedra", "viento", "casa", "libro", "tren",
           "mar", "sol", "nube", "puente", "jardin", "fuego", "nieve", "torre"],
    "en": ["fox", "moon", "river", "stone", "wind", "house", "book", "train",
           "sea", "sun", "cloud", "bridge", "garden", "fire", "snow", "tower"],
}

def code(rng, lang):
    return "%s-%d" % (rng.choice(WORDS[lang]), rng.randint(1000, 9999))

def make_trial(lang, length, family, idx):
    rng = random.Random(zlib.crc32(("%s-%d-%s-%d" % (lang, length, family, idx)).encode()))
    depth = 0.05 + 0.90 * ((idx * 37) % 10) / 9.0
    margin = int(os.environ.get('KVBITS_NEEDLE_MARGIN', '1024'))
    target_chars = int((length - margin) * CHARS_PER_TOK[lang])  # margin for instruction/needle/gen
    offset = rng.randint(0, 500000)
    if family == "s":
        val = code(rng, lang)
        if lang == "es":
            needle = "\n\nDato importante: la clave secreta del archivo es %s. Recuerdala.\n\n" % val
            q = "\n\nPregunta: ¿cuál es la clave secreta del archivo? Responde solo con la clave."
        else:
            needle = "\n\nImportant fact: the secret key of the archive is %s. Remember it.\n\n" % val
            q = "\n\nQuestion: what is the secret key of the archive? Answer with only the key."
        expect = [val]
        needles = [(depth, needle)]
    elif family == "mk":
        keys = ["alfa", "bravo", "charlie", "delta"] if lang == "es" else ["alpha", "bravo", "charlie", "delta"]
        vals = [code(rng, lang) for _ in keys]
        ask = rng.randrange(4)
        needles = []
        for i, (k, v) in enumerate(zip(keys, vals)):
            d = min(0.97, max(0.03, depth + (i - 1.5) * 0.18))
            if lang == "es":
                needles.append((d, "\n\nDato: la clave del cajón %s es %s.\n\n" % (k, v)))
            else:
                needles.append((d, "\n\nFact: the key of drawer %s is %s.\n\n" % (k, v)))
        if lang == "es":
            q = "\n\nPregunta: ¿cuál es la clave del cajón %s? Responde solo con la clave." % keys[ask]
        else:
            q = "\n\nQuestion: what is the key of drawer %s? Answer with only the key." % keys[ask]
        expect = [vals[ask]]
    elif family == "mv":
        vals = [code(rng, lang) for _ in range(4)]
        needles = []
        for i, v in enumerate(vals):
            d = min(0.97, max(0.03, depth + (i - 1.5) * 0.18))
            if lang == "es":
                needles.append((d, "\n\nDato: uno de los códigos del cofre es %s.\n\n" % v))
            else:
                needles.append((d, "\n\nFact: one of the codes of the chest is %s.\n\n" % v))
        if lang == "es":
            q = "\n\nPregunta: enumera los cuatro códigos del cofre, separados por comas. Responde solo con los códigos."
        else:
            q = "\n\nQuestion: list the four codes of the chest, separated by commas. Answer with only the codes."
        expect = vals
    elif family == "vt":
        vals = [code(rng, lang) for _ in range(3)]
        names = ["X1", "X2", "X3", "X4"]
        needles = []
        if lang == "es":
            stmts = ["\n\nDato: %s vale %s.\n\n" % (names[0], vals[0]),
                     "\n\nDato: %s vale lo mismo que %s.\n\n" % (names[1], names[0]),
                     "\n\nDato: %s vale lo mismo que %s.\n\n" % (names[2], names[1]),
                     "\n\nDato: %s vale lo mismo que %s.\n\n" % (names[3], names[2])]
            q = "\n\nPregunta: ¿cuánto vale X4? Responde solo con el valor."
        else:
            stmts = ["\n\nFact: %s equals %s.\n\n" % (names[0], vals[0]),
                     "\n\nFact: %s equals %s.\n\n" % (names[1], names[0]),
                     "\n\nFact: %s equals %s.\n\n" % (names[2], names[1]),
                     "\n\nFact: %s equals %s.\n\n" % (names[3], names[2])]
            q = "\n\nQuestion: what does X4 equal? Answer with only the value."
        for i, st in enumerate(stmts):
            d = min(0.97, max(0.03, depth + (i - 1.5) * 0.18))
            needles.append((d, st))
        expect = [vals[0]]
    else:
        raise ValueError(family)
    body = filler(lang, target_chars, offset)
    # insert needles from last to first so offsets stay valid
    for d, txt in sorted(needles, reverse=True):
        at = int(len(body) * d)
        body = body[:at] + txt + body[at:]
    if lang == "es":
        prompt = "Lee el texto siguiente y responde la pregunta al final.\n\n" + body + q
    else:
        prompt = "Read the following text and answer the question at the end.\n\n" + body + q
    return {"id": "%s-%d-%s-%d" % (lang, length, family, idx), "lang": lang,
            "length": length, "family": family, "idx": idx, "depth": round(depth, 3),
            "expect": expect, "prompt": prompt}

def chat(prompt, max_tokens=640):
    body = {"model": "qwen4-35b-a3b-ud-q4_k_xl",
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0, "max_tokens": max_tokens}
    req = urllib.request.Request(BASE, data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=3600) as r:
        out = json.loads(r.read().decode("utf-8"))
    msg = out["choices"][0]["message"]
    return {"content": msg.get("content") or "",
            "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or "",
            "finish": out["choices"][0].get("finish_reason"),
            "usage": out.get("usage"), "secs": round(time.time() - t0, 2)}

def score(expect, content):
    hits = sum(1 for v in expect if v in content)
    return hits / len(expect)

def main():
    label, outfile = sys.argv[1], pathlib.Path(sys.argv[2])
    lengths = [int(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else [8192, 32768, 65536]
    done = set()
    if outfile.exists():
        for line in outfile.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(json.loads(line)["id"])
    trials = []
    for lang in ("es", "en"):
        for length in lengths:
            for family in ("s", "mk", "mv", "vt"):
                for idx in range(10):
                    trials.append(make_trial(lang, length, family, idx))
    # shortest first so progress is visible; paired configs use same order
    trials.sort(key=lambda t: (t["length"], t["lang"], t["family"], t["idx"]))
    with outfile.open("a", encoding="utf-8") as f:
        for tr in trials:
            if tr["id"] in done:
                continue
            mt = 160 if tr["length"] >= 65536 else 640
            try:
                r = chat(tr["prompt"], max_tokens=mt)
            except Exception:
                r = chat(tr["prompt"], max_tokens=96)
            sc = score(tr["expect"], r["content"])
            row = {k: tr[k] for k in ("id", "lang", "length", "family", "idx", "depth", "expect")}
            row.update({"label": label, "score": sc, "content": r["content"][:500],
                        "reasoning_tail": r["reasoning"][-300:], "finish": r["finish"],
                        "usage": r["usage"], "secs": r["secs"]})
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            print(label, tr["id"], "score", sc, "prompt_tok",
                  (r["usage"] or {}).get("prompt_tokens"), "secs", r["secs"], flush=True)
    print("NEEDLE_DONE", label)

if __name__ == "__main__":
    main()
