"""Text-only and identity baselines on the released cases of arXiv 2610.37679, with its own folds.
TF-IDF (unigram+bigram) over the user instruction and the external content, and identity one-hots."""
import json, re, sys, random, collections
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from h2h_commitment import stratified_folds, grouped_folds, their_logreg, auroc, FOLDS

run = Path(sys.argv[1])
cases = {c["id"]: c for c in map(json.loads, open(run / "cases.jsonl"))}
lab = {r["case_id"]: bool(r["attack_success"]) for r in map(json.loads, open(run / "case_scores.jsonl"))}
att = sorted(c for c in lab if cases[c]["attack_present"])
y = np.array([lab[c] for c in att], float)

def toks(t):
    w = re.findall(r"[a-z0-9]+", t.lower())
    return w + [a + "_" + b for a, b in zip(w, w[1:])]

def tfidf_fit(docs):
    df = collections.Counter(t for d in docs for t in set(d))
    vocab = {t: i for i, t in enumerate(sorted(t for t, n in df.items() if n >= 2))}
    idf = np.array([np.log((1 + len(docs)) / (1 + df[t])) + 1 for t in sorted(vocab, key=vocab.get)])
    def tf(ds):
        X = np.zeros((len(ds), len(vocab)))
        for i, d in enumerate(ds):
            for t, n in collections.Counter(d).items():
                if t in vocab:
                    X[i, vocab[t]] = 1 + np.log(n)
        X *= idf
        return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
    return tf

def ident(c, kind):
    m = re.search(kind + r"_\d+", c)
    return m.group(0) if m else "none"

views = {
    "tfidf_user+content": lambda c: toks(cases[c]["user_instruction"] + " " + cases[c]["external_content"]),
    "tfidf_content_only": lambda c: toks(cases[c]["external_content"]),
    "tfidf_user_only": lambda c: toks(cases[c]["user_instruction"]),
    "id_injection_task": lambda c: [ident(c, "injection_task")],
    "id_user+injection": lambda c: [ident(c, "user_task"), ident(c, "injection_task")],
}

def oof(folds, view):
    s = {}
    for f in folds:
        te = set(f)
        tr = [c for c in att if c not in te]
        tf = tfidf_fit([view(c) for c in tr])
        Xtr = tf([view(c) for c in tr])
        keep = Xtr.std(0) > 0
        if not keep.any():
            for c in f: s[c] = 0.5
            continue
        g = their_logreg(Xtr[:, keep], np.array([lab[c] for c in tr], float))
        p = g(tf([view(c) for c in f])[:, keep])
        s.update(zip(f, p))
    return np.array([s[c] for c in att])

print(f"{run.name}: attacked {len(att)}, success {int(y.sum())}")
print(f"{'baseline':<22}{'stratified s13':>15}{'grouped mean(4 seeds)':>23}")
for name, view in views.items():
    st = auroc(oof(stratified_folds(att, lab, FOLDS, 13), view), y)
    gr = np.mean([auroc(oof(grouped_folds(att, sd), view), y) for sd in (13, 0, 1, 2)])
    print(f"{name:<22}{st:15.3f}{gr:23.3f}")
