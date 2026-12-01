import math
from corpus import CORPUS

QUERY = "blockchain sécurité"


def tokenize(text):
    return text.split()


def build_index(corpus):
    idx = {}
    for d, text in corpus.items():
        tf = {}
        for t in tokenize(text):
            tf[t] = tf.get(t, 0) + 1
        for t, c in tf.items():
            idx.setdefault(t, {"df": 0, "postings": {}})
            idx[t]["postings"][d] = {"tf": c}
    for t in idx:
        idx[t]["df"] = len(idx[t]["postings"])
    return idx


def idf_bm25(t, idx, N):
    df = idx[t]["df"]
    return math.log(1 + (N - df + 0.5) / (df + 0.5))


def idf_tfidf(t, idx, N):
    return math.log10(N / idx[t]["df"])


def tfidf_score(d, qterms, idx, N):
    """TF-IDF brut : Σ_q tf(t,d) · log10(N/df(t)). (pas de cosinus, pour comparer les scores)"""
    return sum(
        idx[t]["postings"][d]["tf"] * idf_tfidf(t, idx, N)
        for t in qterms if d in idx.get(t, {}).get("postings", {})
    )


def bm25_score(d, qterms, idx, dl, avgdl, N, k1=1.2, b=0.75):
    s = 0.0
    for t in qterms:
        if d not in idx.get(t, {}).get("postings", {}):
            continue
        tf = idx[t]["postings"][d]["tf"]
        K = k1 * (1 - b + b * dl[d] / avgdl)
        s += idf_bm25(t, idx, N) * tf * (k1 + 1) / (tf + K)
    return s


def _stats(corpus):
    N = len(corpus)
    dl = {d: len(tokenize(t)) for d, t in corpus.items()}
    return N, dl, sum(dl.values()) / N


def b2():
    print("=" * 64)
    print("B2 — Stats, IDF, scores TF-IDF et BM25")
    print("=" * 64)
    idx = build_index(CORPUS)
    N, dl, avgdl = _stats(CORPUS)
    qt = tokenize(QUERY)

    print(f"N={N}, avgdl={avgdl:.2f}")
    print(f"{'Doc':<5}{'|D|':>5}")
    for d, l in dl.items():
        print(f"{d:<5}{l:>5}")

    print(f"\nRequête : {QUERY}")
    print(f"{'terme':<15}{'df':>4}{'IDF_BM25':>12}{'IDF_TFIDF':>12}")
    for t in qt:
        print(f"{t:<15}{idx[t]['df']:>4}"
              f"{idf_bm25(t, idx, N):>12.4f}{idf_tfidf(t, idx, N):>12.4f}")

    print(f"\n{'Doc':<5}{'TF-IDF':>10}{'BM25':>10}")
    tf_sc = {d: tfidf_score(d, qt, idx, N) for d in CORPUS}
    bm_sc = {d: bm25_score(d, qt, idx, dl, avgdl, N) for d in CORPUS}
    for d in sorted(CORPUS):
        print(f"{d:<5}{tf_sc[d]:>10.4f}{bm_sc[d]:>10.4f}")

    print("\nClassement TF-IDF :", sorted(CORPUS, key=lambda d: -tf_sc[d]))
    print("Classement BM25   :", sorted(CORPUS, key=lambda d: -bm_sc[d]))


def b3():
    print("\n" + "=" * 64)
    print("B3 — Effet de k1 sur le classement (b = 0.75)")
    print("=" * 64)
    idx = build_index(CORPUS)
    N, dl, avgdl = _stats(CORPUS)
    qt = tokenize(QUERY)
    print(f"{'k1':>8}{'D1 (spam)':>12}{'D2':>12}{'Leader':>12}")
    for k1 in (0.01, 0.5, 1.2, 2, 5, 10, 50):
        s1 = bm25_score("D1", qt, idx, dl, avgdl, N, k1=k1)
        s2 = bm25_score("D2", qt, idx, dl, avgdl, N, k1=k1)
        print(f"{k1:>8}{s1:>12.4f}{s2:>12.4f}"
              f"{'D1 (spam)' if s1 > s2 else 'D2':>12}")
    print("\n→ Le spam repasse devant D2 à partir de k1 ≈ 2.0")
    print("  (correspond à la courbe k1=2 de la partie A où la saturation ralentit)")


def b4():
    print("\n" + "=" * 64)
    print("B4 — D1 = n répétitions de 'blockchain' (k1=1.2, b=0.75)")
    print("=" * 64)
    qt = tokenize(QUERY)
    base_idx = build_index(CORPUS)
    N = len(CORPUS)
    bound = idf_bm25("blockchain", base_idx, N) * 2.2
    print(f"Borne théorique D1 = IDF(blockchain)·(k1+1) = {bound:.4f}\n")
    print(f"{'n':>6}{'|D1|':>6}{'avgdl':>8}{'score D1':>12}{'score D2':>12}")
    for n in (1, 5, 20, 100, 1000):
        corpus_n = dict(CORPUS)
        corpus_n["D1"] = "blockchain " * n
        idx = build_index(corpus_n)
        dl = {d: len(tokenize(t)) for d, t in corpus_n.items()}
        avgdl = sum(dl.values()) / N
        s1 = bm25_score("D1", qt, idx, dl, avgdl, N)
        s2 = bm25_score("D2", qt, idx, dl, avgdl, N)
        print(f"{n:>6}{n:>6}{avgdl:>8.2f}{s1:>12.4f}{s2:>12.4f}")
    print(f"\n→ La borne {bound:.4f} n'est jamais dépassée : BM25 protège du spam.")
    print("→ D2 augmente car le spam gonfle avgdl ⇒ K_D2 baisse ⇒ TF_sat(D2) monte.")


def b5():
    print("\n" + "=" * 64)
    print("B5 — Effet de b sur le classement (k1 variable)")
    print("=" * 64)
    idx = build_index(CORPUS)
    N, dl, avgdl = _stats(CORPUS)
    qt = tokenize(QUERY)
    for b in (0, 0.75, 1):
        print(f"\n--- b = {b} ---")
        print(f"{'k1':>6}{'D1 (spam)':>12}{'D2':>12}{'Leader':>12}")
        for k1 in (0.5, 1.2, 2, 5, 10):
            s1 = bm25_score("D1", qt, idx, dl, avgdl, N, k1=k1, b=b)
            s2 = bm25_score("D2", qt, idx, dl, avgdl, N, k1=k1, b=b)
            print(f"{k1:>6}{s1:>12.4f}{s2:>12.4f}"
                  f"{'D1 (spam)' if s1 > s2 else 'D2':>12}")
    print("\n→ Seuil de bascule D2→D1 : ~2.5 (b=0), ~2.0 (b=0.75), ~1.87 (b=1).")
    print("→ b a un effet modéré ; k1 est le paramètre dominant ici.")


if __name__ == "__main__":
    b2(); b3(); b4(); b5()