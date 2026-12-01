import re
import math
from pathlib import Path
from collections import defaultdict, Counter

STOPWORDS = set("""
a an and are as at be by for from has he in is it its of on that the to was were will with
""".split())

def stem(word):
    """Stemming anglais volontairement simple (conservé du TP3)."""
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) > len(suffix) + 2:
            return word[:-len(suffix)]
    return word

def preprocess(text, use_stemming=False, use_stopwords=True):
    """Pipeline : minuscules → tokenisation → stopwords → (stemming optionnel)."""
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    if use_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    if use_stemming:
        tokens = [stem(t) for t in tokens]
    return tokens

def charger_documents(path="documents.tsv"):
    """Charge un fichier TSV (DocID<TAB>texte)."""
    docs = {}
    fichier = Path(path)
    if not fichier.exists():
        fichier = Path(__file__).resolve().parent / path
    with open(fichier, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line:
                continue
            doc_id, text = line.split("\t", 1)
            docs[doc_id] = text
    return docs

def construire_index_enrichi(documents, use_stemming=False, use_stopwords=True):
    """Index inversé : terme -> {df, postings: {doc_id: {tf}}}."""
    index = defaultdict(lambda: {"df": 0, "postings": {}})
    for doc_id, text in documents.items():
        tf = Counter(preprocess(text, use_stemming, use_stopwords))
        for term, freq in tf.items():
            index[term]["postings"][doc_id] = {"tf": freq}
    for term, data in index.items():
        data["df"] = len(data["postings"])
    return dict(index)

# ---- TF-IDF + cosinus 

def calculer_idf_tfidf(terme, index_inverse, N):
    df = index_inverse.get(terme, {}).get("df", 0)
    return math.log10(N / df) if df else 0.0

def document_vector(doc_id, vocabulary, index_inverse, N):
    return [
        (1 + math.log10(index_inverse[t]["postings"][doc_id]["tf"]))
        * calculer_idf_tfidf(t, index_inverse, N)
        if doc_id in index_inverse[t]["postings"] else 0.0
        for t in vocabulary
    ]

def query_vector(query, vocabulary, index_inverse, N, use_stemming=False):
    tf = Counter(preprocess(query, use_stemming))
    return [
        (1 + math.log10(tf[t])) * calculer_idf_tfidf(t, index_inverse, N)
        if t in tf and t in index_inverse else 0.0
        for t in vocabulary
    ]

def cosine_similarity(v1, v2):
    dot = sum(a * b for a, b in zip(v1, v2))
    n1 = math.sqrt(sum(a * a for a in v1))
    n2 = math.sqrt(sum(b * b for b in v2))
    return dot / (n1 * n2) if n1 and n2 else 0.0

def search_tfidf(query, documents, index_inverse, vocabulary, N, k=5, use_stemming=False):
    qv = query_vector(query, vocabulary, index_inverse, N, use_stemming)
    results = []
    for doc_id in documents:
        score = cosine_similarity(qv, document_vector(doc_id, vocabulary, index_inverse, N))
        if score > 0:
            results.append((doc_id, score))
    return sorted(results, key=lambda x: (-x[1], x[0]))[:k]

# EXERCICE 1

def construire_stats(documents, use_stemming=False, use_stopwords=True):
    """Retourne (doc_len, avgdl) où |D| = nombre de termes après prétraitement."""
    doc_len = {doc_id: len(preprocess(text, use_stemming, use_stopwords))
               for doc_id, text in documents.items()}
    avgdl = sum(doc_len.values()) / len(doc_len) if doc_len else 0.0
    return doc_len, avgdl

def afficher_stats(documents, doc_len, avgdl):
    N = len(documents)
    print("\n=== EXERCICE 1 — Statistiques de longueur ===")
    print(f"N = {N}, avgdl = {avgdl:.4f}")
    ordered = sorted(doc_len.items(), key=lambda x: (x[1], x[0]))
    print("5 plus courts :", [(d, l) for d, l in ordered[:5]])
    print("5 plus longs  :", [(d, l) for d, l in ordered[-5:]])
    print("\nJustification : |D| se calcule sur les termes APRÈS prétraitement,")
    print("car BM25 doit comparer la longueur effective du document au vocabulaire")
    print("indexé. Les stopwords n'apportent pas d'information discriminante ; les")
    print("inclure gonflerait artificiellement la longueur des documents.")

# EXERCICE 2 — IDF BM25, TF-IDF, RSJ

def idf_bm25(terme, index_inverse, N):
    """Variante Lucene, toujours positive."""
    df = index_inverse.get(terme, {}).get("df", 0)
    if df == 0:
        return 0.0
    return math.log(1 + (N - df + 0.5) / (df + 0.5))


def idf_rsj(terme, index_inverse, N):
    """Forme originale Robertson-Spärck Jones (peut être négative)."""
    df = index_inverse.get(terme, {}).get("df", 0)
    if df == 0:
        return 0.0
    return math.log((N - df + 0.5) / (df + 0.5))


def afficher_idf_table(index_inverse, N):
    print("\n=== EXERCICE 2 — Comparaison des IDF ===")
    print(f"{'terme':<18}{'DF':>4}{'IDF TF-IDF':>12}{'IDF BM25':>12}{'IDF RSJ':>10}")
    neg = []
    for term in sorted(index_inverse):
        df = index_inverse[term]["df"]
        it = math.log10(N / df)
        ib = idf_bm25(term, index_inverse, N)
        ir = idf_rsj(term, index_inverse, N)
        print(f"{term:<18}{df:>4}{it:>12.4f}{ib:>12.4f}{ir:>10.4f}")
        if ir < 0:
            neg.append(term)
    print(f"\nTermes à IDF_RSJ négatif (df > N/2) : {neg}")
    print("RSJ < 0  ⇔  (N-df+0.5) < (df+0.5)  ⇔  df > N/2.")
    print("Un IDF négatif pénalise un document qui contient un terme fréquent,")
    print("ce qui est contre-intuitif en ranking (le terme devrait au pire être neutre).")
    print("La variante Lucene log(1 + ...) est donc toujours positive et plus sûre.")


# EXERCICE 3

def bm25_search(query, documents, index_inverse, doc_len, avgdl, N,
                k1=1.2, b=0.75, k=5, use_stemming=False, use_stopwords=True,
                return_details=False):
   
    scores = defaultdict(float)
    details = defaultdict(dict)
    query_terms = preprocess(query, use_stemming, use_stopwords)

    for t in query_terms:
        if t not in index_inverse:
            continue
        idf = idf_bm25(t, index_inverse, N)
        for doc_id, info in index_inverse[t]["postings"].items():
            tf = info["tf"]
            K = k1 * (1 - b + b * doc_len[doc_id] / avgdl)
            contrib = idf * (tf * (k1 + 1)) / (tf + K)
            scores[doc_id] += contrib
            details[doc_id][t] = contrib

    results = sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:k]
    return (results, dict(details)) if return_details else results


def afficher_bm25(query, documents, results, details=None):
    print(f"\nRequête : {query}")
    print(f"{'Rang':<5}{'DocID':<8}{'Score':<10}Document")
    for rank, (doc_id, score) in enumerate(results, 1):
        print(f"{rank:<5}{doc_id:<8}{score:.4f}    {documents[doc_id][:70]}")
        if details and doc_id in details:
            parts = " | ".join(f"{t}:{c:.3f}" for t, c in sorted(details[doc_id].items()))
            print(f"      [{parts}]")


# EXERCICE 4 

def test_mini_corpus():
    print("\n=== EXERCICE 4 — Vérification mini-corpus (cours) ===")
    mini = {
        "D1": "information retrieval systems",
        "D2": "information retrieval models vector",
        "D3": "boolean retrieval model",
        "D4": "vector space model information",
    }
    index = construire_index_enrichi(mini, use_stopwords=False)
    doc_len, avgdl = construire_stats(mini, use_stopwords=False)
    N = len(mini)
    print(f"N = {N}, avgdl = {avgdl}")

    results, details = bm25_search("information retrieval model", mini, index,
                                   doc_len, avgdl, N, k=N, return_details=True)
    attendu = {"D3": 1.1150, "D4": 0.9919, "D1": 0.7576, "D2": 0.6740}
    for doc_id, score in results:
        print(f"  {doc_id} : score = {score:.4f}  (attendu {attendu[doc_id]:.4f})")
        assert abs(score - attendu[doc_id]) < 1e-3, f"Échec pour {doc_id}"

    print("\nDétail D3 :")
    print(f"  |D3| = {doc_len['D3']}, K_D3 = {1.2*(1-0.75+0.75*doc_len['D3']/avgdl):.4f}")
    for t, c in sorted(details["D3"].items()):
        df = index[t]["df"]
        tf = index[t]["postings"]["D3"]["tf"]
        print(f"  terme '{t}' : df={df}, IDF={idf_bm25(t, index, N):.4f}, "
              f"tf={tf}, contribution={c:.4f}")
    print("✓ Test mini-corpus réussi.")


def comparer_rank_bm25():
    try:
        from rank_bm25 import BM25Okapi
    except ImportError:
        print("\n[info] rank_bm25 non installé, comparaison ignorée.")
        return
    print("\n--- Comparaison avec rank_bm25.BM25Okapi ---")
    mini = {
        "D1": "information retrieval systems",
        "D2": "information retrieval models vector",
        "D3": "boolean retrieval model",
        "D4": "vector space model information",
    }
    corpus = [preprocess(t, use_stopwords=False) for t in mini.values()]
    bm = BM25Okapi(corpus)
    scores = bm.get_scores(preprocess("information retrieval model", use_stopwords=False))
    print("rank_bm25 utilise IDF RSJ + correction epsilon pour les IDF négatifs.")
    print("Nos scores (IDF Lucene toujours positif) diffèrent légèrement.")
    for (doc_id, _), s in zip(mini.items(), scores):
        print(f"  {doc_id}: rank_bm25 = {s:.4f}")


# EXERCICE 5 

def ex5_saturation_tf():
    print("\n=== EXERCICE 5 — Saturation du TF (k1) ===")
    docs = {
        "B1":  "blockchain ledger secure transactions distributed technology network system data value",
        "B3":  "blockchain blockchain blockchain ledger secure distributed technology network system data",
        "B10": "blockchain blockchain blockchain blockchain blockchain blockchain blockchain blockchain blockchain blockchain",
    }
    N = len(docs)
    index = construire_index_enrichi(docs, use_stopwords=False)
    doc_len, avgdl = construire_stats(docs, use_stopwords=False)
    b = 0.75
    k1s = [0, 0.5, 1.2, 2, 10]
    print(f"N={N}, avgdl={avgdl:.2f}, b={b}")
    print(f"{'k1':<6}{'D(tf=1)':>10}{'D(tf=3)':>10}{'D(tf=10)':>10}")
    for k1 in k1s:
        row = []
        for d in ("B1", "B3", "B10"):
            tf = index["blockchain"]["postings"][d]["tf"]
            K = k1 * (1 - b + b * doc_len[d] / avgdl)
            tf_sat = tf * (k1 + 1) / (tf + K) if tf > 0 else 0.0
            row.append(tf_sat)
        print(f"{k1:<6}{row[0]:>10.4f}{row[1]:>10.4f}{row[2]:>10.4f}")

    print("\nInterprétation :")
    print("  k1 = 0   : K_D = 0 ⇒ TF_sat = 1 pour tf>0 ; score = Σ IDF(t).")
    print("             Modèle binaire pondéré par IDF, plus aucune saturation.")
    print("  k1 → ∞   : TF_sat → tf / C_D (C_D = 1-b+b|D|/avgdl).")
    print("             Le TF devient linéaire et normalisé : BM25 tend vers")
    print("             un TF-IDF sans saturation, dominé par la longueur.")
    print("  lim_{tf→∞} TF_sat = k1+1 (asymptote horizontale).")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        tfs = list(range(0, 31))
        fig, ax = plt.subplots(figsize=(8, 5))
        for k1 in k1s:
            K = k1 * (1 - 0.75 + 0.75 * 1.0)  # doc moyen : |D|/avgdl = 1
            vals = [tf * (k1 + 1) / (tf + K) if tf > 0 else 0 for tf in tfs]
            ax.plot(tfs, vals, label=f"k1={k1}")
            ax.axhline(k1 + 1, linestyle="--", linewidth=0.6, alpha=0.4)
        tf_brut = [1 + math.log10(tf) if tf > 0 else 0 for tf in tfs]
        ax.plot(tfs, tf_brut, "k:", label="TF brut (1+log10 tf)")
        ax.set_xlabel("tf")
        ax.set_ylabel("composante TF")
        ax.set_title("Saturation du TF selon k1")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig("ex5_saturation_tf.png", dpi=120)
        plt.close(fig)
        print("Graphique : ex5_saturation_tf.png")
    except ImportError:
        print("[info] matplotlib indisponible.")


# EXERCICE 6 

def ex6_normalisation_longueur():
    print("\n=== EXERCICE 6 — Normalisation de longueur (b) ===")
    court = "blockchain blockchain blockchain short example document"
    long_text = " ".join(["blockchain"] * 3 + ["data"] * 57)
    docs = {"D_short": court, "D_long": long_text}
    N = len(docs)
    index = construire_index_enrichi(docs, use_stopwords=False)
    doc_len, avgdl = construire_stats(docs, use_stopwords=False)
    print(f"N={N}, avgdl={avgdl:.2f}, |D_short|={doc_len['D_short']}, "
          f"|D_long|={doc_len['D_long']}")
    k1 = 1.2
    idf = idf_bm25("blockchain", index, N)
    print(f"IDF(blockchain) = {idf:.4f}")
    print(f"{'b':<6}{'K_s':>8}{'K_l':>8}{'TF_s':>8}{'TF_l':>8}"
          f"{'S_s':>8}{'S_l':>8}{'rho':>8}")
    bs = [0, 0.25, 0.5, 0.75, 1.0]
    rhos = []
    for b in bs:
        Ks = k1 * (1 - b + b * doc_len["D_short"] / avgdl)
        Kl = k1 * (1 - b + b * doc_len["D_long"] / avgdl)
        tf = 3
        tfs_ = tf * (k1 + 1) / (tf + Ks)
        tfl_ = tf * (k1 + 1) / (tf + Kl)
        ss = idf * tfs_
        sl = idf * tfl_
        rho = ss / sl if sl else float("inf")
        rhos.append(rho)
        print(f"{b:<6}{Ks:>8.4f}{Kl:>8.4f}{tfs_:>8.4f}{tfl_:>8.4f}"
              f"{ss:>8.4f}{sl:>8.4f}{rho:>8.4f}")

    print("\nInterprétation :")
    print("  b = 0   : K_D constant ⇒ BM25 est insensible à la longueur (ρ = 1).")
    print("  b = 1   : normalisation totale, le document long est fortement pénalisé.")
    print("  Un long document qui traite PLUSIEURS sujets mérite parfois un bon")
    print("  score, mais s'il RÉPÈTE le même sujet (bourrage), la normalisation")
    print("  le pénalise à juste titre : BM25 ne récompense pas le TF brut.")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(bs, rhos, marker="o")
        ax.set_xlabel("b")
        ax.set_ylabel("ρ(b) = score(short)/score(long)")
        ax.set_title("Effet de b sur le ratio court/long")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig("ex6_ratio_longueur.png", dpi=120)
        plt.close(fig)
        print("Graphique : ex6_ratio_longueur.png")
    except ImportError:
        print("[info] matplotlib indisponible.")


# EXERCICE 7 

def ex7_comparaison(documents, index, vocabulary, N, doc_len, avgdl, queries):
    print("\n=== EXERCICE 7 — BM25 vs TF-IDF ===")
    try:
        from scipy.stats import spearmanr
        have_scipy = True
    except ImportError:
        have_scipy = False
        print("[info] scipy indisponible, corrélation ignorée.")

    for q in queries:
        tfidf_res = search_tfidf(q, documents, index, vocabulary, N, k=5)
        bm25_res = bm25_search(q, documents, index, doc_len, avgdl, N, k=5)
        print(f"\nQuery > {q}")
        print(f"{'Rank':<5}{'TF-IDF':<20}{'BM25':<20}")
        for i in range(5):
            a = f"{tfidf_res[i][0]} {tfidf_res[i][1]:.4f}" if i < len(tfidf_res) else "-"
            b = f"{bm25_res[i][0]} {bm25_res[i][1]:.4f}" if i < len(bm25_res) else "-"
            print(f"{i+1:<5}{a:<20}{b:<20}")
        common = set(d for d, _ in tfidf_res) & set(d for d, _ in bm25_res)
        print(f"  Communs Top-5 : {len(common)} ({sorted(common)})")

        if have_scipy:
            tfidf_all = search_tfidf(q, documents, index, vocabulary, N, k=N)
            bm25_all = bm25_search(q, documents, index, doc_len, avgdl, N, k=N)
            r1 = {d: i for i, (d, _) in enumerate(tfidf_all, 1)}
            r2 = {d: i for i, (d, _) in enumerate(bm25_all, 1)}
            common_docs = sorted(set(r1) & set(r2))
            if len(common_docs) > 2:
                rho, _ = spearmanr([r1[d] for d in common_docs],
                                   [r2[d] for d in common_docs])
                print(f"  Spearman : {rho:.3f}")

    print("\nNote : un score cosinus (0,1–1) et un score BM25 (0–10+) ne sont")
    print("PAS comparables directement. Ce qui est comparable : le CLASSEMENT.")


# EXERCICE 

def charger_qrels(path="qrels.tsv"):
    qrels = defaultdict(dict)
    fichier = Path(path)
    if not fichier.exists():
        fichier = Path(__file__).resolve().parent / path
    with open(fichier, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) == 3:
                qid, doc_id, grade = parts
                qrels[qid][doc_id] = int(grade)
    return dict(qrels)


def charger_queries(path="queries.tsv"):
    queries = {}
    fichier = Path(path)
    if not fichier.exists():
        fichier = Path(__file__).resolve().parent / path
    with open(fichier, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            qid, text = line.split("\t", 1)
            queries[qid] = text
    return queries


def precision_at_k(ranking, qrels_q, k):
    top = ranking[:k]
    return sum(1 for d in top if qrels_q.get(d, 0) >= 1) / k if k else 0.0


def recall_at_k(ranking, qrels_q, k):
    total_rel = sum(1 for g in qrels_q.values() if g >= 1)
    if total_rel == 0:
        return 0.0
    top = ranking[:k]
    return sum(1 for d in top if qrels_q.get(d, 0) >= 1) / total_rel


def average_precision(ranking, qrels_q):
    total_rel = sum(1 for g in qrels_q.values() if g >= 1)
    if total_rel == 0:
        return 0.0
    hits = 0
    prec_sum = 0.0
    for i, d in enumerate(ranking, 1):
        if qrels_q.get(d, 0) >= 1:
            hits += 1
            prec_sum += hits / i
    return prec_sum / total_rel


def ndcg_at_k(ranking, qrels_q, k):
    def dcg(grades):
        return sum(g / math.log2(i + 1) for i, g in enumerate(grades[:k], 1))
    top = [qrels_q.get(d, 0) for d in ranking[:k]]
    ideal = sorted(qrels_q.values(), reverse=True)[:k]
    idcg = dcg(ideal)
    return dcg(top) / idcg if idcg > 0 else 0.0


def test_metriques():
    print("\n=== EXERCICE 9 — Test unitaire des métriques ===")
    # grades attendus, dans l'ordre : 2, 0, 1, 2, 0
    ranking = ["d1", "d2", "d3", "d4", "d5"]
    # 4 documents pertinents au total : grades 2, 2, 1, 1
    # dans le top-5 on a d1(2), d3(1), d4(2) ; le 4e (grade 1) est d9
    qrels_q = {"d1": 2, "d3": 1, "d4": 2, "d9": 1}

    p5 = precision_at_k(ranking, qrels_q, 5)
    r5 = recall_at_k(ranking, qrels_q, 5)
    ap = average_precision(ranking, qrels_q)
    nd = ndcg_at_k(ranking, qrels_q, 5)

    print(f"P@5    = {p5:.4f}  (attendu 0.6000)")
    print(f"R@5    = {r5:.4f}  (attendu 0.7500)")
    print(f"AP     = {ap:.4f}  (attendu 0.6042)")
    print(f"nDCG@5 = {nd:.4f}  (attendu 0.8017)")
    assert abs(p5 - 0.6) < 1e-3
    assert abs(r5 - 0.75) < 1e-3
    assert abs(ap - 0.6042) < 1e-3
    assert abs(nd - 0.8017) < 1e-3
    print("✓ Tous les tests unitaires passent.")


def evaluer_modele(nom, ranking_fn, queries, qrels, k=5):
    """ranking_fn(qtext) -> liste ordonnée de doc_ids."""
    print(f"\n--- {nom} ---")
    P, R, AP, ND = [], [], [], []
    for qid, qtext in queries.items():
        ranking = ranking_fn(qtext)
        qr = qrels.get(qid, {})
        P.append(precision_at_k(ranking, qr, k))
        R.append(recall_at_k(ranking, qr, k))
        AP.append(average_precision(ranking, qr))
        ND.append(ndcg_at_k(ranking, qr, k))
        print(f"  {qid}: P@{k}={P[-1]:.3f} R@{k}={R[-1]:.3f} "
              f"AP={AP[-1]:.3f} nDCG@{k}={ND[-1]:.3f}")
    m = lambda xs: sum(xs) / len(xs) if xs else 0.0
    print(f"  >>> MAP={m(AP):.4f}  P@{k}={m(P):.4f}  "
          f"R@{k}={m(R):.4f}  nDCG@{k}={m(ND):.4f}")
    return m(AP)


# ============================================================
# EXERCICE 10 — Optimisation (k1, b)
# ============================================================

def ex10_grid_search(documents, index, N, doc_len, avgdl, queries, qrels):
    print("\n=== EXERCICE 10 — Optimisation de (k1, b) ===")
    k1_grid = [0.5, 0.8, 1.2, 1.6, 2.0]
    b_grid = [0, 0.25, 0.5, 0.75, 1.0]

    def map_for(k1, b, qids):
        aps = []
        for qid in qids:
            res = bm25_search(queries[qid], documents, index, doc_len, avgdl, N,
                              k1=k1, b=b, k=N)
            aps.append(average_precision([d for d, _ in res], qrels.get(qid, {})))
        return sum(aps) / len(aps) if aps else 0.0

    all_q = sorted(queries)
    print("\nMAP sur toutes les requêtes (lignes k1, colonnes b) :")
    print(f"{'k1\\b':<8}" + "".join(f"{b:>8}" for b in b_grid))
    for k1 in k1_grid:
        row = [map_for(k1, b, all_q) for b in b_grid]
        print(f"{k1:<8}" + "".join(f"{v:>8.4f}" for v in row))

    train_q = all_q[:5]
    test_q = all_q[5:]
    print(f"\nTrain ({len(train_q)}) = {train_q}")
    print(f"Test  ({len(test_q)}) = {test_q}")

    best = max(((k1, b, map_for(k1, b, train_q)) for k1 in k1_grid for b in b_grid),
               key=lambda x: x[2])
    k1_best, b_best, map_tr_best = best
    print(f"\nDéfaut (1.2, 0.75) : MAP train={map_for(1.2,0.75,train_q):.4f}, "
          f"MAP test={map_for(1.2,0.75,test_q):.4f}")
    print(f"Meilleur ({k1_best}, {b_best}) : MAP train={map_tr_best:.4f}, "
          f"MAP test={map_for(k1_best,b_best,test_q):.4f}")
    print("\nRisque de sur-apprentissage : seulement 5 requêtes d'apprentissage.")
    print("Un gain sur si peu de requêtes ne garantit pas la généralisation ;")
    print("le MAP en test peut ne pas refléter le gain observé en train.")


# ============================================================
# EXERCICE 11 (bonus) — Pseudo-relevance feedback
# ============================================================

def ex11_prf(documents, index, vocabulary, N, doc_len, avgdl, queries, qrels,
             m=3, e=5, alpha=0.5, k1=1.2, b=0.75, k=10):
    print(f"\n=== EXERCICE 11 (bonus) — PRF (m={m}, e={e}, α={alpha}) ===")
    map_base, map_prf = [], []
    for qid, qtext in queries.items():
        qr = qrels.get(qid, {})
        base = bm25_search(qtext, documents, index, doc_len, avgdl, N,
                           k1=k1, b=b, k=N)
        map_base.append(average_precision([d for d, _ in base], qr))

        # 1. top-m comme pseudo-pertinents
        feedback = [d for d, _ in base[:m]]
        # 2. termes fréquents et discriminants
        q_terms = set(preprocess(qtext))
        scores_t = defaultdict(float)
        for d in feedback:
            for t, data in index.items():
                if t in q_terms:
                    continue
                if d in data["postings"]:
                    tf = data["postings"][d]["tf"]
                    idf = math.log10(N / data["df"])
                    scores_t[t] += (1 + math.log10(tf)) * idf
        expanded = sorted(scores_t, key=lambda x: -scores_t[x])[:e]

        # 3. BM25 sur requête enrichie (poids alpha sur termes ajoutés)
        scores = defaultdict(float)
        details = {}
        for t in preprocess(qtext):
            if t not in index:
                continue
            idf = idf_bm25(t, index, N)
            for d, info in index[t]["postings"].items():
                K = k1 * (1 - b + b * doc_len[d] / avgdl)
                scores[d] += idf * (info["tf"] * (k1 + 1)) / (info["tf"] + K)
        for t in expanded:
            if t not in index:
                continue
            idf = idf_bm25(t, index, N)
            for d, info in index[t]["postings"].items():
                K = k1 * (1 - b + b * doc_len[d] / avgdl)
                scores[d] += alpha * idf * (info["tf"] * (k1 + 1)) / (info["tf"] + K)
        ranking = [d for d, _ in sorted(scores.items(), key=lambda x: -x[1])[:k]]
        ap_prf = average_precision(ranking, qr)
        map_prf.append(ap_prf)
        print(f"  {qid}: MAP sans PRF={map_base[-1]:.3f}, avec PRF={ap_prf:.3f}, "
              f"termes ajoutés={expanded}")

    print(f"\nMAP global : sans PRF = {sum(map_base)/len(map_base):.4f}, "
          f"avec PRF = {sum(map_prf)/len(map_prf):.4f}")


# ============================================================
# EXERCICE 12 — Moteur interactif V3
# ============================================================

def figl_search_engine_v3():
    documents = charger_documents()
    N = len(documents)
    index = construire_index_enrichi(documents)
    vocabulary = sorted(index)
    doc_len, avgdl = construire_stats(documents)
    qrels = charger_qrels()
    queries = charger_queries()

    print("=" * 50)
    print("FIGL SEARCH ENGINE V3")
    print("=" * 50)
    print(f"Documents indexed : {N}")
    print(f"Vocabulary size   : {len(vocabulary)}")
    print(f"avgdl             : {avgdl:.2f}")
    print("Model : [1] TF-IDF cosinus  [2] BM25  [3] Booléen AND")
    print("Commandes : :model N | :k N | :params k1 b | :eval | :quit")

    model, k, k1, b = 2, 5, 1.2, 0.75

    def run_query(q):
        if model == 1:
            return search_tfidf(q, documents, index, vocabulary, N, k=k)
        if model == 2:
            return bm25_search(q, documents, index, doc_len, avgdl, N,
                               k1=k1, b=b, k=k, return_details=True)[0]
        # booléen AND
        terms = preprocess(q)
        if not terms or any(t not in index for t in terms):
            return []
        sets = [set(index[t]["postings"]) for t in terms]
        common = set.intersection(*sets)
        return [(d, 0.0) for d in sorted(common)][:k]

    while True:
        try:
            cmd = input("\nQuery > ").strip()
        except EOFError:
            break
        if not cmd:
            continue
        if cmd == ":quit":
            break
        if cmd.startswith(":model "):
            model = int(cmd.split()[1])
            print(f"Modèle = {model}")
            continue
        if cmd.startswith(":k "):
            k = int(cmd.split()[1])
            print(f"k = {k}")
            continue
        if cmd.startswith(":params "):
            _, s1, s2 = cmd.split()
            k1, b = float(s1), float(s2)
            print(f"k1 = {k1}, b = {b}")
            continue
        if cmd == ":eval":
            def fn(qtext, model=model, k1=k1, b=b):
                if model == 1:
                    return [d for d, _ in search_tfidf(qtext, documents, index, vocabulary, N, k=N)]
                if model == 2:
                    return [d for d, _ in bm25_search(qtext, documents, index,
                                                      doc_len, avgdl, N, k1=k1, b=b, k=N)]
                terms = preprocess(qtext)
                if not terms or any(t not in index for t in terms):
                    return []
                return sorted(set.intersection(*[set(index[t]["postings"]) for t in terms]))
            evaluer_modele(f"Modèle {model}", fn, queries, qrels, k=5)
            continue

        res = run_query(cmd)
        print(f"\nTop-{k} :")
        for rank, (doc_id, score) in enumerate(res, 1):
            print(f"{rank}. {doc_id}  score={score:.4f}  {documents[doc_id][:60]}")


# ============================================================
# Main
# ============================================================

def run_all_experiments():
    documents = charger_documents()
    N = len(documents)
    index = construire_index_enrichi(documents)
    vocabulary = sorted(index)
    doc_len, avgdl = construire_stats(documents)

    afficher_stats(documents, doc_len, avgdl)
    afficher_idf_table(index, N)
    test_mini_corpus()
    comparer_rank_bm25()
    ex5_saturation_tf()
    ex6_normalisation_longueur()

    queries = charger_queries()
    qrels = charger_qrels()

    q_list = [queries[q] for q in sorted(queries)]
    ex7_comparaison(documents, index, vocabulary, N, doc_len, avgdl, q_list[:5])

    test_metriques()

    print("\n=== EXERCICE 9 — Évaluation des modèles ===")
    evaluer_modele("Booléen AND",
                   lambda q: sorted(set.intersection(*[set(index[t]["postings"])
                              for t in preprocess(q)])) if all(t in index for t in preprocess(q)) and preprocess(q) else [],
                   queries, qrels, k=5)
    evaluer_modele("TF-IDF + cosinus",
                   lambda q: [d for d, _ in search_tfidf(q, documents, index, vocabulary, N, k=N)],
                   queries, qrels, k=5)
    evaluer_modele("BM25 (1.2, 0.75)",
                   lambda q: [d for d, _ in bm25_search(q, documents, index, doc_len, avgdl, N, k=N)],
                   queries, qrels, k=5)

    ex10_grid_search(documents, index, N, doc_len, avgdl, queries, qrels)
    ex11_prf(documents, index, vocabulary, N, doc_len, avgdl, queries, qrels)
    print("\nPour le mode interactif : python tp4.py")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "--interactif":
        figl_search_engine_v3()
    else:
        run_all_experiments()