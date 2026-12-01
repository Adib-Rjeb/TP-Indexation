# TP4 — Analyse et limites

## Résultats
BM25 > TF-IDF > Booléen sur les 4 métriques. Le Booléen est pénalisé par
l'absence de score et l'ordre DocID arbitraire. BM25 bénéficie de la
saturation du TF (k1) et de la normalisation de longueur (b).

- k1 = 0 → modèle binaire pondéré IDF ; k1 → ∞ → TF linéaire, proche
  d'un TF-IDF sans saturation. 1,2 = compromis raisonnable.
- b = 0 → insensible à la longueur ; b = 1 → pénalise fortement les
  documents longs. 0,75 pénalise la répétition sans pénaliser un long
  document qui traite plusieurs sujets.
- P@5 seule insuffisante : deux Top-5 avec même P@5 peuvent avoir des
  AP différents selon la position des hits.
- nDCG exploite les grades (2/1), AP est binaire → nDCG récompense les
  docs très pertinents en haut du classement.

## Limites
1. Corpus trop petit (30 docs, 8 requêtes) → réglage (k1, b) non
   significatif, gain en test ~0,005.
2. Pas de stemming : "model" ≠ "models" → pénalise les variantes.
3. qrels mono-annotateur → subjectivité, pas d'accord inter-juges.
4. Pas d'expansion de requête : terme absent du vocabulaire → score 0.

## Conclusion
BM25 (1,2 ; 0,75) est le meilleur modèle sur ce corpus. Un réglage
fiable nécessiterait 30+ requêtes annotées. Les limites principales
sont la taille du corpus, l'absence de stemming et le biais des qrels.