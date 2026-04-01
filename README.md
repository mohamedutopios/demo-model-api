# ToxiGuard — Détecteur de Toxicité Multi-Label

Détecte **6 types de toxicité simultanément** dans un commentaire.

## Types détectés

| Type | Description |
|------|-------------|
| `toxic` | Commentaire nuisible ou irrespectueux |
| `severe_toxic` | Contenu extrêmement offensant |
| `obscene` | Langage vulgaire ou grossier |
| `threat` | Menace ou appel à la violence |
| `insult` | Attaque personnelle directe |
| `identity_hate` | Discrimination (origine, genre, religion…) |

## Architecture

```
Input (150 tokens)
    ↓
Embedding (30k vocab, 128 dim)
    ↓
SpatialDropout1D
    ↓
Conv1D(kernel=2) ─┐
Conv1D(kernel=3) ─┼─ Concat  ← capture bi/tri/quad-grammes toxiques
Conv1D(kernel=4) ─┘
    ↓
BiGRU(64) → LayerNorm         ← contexte bidirectionnel, léger
    ↓
AttentionLayer                 ← focus sur passages toxiques
    ↓
Dense(128) partagé
    ↓
┌────────┬────────────┬─────────┬──────────┬─────────┬──────────────┐
│toxic   │severe_toxic│ obscene │  threat  │ insult  │identity_hate │
│Dense32 │  Dense32   │ Dense32 │  Dense32 │ Dense32 │   Dense32    │
│Sigmoid │  Sigmoid   │ Sigmoid │  Sigmoid │ Sigmoid │   Sigmoid    │
└────────┴────────────┴─────────┴──────────┴─────────┴──────────────┘
```

## Différences vs projets précédents

| | ABSA | ToxiGuard |
|-|------|-----------|
| Encodeur | Embedding | Embedding + Conv1D multi-scale |
| Réseau | BiLSTM | BiGRU (plus léger) |
| Sortie | Softmax (exclusif) | Sigmoid (multi-label simultané) |
| Nouveauté | 5 aspects | 6 types + seuils ajustables par type |

## Datasets

- `textdetox/multilingual_toxicity_dataset` — français natif annoté (5k)
- `jigsaw-toxic-comment-classification` — anglais multi-label (80k)

## Démarrage

```bash
cd backend
python -m venv venv
source venv/bin/activate     # Mac/Linux
pip install -r requirements.txt

python model.py              # ~20 min
python api.py                # http://localhost:8000
```

## Endpoints

| Route | Description |
|-------|-------------|
| `POST /predict` | Analyser 1 commentaire |
| `POST /predict/batch` | Analyser jusqu'à 50 commentaires |
| `GET /metrics` | Métriques par type |
| `GET /model/info` | Architecture |
