"""
API REST - FastAPI
Détecteur de Toxicité Multi-Label
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List
import json
import os
import time

app = FastAPI(
    title="Toxicity Detection API",
    description="Détection de toxicité multi-label sur commentaires",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Schemas ──────────────────────────────────────────────────────────────────
class PredictRequest(BaseModel):
    text: str
    threshold_override: Optional[dict] = None  # ex: {"threat": 0.3}

class BatchRequest(BaseModel):
    texts: List[str]

# ─── Predictor singleton ──────────────────────────────────────────────────────
predictor = None

def get_predictor():
    global predictor
    if predictor is None:
        try:
            from model import ToxicityPredictor
            predictor = ToxicityPredictor()
        except Exception as e:
            raise HTTPException(503, f"Modèle non disponible. Lancez : python model.py — {e}")
    return predictor

# ─── Routes ───────────────────────────────────────────────────────────────────
@app.get("/")
def root():
    return {
        "service": "Toxicity Detection API",
        "version": "1.0.0",
        "types": ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"],
        "endpoints": {
            "POST /predict":       "Analyser un commentaire",
            "POST /predict/batch": "Analyser plusieurs commentaires",
            "GET  /metrics":       "Métriques d'entraînement",
            "GET  /model/info":    "Architecture",
            "GET  /health":        "Statut",
        },
    }

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_trained": os.path.exists("saved_model/toxicity_model.keras"),
        "timestamp": time.time(),
    }

@app.post("/predict")
def predict(req: PredictRequest):
    """
    Analyse un commentaire et retourne les scores pour 6 types de toxicité.

    Exemple :
        { "text": "Tu es vraiment stupide et tu devrait mourir" }
    """
    if not req.text.strip():
        raise HTTPException(400, "Le texte ne peut pas être vide")

    p = get_predictor()

    # Override des seuils si fourni
    if req.threshold_override:
        original = p.thresholds.copy()
        p.thresholds.update(req.threshold_override)

    t0 = time.time()
    result = p.predict(req.text)
    result["inference_time_ms"] = round((time.time() - t0) * 1000, 2)

    if req.threshold_override:
        p.thresholds = original

    return result

@app.post("/predict/batch")
def predict_batch(req: BatchRequest):
    """Analyse plusieurs commentaires en une seule requête."""
    if not req.texts:
        raise HTTPException(400, "La liste de textes est vide")
    if len(req.texts) > 50:
        raise HTTPException(400, "Maximum 50 textes par batch")

    p = get_predictor()
    t0 = time.time()
    results = [p.predict(text) for text in req.texts]
    total_ms = round((time.time() - t0) * 1000, 2)

    return {
        "results": results,
        "total_texts": len(results),
        "toxic_count": sum(1 for r in results if r["is_toxic"]),
        "total_inference_ms": total_ms,
    }

@app.get("/metrics")
def get_metrics():
    if not os.path.exists("saved_model/metrics.json"):
        raise HTTPException(404, "Lancez d'abord : python model.py")
    with open("saved_model/metrics.json") as f:
        return json.load(f)

@app.get("/model/info")
def model_info():
    return {
        "name": "ToxicityDetector",
        "architecture": "Embedding → Conv1D(2,3,4) → BiGRU → Attention → 6×Sigmoid",
        "vocab_size": 30000,
        "max_len": 150,
        "output_types": {
            "toxic":         "Commentaire nuisible ou irrespectueux",
            "severe_toxic":  "Contenu extrêmement offensant",
            "obscene":       "Langage vulgaire ou grossier",
            "threat":        "Menace ou appel à la violence",
            "insult":        "Attaque personnelle directe",
            "identity_hate": "Discrimination (origine, genre, religion…)",
        },
        "vs_previous": {
            "encodeur": "TF-IDF / Embedding → Conv1D multi-scale",
            "réseau": "LSTM / GRU → BiGRU plus léger",
            "sortie": "Softmax → Sigmoid multi-label",
            "nouveauté": "6 labels simultanés + seuils ajustables",
        },
    }

if __name__ == "__main__":
    import uvicorn
    print("=" * 50)
    print("  Toxicity Detection API")
    print("  Docs : http://localhost:8000/docs")
    print("=" * 50)
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)
