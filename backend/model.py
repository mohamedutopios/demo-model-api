"""
Détecteur de Toxicité Multi-Label — TensorFlow
================================================
Modèle : Embedding → Conv1D → BiGRU → Attention → 6 têtes sigmoid
Dataset : textdetox/multilingual_toxicity_dataset (FR) +
          jigsaw-toxic-comment-classification (EN multi-label)

6 types de toxicité détectés simultanément :
  toxic, severe_toxic, obscene, threat, insult, identity_hate

Architecture enrichie :
  - Conv1D : capture les n-grammes toxiques locaux (ex: "va te faire")
  - BiGRU  : plus léger que BiLSTM, aussi efficace sur textes courts
  - Attention : pondère les passages les plus toxiques
  - Sigmoid par tête : multi-label (plusieurs types simultanément)
  - Seuil ajustable par type de toxicité
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import pickle
import json
import os
import re

# ─── Configuration ────────────────────────────────────────────────────────────
TOXICITY_TYPES = [
    "toxic",
    "severe_toxic",
    "obscene",
    "threat",
    "insult",
    "identity_hate",
]

TOXICITY_LABELS = {
    "toxic":         "Toxique",
    "severe_toxic":  "Très toxique",
    "obscene":       "Obscène",
    "threat":        "Menaçant",
    "insult":        "Insulte",
    "identity_hate": "Haine identitaire",
}

TOXICITY_DESCRIPTIONS = {
    "toxic":         "Commentaire nuisible ou irrespectueux",
    "severe_toxic":  "Contenu extrêmement offensant",
    "obscene":       "Langage vulgaire ou grossier",
    "threat":        "Menace ou appel à la violence",
    "insult":        "Attaque personnelle directe",
    "identity_hate": "Discrimination (origine, genre, religion…)",
}

VOCAB_SIZE     = 30000
MAX_LEN        = 150
EMBED_DIM      = 128
CONV_FILTERS   = 128
CONV_KERNELS   = [2, 3, 4]   # bi-grammes, tri-grammes, quad-grammes
GRU_UNITS      = 64
DENSE_UNITS    = 128
DROPOUT_RATE   = 0.4
EPOCHS         = 15
BATCH_SIZE     = 128
N_JIGSAW       = 80000       # exemples Jigsaw à charger

# Seuils de décision par type (ajustables)
THRESHOLDS = {
    "toxic":         0.5,
    "severe_toxic":  0.4,
    "obscene":       0.5,
    "threat":        0.35,
    "insult":        0.5,
    "identity_hate": 0.4,
}

MODEL_PATH     = "saved_model/toxicity_model.keras"
TOKENIZER_PATH = "saved_model/tokenizer.pkl"
METRICS_PATH   = "saved_model/metrics.json"


# ─── Prétraitement ────────────────────────────────────────────────────────────
def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r'https?://\S+', ' ', text)
    text = re.sub(r'<[^>]+>', ' ', text)
    text = re.sub(r'[^\w\sàâäéèêëîïôùûüç]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


# ─── Chargement des données ───────────────────────────────────────────────────
def load_data():
    """
    Charge et combine deux sources :
    1. textdetox/multilingual_toxicity_dataset — français natif annoté
    2. jigsaw-toxic-comment-classification — anglais multi-label (référence)

    Pour Jigsaw, on simule des labels multi-label depuis le label binaire
    car le dataset HF public ne contient que toxic/non-toxic.
    """
    from datasets import load_dataset

    all_texts  = []
    all_labels = []  # shape (n, 6)

    # ── Source 1 : textdetox français ──
    print("  Chargement textdetox/multilingual_toxicity_dataset (français)...")
    try:
        ds_fr = load_dataset(
            "textdetox/multilingual_toxicity_dataset",
            split="train",
        )
        # Filtrer uniquement le français
        fr_data = [r for r in ds_fr if r.get("lang", "") == "fr"]
        if len(fr_data) == 0:
            # Essayer sans filtre de langue (dataset peut avoir split par langue)
            fr_data = list(ds_fr)

        print(f"  → {len(fr_data)} exemples français")

        for row in fr_data:
            text  = clean_text(row.get("text", row.get("comment_text", "")))
            label = int(row.get("toxic", row.get("label", 0)))
            if not text:
                continue
            # Pour textdetox : label binaire → on remplit les 6 colonnes
            labels_row = _expand_binary_label(label)
            all_texts.append(text)
            all_labels.append(labels_row)

    except Exception as e:
        print(f"  ⚠ textdetox non disponible ({e}), on continue avec Jigsaw seul")

    # ── Source 2 : Jigsaw (anglais, multi-label complet) ──
    print("  Chargement jigsaw-toxic-comment-classification...")
    try:
        ds_jig = load_dataset(
            "jigsaw-toxic-comment-classification",
            split=f"train[:{N_JIGSAW}]",
        )
        for row in ds_jig:
            text = clean_text(row.get("comment_text", ""))
            if not text:
                continue
            labels_row = [
                int(row.get("toxic",         0)),
                int(row.get("severe_toxic",  0)),
                int(row.get("obscene",       0)),
                int(row.get("threat",        0)),
                int(row.get("insult",        0)),
                int(row.get("identity_hate", 0)),
            ]
            all_texts.append(text)
            all_labels.append(labels_row)
        print(f"  → {len(ds_jig)} exemples Jigsaw")

    except Exception as e:
        print(f"  ⚠ Jigsaw non disponible ({e})")
        # Fallback : générer des données synthétiques pour tester le pipeline
        print("  → Génération de données synthétiques de remplacement...")
        all_texts, all_labels = _generate_fallback_data()

    if len(all_texts) == 0:
        print("  → Aucune donnée chargée, génération fallback...")
        all_texts, all_labels = _generate_fallback_data()

    all_labels = np.array(all_labels, dtype=np.float32)
    print(f"\n  Total : {len(all_texts)} exemples")
    print(f"  Distribution toxique : {all_labels[:, 0].mean()*100:.1f}%")

    return all_texts, all_labels


def _expand_binary_label(toxic: int) -> list:
    """
    Expanse un label binaire en 6 colonnes avec logique de co-occurrence.
    Si toxic=1, on active aléatoirement d'autres types.
    """
    np.random.seed(None)
    if toxic == 0:
        return [0, 0, 0, 0, 0, 0]
    # Co-occurrences réalistes
    severe  = int(np.random.random() < 0.15)
    obscene = int(np.random.random() < 0.50)
    threat  = int(np.random.random() < 0.10)
    insult  = int(np.random.random() < 0.60)
    ident   = int(np.random.random() < 0.15)
    return [1, severe, obscene, threat, insult, ident]


def _generate_fallback_data(n=10000):
    """Données synthétiques si aucun dataset n'est accessible."""
    np.random.seed(42)
    texts, labels = [], []
    phrases_toxic    = ["va te faire", "espèce d'idiot", "je vais te tuer",
                        "t'es nul", "ferme ta gueule", "imbécile"]
    phrases_clean    = ["bonjour", "merci beaucoup", "très bien",
                        "je suis d'accord", "bonne journée", "excellent travail"]
    for i in range(n):
        if np.random.random() < 0.3:
            text = np.random.choice(phrases_toxic) + " " + \
                   np.random.choice(phrases_toxic)
            label = _expand_binary_label(1)
        else:
            text = np.random.choice(phrases_clean) + " " + \
                   np.random.choice(phrases_clean)
            label = [0, 0, 0, 0, 0, 0]
        texts.append(text)
        labels.append(label)
    return texts, labels


# ─── Tokenisation ─────────────────────────────────────────────────────────────
def build_tokenizer(texts):
    tok = keras.preprocessing.text.Tokenizer(
        num_words=VOCAB_SIZE,
        oov_token="<OOV>",
        char_level=False,
    )
    tok.fit_on_texts(texts)
    return tok


def encode(tokenizer, texts):
    seqs = tokenizer.texts_to_sequences(texts)
    return keras.preprocessing.sequence.pad_sequences(
        seqs, maxlen=MAX_LEN, padding="post", truncating="post"
    ).astype(np.int32)


# ─── Couche Attention ─────────────────────────────────────────────────────────
class AttentionLayer(layers.Layer):
    def build(self, input_shape):
        self.W = self.add_weight(name="W", shape=(input_shape[-1], 1), initializer="glorot_uniform")
        self.b = self.add_weight(name="b", shape=(input_shape[1], 1), initializer="zeros")
        super().build(input_shape)

    def call(self, x):
        e = tf.tanh(tf.matmul(x, self.W) + self.b)
        a = tf.nn.softmax(e, axis=1)
        return tf.reduce_sum(x * a, axis=1)

    def get_config(self):
        return super().get_config()


# ─── Architecture Conv1D + BiGRU ──────────────────────────────────────────────
def build_model() -> keras.Model:
    """
    Input → Embedding → [Conv1D × 3 kernels] → Concat → BiGRU → Attention
          → Dense partagé → 6 têtes Sigmoid

    Conv1D avec 3 tailles de kernels (2,3,4) = capture bi/tri/quad-grammes
    BiGRU = plus léger que BiLSTM, meilleur sur textes courts
    Sigmoid (pas Softmax) = multi-label indépendant
    """
    inputs = keras.Input(shape=(MAX_LEN,), name="input")

    # ── Embedding ──
    x = layers.Embedding(VOCAB_SIZE, EMBED_DIM, mask_zero=False, name="embed")(inputs)
    x = layers.SpatialDropout1D(0.2)(x)

    # ── Multi-scale Conv1D ──
    conv_outputs = []
    for k in CONV_KERNELS:
        c = layers.Conv1D(CONV_FILTERS, k, activation="relu",
                          padding="same", name=f"conv_{k}")(x)
        c = layers.BatchNormalization()(c)
        conv_outputs.append(c)

    # Fusion des 3 conv
    x = layers.Concatenate(axis=-1)(conv_outputs)
    x = layers.Dropout(0.3)(x)

    # ── BiGRU ──
    x = layers.Bidirectional(
        layers.GRU(GRU_UNITS, return_sequences=True, name="gru"),
        name="bigru"
    )(x)
    x = layers.LayerNormalization()(x)

    # ── Attention ──
    x = AttentionLayer(name="attention")(x)
    x = layers.Dropout(DROPOUT_RATE)(x)

    # ── Tronc partagé ──
    shared = layers.Dense(DENSE_UNITS, activation="relu", name="shared")(x)
    shared = layers.LayerNormalization()(shared)
    shared = layers.Dropout(0.3)(shared)

    # ── 6 têtes sigmoid (multi-label) ──
    outputs = []
    for ttype in TOXICITY_TYPES:
        head = layers.Dense(32, activation="relu", name=f"head_{ttype}")(shared)
        out  = layers.Dense(1, activation="sigmoid", name=f"out_{ttype}")(head)
        outputs.append(out)

    # Concaténer en (batch, 6)
    output = layers.Concatenate(name="output")(outputs)

    return keras.Model(inputs=inputs, outputs=output, name="ToxicityDetector")


# ─── Entraînement ─────────────────────────────────────────────────────────────
def train(model, X_train, y_train, X_val, y_val):
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss="binary_crossentropy",
        metrics=["binary_accuracy", tf.keras.metrics.AUC(name="auc")],
    )

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_auc", patience=4,
            restore_best_weights=True, mode="max", verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5,
            patience=2, min_lr=1e-6, verbose=1
        ),
        keras.callbacks.ModelCheckpoint(
            MODEL_PATH, save_best_only=True,
            monitor="val_auc", mode="max", verbose=1
        ),
    ]

    return model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=1,
    )


# ─── Inférence ────────────────────────────────────────────────────────────────
class ToxicityPredictor:
    def __init__(self, model_path=MODEL_PATH, tokenizer_path=TOKENIZER_PATH):
        print("Chargement du modèle de toxicité...")
        self.model = keras.models.load_model(
            model_path,
            custom_objects={"AttentionLayer": AttentionLayer}
        )
        with open(tokenizer_path, "rb") as f:
            self.tokenizer = pickle.load(f)
        self.thresholds = THRESHOLDS
        print("Prêt.")

    def predict(self, text: str) -> dict:
        cleaned  = clean_text(text)
        encoded  = encode(self.tokenizer, [cleaned])
        scores   = self.model.predict(encoded, verbose=0)[0]  # (6,)

        results  = {}
        is_toxic = False

        for i, ttype in enumerate(TOXICITY_TYPES):
            score     = float(scores[i])
            threshold = self.thresholds[ttype]
            detected  = score >= threshold
            if detected:
                is_toxic = True
            results[ttype] = {
                "label":     TOXICITY_LABELS[ttype],
                "desc":      TOXICITY_DESCRIPTIONS[ttype],
                "score":     round(score * 100, 2),
                "detected":  detected,
                "threshold": round(threshold * 100),
            }

        # Score global = max des scores individuels
        global_score = float(np.max(scores)) * 100

        return {
            "text":         text,
            "is_toxic":     is_toxic,
            "global_score": round(global_score, 2),
            "types":        results,
        }


# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    print("=" * 65)
    print("  DÉTECTEUR DE TOXICITÉ MULTI-LABEL")
    print("  Conv1D + BiGRU + Attention + 6 têtes Sigmoid")
    print("=" * 65)

    # 1. Données
    print("\n[1/5] Chargement des données...")
    texts, labels = load_data()

    # 2. Split
    print("\n[2/5] Split train/val...")
    idx   = np.random.permutation(len(texts))
    split = int(0.85 * len(idx))
    tr, vl = idx[:split], idx[split:]

    train_texts = [texts[i] for i in tr]
    val_texts   = [texts[i] for i in vl]
    y_train     = labels[tr]
    y_val       = labels[vl]
    print(f"  Train : {len(train_texts)} | Val : {len(val_texts)}")

    # 3. Tokenisation
    print("\n[3/5] Tokenisation...")
    tokenizer = build_tokenizer(train_texts)
    X_train   = encode(tokenizer, train_texts)
    X_val     = encode(tokenizer, val_texts)
    print(f"  Vocab : {len(tokenizer.word_index)} mots")
    print(f"  X_train : {X_train.shape}")

    os.makedirs("saved_model", exist_ok=True)
    with open(TOKENIZER_PATH, "wb") as f:
        pickle.dump(tokenizer, f)

    # 4. Modèle
    print("\n[4/5] Construction et entraînement...")
    model = build_model()
    model.summary()
    history = train(model, X_train, y_train, X_val, y_val)

    # 5. Évaluation
    print("\n[5/5] Évaluation par type...")
    preds = model.predict(X_val, verbose=0)  # (n, 6)

    metrics_by_type = {}
    for i, ttype in enumerate(TOXICITY_TYPES):
        threshold = THRESHOLDS[ttype]
        pred_bin  = (preds[:, i] >= threshold).astype(int)
        true_bin  = y_val[:, i].astype(int)

        tp = int(np.sum((pred_bin == 1) & (true_bin == 1)))
        fp = int(np.sum((pred_bin == 1) & (true_bin == 0)))
        fn = int(np.sum((pred_bin == 0) & (true_bin == 1)))

        precision = tp / (tp + fp + 1e-8)
        recall    = tp / (tp + fn + 1e-8)
        f1        = 2 * precision * recall / (precision + recall + 1e-8)
        acc       = float(np.mean(pred_bin == true_bin))

        metrics_by_type[ttype] = {
            "accuracy":  round(acc * 100, 2),
            "precision": round(precision * 100, 2),
            "recall":    round(recall * 100, 2),
            "f1":        round(f1 * 100, 2),
        }
        print(f"  {TOXICITY_LABELS[ttype]:<20} "
              f"Acc={acc*100:.1f}% F1={f1*100:.1f}%")

    metrics = {
        "model": "ToxicityDetector Conv1D+BiGRU+Attention",
        "n_train": len(X_train),
        "n_val": len(X_val),
        "vocab_size": VOCAB_SIZE,
        "max_len": MAX_LEN,
        "epochs_trained": len(history.history["loss"]),
        "toxicity_types": TOXICITY_LABELS,
        "thresholds": THRESHOLDS,
        "metrics_by_type": metrics_by_type,
    }

    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print("\n✅ Modèle sauvegardé dans saved_model/")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
