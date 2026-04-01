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

# ══════════════════════════════════════════════════════════════════════════════
# IMPORTS
# Pourquoi ces bibliothèques ?
# - numpy      : manipuler des tableaux de nombres (les données du modèle)
# - tensorflow : framework de deep learning — construit et entraîne le réseau
# - keras      : API haut niveau de TensorFlow — simplifie la création du modèle
# - pickle     : sauvegarder/charger des objets Python sur le disque (tokenizer)
# - json       : lire/écrire les métriques dans un fichier texte structuré
# - os         : créer des dossiers (saved_model/) si nécessaire
# - re         : expressions régulières pour nettoyer le texte
# ══════════════════════════════════════════════════════════════════════════════
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import pickle
import json
import os
import re


# ══════════════════════════════════════════════════════════════════════════════
# BLOC 1 — CONFIGURATION GLOBALE
# Pourquoi ce bloc ?
# Centraliser tous les hyperparamètres en haut du fichier pour pouvoir
# les modifier facilement sans chercher dans tout le code.
# Un hyperparamètre = un réglage qui influence comment le modèle apprend.
# ══════════════════════════════════════════════════════════════════════════════

# Les 6 types de toxicité que le modèle doit détecter simultanément.
# Ordre important : chaque index (0 à 5) correspond à une colonne dans y_train.
TOXICITY_TYPES = [
    "toxic",          # 0 — toxicité générale
    "severe_toxic",   # 1 — toxicité extrême
    "obscene",        # 2 — contenu vulgaire
    "threat",         # 3 — menace
    "insult",         # 4 — insulte personnelle
    "identity_hate",  # 5 — haine identitaire
]

# Labels lisibles pour l'affichage dans les résultats de prédiction
TOXICITY_LABELS = {
    "toxic":         "Toxique",
    "severe_toxic":  "Très toxique",
    "obscene":       "Obscène",
    "threat":        "Menaçant",
    "insult":        "Insulte",
    "identity_hate": "Haine identitaire",
}

# Descriptions courtes retournées dans le JSON de prédiction
TOXICITY_DESCRIPTIONS = {
    "toxic":         "Commentaire nuisible ou irrespectueux",
    "severe_toxic":  "Contenu extrêmement offensant",
    "obscene":       "Langage vulgaire ou grossier",
    "threat":        "Menace ou appel à la violence",
    "insult":        "Attaque personnelle directe",
    "identity_hate": "Discrimination (origine, genre, religion…)",
}

# ── Hyperparamètres du réseau ──────────────────────────────────────────────
VOCAB_SIZE   = 30000  # Taille du dictionnaire : on garde les 30 000 mots
                      # les plus fréquents. Au-delà → trop rare, peu utile.
MAX_LEN      = 150    # Toutes les phrases sont ramenées à 150 mots.
                      # Trop court → on perd du contexte.
                      # Trop long  → calculs inutiles, mémoire gaspillée.
EMBED_DIM    = 128    # Chaque mot est représenté par 128 chiffres (coordonnées).
                      # Plus grand → plus expressif mais plus lourd.
CONV_FILTERS = 128    # Nombre de "détecteurs" dans chaque Conv1D.
                      # Chaque filtre apprend à reconnaître un type de motif toxique.
CONV_KERNELS = [2, 3, 4]  # Tailles des fenêtres de scan :
                           # 2 = bi-grammes ("ta gueule")
                           # 3 = tri-grammes ("va te faire")
                           # 4 = quad-grammes ("je vais te tuer")
GRU_UNITS    = 64     # Mémoire du BiGRU : 64 × 2 directions = 128 valeurs.
                      # Suffisant pour des textes courts (commentaires).
DENSE_UNITS  = 128    # Taille de la couche Dense partagée entre les 6 têtes.
DROPOUT_RATE = 0.4    # 40% des neurones désactivés aléatoirement pendant
                      # l'entraînement → force le réseau à ne pas mémoriser,
                      # il doit généraliser. Technique anti-surapprentissage.
EPOCHS       = 15     # Maximum 15 passages sur toutes les données.
                      # En pratique, EarlyStopping arrête avant si plus de progrès.
BATCH_SIZE   = 128    # Nombre de phrases traitées ensemble avant une correction
                      # des poids. Plus grand = plus stable mais plus lent.
N_JIGSAW     = 80000  # On limite Jigsaw à 80 000 exemples pour rester rapide.

# ── Seuils de décision par type ───────────────────────────────────────────
# Pourquoi des seuils différents ?
# Chaque type n'a pas le même coût d'erreur.
# - "threat" à 0.35 : mieux vaut un faux positif (sur-détecter) qu'un raté.
#   Une menace non détectée est bien plus grave qu'une fausse alarme.
# - "toxic" à 0.5   : seuil standard, équilibre précision/rappel.
THRESHOLDS = {
    "toxic":         0.5,   # standard
    "severe_toxic":  0.4,   # légèrement plus sensible
    "obscene":       0.5,   # standard
    "threat":        0.35,  # très sensible — menaces = priorité sécurité
    "insult":        0.5,   # standard
    "identity_hate": 0.4,   # légèrement plus sensible
}

# ── Chemins des fichiers générés après entraînement ───────────────────────
MODEL_PATH     = "saved_model/toxicity_model.keras"  # poids du réseau
TOKENIZER_PATH = "saved_model/tokenizer.pkl"          # dictionnaire mots→indices
METRICS_PATH   = "saved_model/metrics.json"           # rapport d'évaluation


# ══════════════════════════════════════════════════════════════════════════════
# BLOC 2 — NETTOYAGE DU TEXTE
# Pourquoi ce bloc ?
# Le modèle est sensible à la forme des mots : "IDIOT", "Idiot" et "idiot"
# seraient traités comme 3 mots différents sans nettoyage. On uniformise
# toutes les phrases pour qu'elles soient comparables entre elles.
# Cette fonction est appelée AVANT toute tokenisation, sur chaque phrase.
# ══════════════════════════════════════════════════════════════════════════════
def clean_text(text: str) -> str:
    text = str(text).lower()                              # "IDIOT" → "idiot"
                                                          # Uniformise la casse
    text = re.sub(r'https?://\S+', ' ', text)             # "voir https://t.co/xyz" → "voir "
                                                          # Les URLs ne portent aucun sens toxique
    text = re.sub(r'<[^>]+>', ' ', text)                  # "<b>nul</b>" → " nul "
                                                          # Balises HTML = bruit inutile
    text = re.sub(r'[^\w\sàâäéèêëîïôùûüç]', ' ', text)   # "idiot!!!" → "idiot   "
                                                          # Garde lettres, chiffres et accents français
                                                          # Supprime ponctuation, emojis...
    text = re.sub(r'\s+', ' ', text).strip()              # "idiot   nul" → "idiot nul"
                                                          # Normalise les espaces multiples
    return text


# ══════════════════════════════════════════════════════════════════════════════
# BLOC 3 — CHARGEMENT DES DONNÉES
# Pourquoi ce bloc ?
# Le modèle a besoin d'exemples DÉJÀ ANNOTÉS pour apprendre.
# On charge 2 sources complémentaires :
#   1. textdetox (FR) : commentaires français, label binaire (toxic / pas toxic)
#   2. Jigsaw (EN)    : commentaires anglais, 6 labels simultanés (référence mondiale)
# Les deux sont fusionnés dans un seul tableau avant l'entraînement.
# ══════════════════════════════════════════════════════════════════════════════
def load_data():
    from datasets import load_dataset  # bibliothèque HuggingFace pour charger des datasets publics

    all_texts  = []   # liste de toutes les phrases nettoyées
    all_labels = []   # liste de listes [toxic, severe, obscene, threat, insult, hate]

    # ── Source 1 : textdetox — commentaires français annotés ──────────────
    # Pourquoi textdetox ?
    # Le dataset Jigsaw est en anglais. Pour que le modèle fonctionne aussi
    # en français, on a besoin d'exemples natifs français.
    print("  Chargement textdetox/multilingual_toxicity_dataset (français)...")
    try:
        ds_fr = load_dataset(
            "textdetox/multilingual_toxicity_dataset",
            split="train",
        )
        fr_data = [r for r in ds_fr if r.get("lang", "") == "fr"]  # filtre langue française
        if len(fr_data) == 0:
            fr_data = list(ds_fr)  # fallback si pas de colonne "lang"

        for row in fr_data:
            text  = clean_text(row.get("text", row.get("comment_text", "")))
            label = int(row.get("toxic", row.get("label", 0)))
            if not text:
                continue
            # Problème : textdetox n'a qu'un label binaire (0 ou 1).
            # Solution : on l'expanse en 6 colonnes avec des probabilités réalistes.
            labels_row = _expand_binary_label(label)
            all_texts.append(text)
            all_labels.append(labels_row)

    except Exception as e:
        # Si HuggingFace est inaccessible (réseau restreint, quota dépassé…)
        # on continue sans planter — Jigsaw sera chargé seul.
        print(f"  ⚠ textdetox non disponible ({e}), on continue avec Jigsaw seul")

    # ── Source 2 : Jigsaw — commentaires anglais avec 6 labels directs ────
    # Pourquoi Jigsaw ?
    # C'est la base de référence mondiale pour la détection de toxicité.
    # Annotée par des humains chez Google avec les 6 types exactement.
    # On limite à N_JIGSAW = 80 000 exemples pour rester rapide à entraîner.
    print("  Chargement jigsaw-toxic-comment-classification...")
    try:
        ds_jig = load_dataset(
            "jigsaw-toxic-comment-classification",
            split=f"train[:{N_JIGSAW}]",  # charge seulement les N premiers
        )
        for row in ds_jig:
            text = clean_text(row.get("comment_text", ""))
            if not text:
                continue
            # Ici pas besoin d'expansion : les 6 labels existent déjà dans Jigsaw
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

    except Exception as e:
        print(f"  ⚠ Jigsaw non disponible ({e})")
        # Si même Jigsaw échoue, on génère des données fictives pour tester le pipeline
        print("  → Génération de données synthétiques de remplacement...")
        all_texts, all_labels = _generate_fallback_data()

    # Si on n'a chargé aucune donnée du tout → fallback synthétique
    if len(all_texts) == 0:
        all_texts, all_labels = _generate_fallback_data()

    # Convertir la liste de listes en tableau numpy 2D (n_exemples, 6)
    # Pourquoi numpy ? C'est le format attendu par TensorFlow pour l'entraînement.
    all_labels = np.array(all_labels, dtype=np.float32)

    print(f"\n  Total : {len(all_texts)} exemples")
    print(f"  Distribution toxique : {all_labels[:, 0].mean()*100:.1f}%")

    return all_texts, all_labels


# ══════════════════════════════════════════════════════════════════════════════
# BLOC 4 — EXPANSION LABEL BINAIRE → 6 COLONNES
# Pourquoi ce bloc ?
# textdetox ne fournit qu'un seul label : "c'est toxique" ou "ce n'est pas toxique".
# Mais notre modèle a besoin de 6 labels simultanés.
# On simule les 5 labels manquants avec des probabilités basées sur des
# co-occurrences réalistes observées dans Jigsaw :
#   - 60% des phrases toxiques sont aussi des insultes (très souvent co-présents)
#   - seulement 10% sont des menaces (beaucoup plus rare)
# ══════════════════════════════════════════════════════════════════════════════
def _expand_binary_label(toxic: int) -> list:
    np.random.seed(None)  # seed aléatoire pour que chaque phrase soit différente
    if toxic == 0:
        return [0, 0, 0, 0, 0, 0]  # pas toxique = tous les types à 0
    # Si la phrase est toxique, on active d'autres types avec des probabilités
    severe  = int(np.random.random() < 0.15)  # 15% : rarement très sévère
    obscene = int(np.random.random() < 0.50)  # 50% : souvent vulgaire aussi
    threat  = int(np.random.random() < 0.10)  # 10% : rarement une menace
    insult  = int(np.random.random() < 0.60)  # 60% : souvent une insulte aussi
    ident   = int(np.random.random() < 0.15)  # 15% : rarement de la haine identitaire
    return [1, severe, obscene, threat, insult, ident]
    # Note : toxic = toujours 1 si on est dans ce chemin (c'est la condition d'entrée)


# ══════════════════════════════════════════════════════════════════════════════
# BLOC 5 — DONNÉES DE SECOURS (FALLBACK)
# Pourquoi ce bloc ?
# Si les deux datasets HuggingFace sont inaccessibles (réseau coupé,
# environnement Naval Group sans accès internet, quota dépassé…),
# le pipeline doit quand même pouvoir tourner pour valider l'architecture.
# On génère 10 000 phrases fictives avec des phrases prédéfinies toxiques/clean.
# Les performances seront mauvaises — ce n'est pas le but, on teste juste le code.
# ══════════════════════════════════════════════════════════════════════════════
def _generate_fallback_data(n=10000):
    np.random.seed(42)  # seed fixe pour que le fallback soit reproductible
    texts, labels = [], []
    phrases_toxic = ["va te faire", "espèce d'idiot", "je vais te tuer",
                     "t'es nul", "ferme ta gueule", "imbécile"]
    phrases_clean = ["bonjour", "merci beaucoup", "très bien",
                     "je suis d'accord", "bonne journée", "excellent travail"]
    for i in range(n):
        if np.random.random() < 0.3:  # 30% de chances de générer une phrase toxique
            # concatène deux phrases toxiques au hasard
            text  = np.random.choice(phrases_toxic) + " " + np.random.choice(phrases_toxic)
            label = _expand_binary_label(1)
        else:  # 70% de chances de générer une phrase clean
            text  = np.random.choice(phrases_clean) + " " + np.random.choice(phrases_clean)
            label = [0, 0, 0, 0, 0, 0]
        texts.append(text)
        labels.append(label)
    return texts, labels


# ══════════════════════════════════════════════════════════════════════════════
# BLOC 6 — TOKENISATION : MOTS → NOMBRES
# Pourquoi ce bloc ?
# Un réseau de neurones ne comprend que des chiffres, jamais du texte brut.
# On construit un dictionnaire {mot: numéro_unique} pour encoder chaque phrase.
# Ce dictionnaire est appris uniquement sur les données d'entraînement
# (jamais sur la validation) pour éviter la "fuite de données".
# ══════════════════════════════════════════════════════════════════════════════
def build_tokenizer(texts):
    tok = keras.preprocessing.text.Tokenizer(
        num_words=VOCAB_SIZE,   # limite à 30 000 mots — les plus fréquents
                                # Les mots rares (noms propres, fautes) seraient
                                # du bruit plus que de l'information utile
        oov_token="<OOV>",      # Out-Of-Vocabulary : tout mot inconnu en inférence
                                # reçoit cet indice spécial (1) au lieu de planter
        char_level=False,       # on travaille mot par mot (pas lettre par lettre)
                                # "idiot" = 1 token, pas 5 lettres séparées
    )
    tok.fit_on_texts(texts)  # parcourt toutes les phrases, compte les fréquences,
                             # attribue un indice à chaque mot (le + fréquent = indice 2)
    return tok


# ══════════════════════════════════════════════════════════════════════════════
# BLOC 7 — ENCODAGE + ALIGNEMENT À TAILLE FIXE
# Pourquoi ce bloc ?
# Après tokenisation, chaque phrase a une longueur différente.
# Le réseau de neurones exige des entrées de taille IDENTIQUE (matrices fixes).
# On aligne toutes les phrases à MAX_LEN = 150 tokens :
#   - Phrase courte : on ajoute des zéros à la fin (padding)
#   - Phrase longue : on coupe après le 150e mot (truncating)
# ══════════════════════════════════════════════════════════════════════════════
def encode(tokenizer, texts):
    seqs = tokenizer.texts_to_sequences(texts)  # "idiot" → [1047], "bonjour" → [42]
                                                # chaque phrase devient une liste d'entiers
    return keras.preprocessing.sequence.pad_sequences(
        seqs,
        maxlen=MAX_LEN,       # taille cible : 150 tokens exactement
        padding="post",       # les zéros sont ajoutés APRÈS le texte
                              # (plus naturel que de les mettre avant)
        truncating="post"     # si trop long, on coupe la FIN de la phrase
                              # (on garde le début qui contient souvent l'essentiel)
    ).astype(np.int32)        # int32 = entiers 32 bits, format attendu par Keras Embedding


# ══════════════════════════════════════════════════════════════════════════════
# BLOC 8 — COUCHE ATTENTION PERSONNALISÉE
# Pourquoi ce bloc ?
# Dans une phrase de 150 mots, tous les mots ne sont pas également importants.
# "Tu es vraiment stupide et je vais te tuer" → "stupide" et "tuer" comptent plus
# que "tu", "es", "et".
# Cette couche apprend PENDANT L'ENTRAÎNEMENT à attribuer un poids (0→1)
# à chaque position de la phrase. Les mots importants reçoivent un poids élevé.
# Résultat : un seul vecteur de 128 chiffres résumant toute la phrase,
# pondéré par l'importance de chaque mot.
# ══════════════════════════════════════════════════════════════════════════════
class AttentionLayer(layers.Layer):
    def build(self, input_shape):
        # W et b sont des poids APPRIS — ils définissent "qu'est-ce qui est important"
        # Initialisé avec glorot_uniform (petites valeurs aléatoires bien calibrées)
        self.W = self.add_weight(
            name="W",
            shape=(input_shape[-1], 1),   # (128, 1) : projette chaque vecteur en 1 score
            initializer="glorot_uniform"
        )
        self.b = self.add_weight(
            name="b",
            shape=(input_shape[1], 1),    # (150, 1) : un biais par position
            initializer="zeros"           # biais initialement nuls
        )
        super().build(input_shape)

    def call(self, x):
        # x shape : (batch, 150, 128) — 150 vecteurs de 128 dims par phrase
        e = tf.tanh(tf.matmul(x, self.W) + self.b)  # score brut d'importance par mot
                                                      # tanh pour borner entre -1 et +1
        a = tf.nn.softmax(e, axis=1)                  # convertit en probabilités (somme=1)
                                                      # axis=1 = sur les 150 positions
        return tf.reduce_sum(x * a, axis=1)           # somme pondérée : chaque vecteur
                                                      # multiplié par son poids → (batch, 128)
    def get_config(self):
        return super().get_config()  # nécessaire pour sauvegarder/charger le modèle


# ══════════════════════════════════════════════════════════════════════════════
# BLOC 9 — ARCHITECTURE DU RÉSEAU
# Pourquoi cette architecture précise ?
# Chaque couche a un rôle spécifique qu'une autre couche ne pourrait pas remplir.
#
# Embedding  : convertit les indices en vecteurs denses → donne du "sens" aux mots
# Conv1D × 3 : détecte les expressions toxiques locales (bi/tri/quad-grammes)
# BiGRU      : lit la phrase dans les 2 sens pour capturer le contexte global
# Attention  : identifie les passages les plus révélateurs
# Dense ×6   : 6 juges indépendants → classification multi-label avec sigmoid
# ══════════════════════════════════════════════════════════════════════════════
def build_model() -> keras.Model:
    # ── Entrée : 150 indices entiers (une phrase encodée) ─────────────────
    inputs = keras.Input(shape=(MAX_LEN,), name="input")  # (batch, 150)

    # ── Couche 1 : Embedding ──────────────────────────────────────────────
    # Convertit chaque indice entier en un vecteur de 128 coordonnées.
    # Ces coordonnées sont APPRISES : après entraînement, "idiot" et "stupide"
    # auront des vecteurs proches car ils apparaissent dans les mêmes contextes.
    # SpatialDropout1D : désactive des canaux entiers (pas des neurones individuels)
    # → plus efficace que le Dropout classique sur les embeddings.
    x = layers.Embedding(VOCAB_SIZE, EMBED_DIM, mask_zero=False, name="embed")(inputs)
    # (batch, 150) → (batch, 150, 128)
    x = layers.SpatialDropout1D(0.2)(x)  # 20% des 128 dimensions désactivées aléatoirement

    # ── Couche 2 : Conv1D multi-échelle (3 kernels en parallèle) ──────────
    # Pourquoi 3 Conv1D en parallèle ?
    # Un seul kernel ne peut capturer qu'une taille d'expression.
    # Avec 3 kernels (2, 3, 4) on capture simultanément les bi-grammes,
    # tri-grammes et quad-grammes. Les 3 résultats sont ensuite fusionnés.
    conv_outputs = []
    for k in CONV_KERNELS:  # k = 2, puis 3, puis 4
        c = layers.Conv1D(
            CONV_FILTERS,       # 128 filtres = 128 détecteurs de motifs différents
            k,                  # taille de la fenêtre de scan
            activation="relu",  # relu : garde les valeurs positives, zéro les négatives
                                # → filtre les motifs "non détectés"
            padding="same",     # la sortie a la même longueur que l'entrée (150)
            name=f"conv_{k}"
        )(x)
        c = layers.BatchNormalization()(c)  # normalise les activations
                                            # → stabilise et accélère l'entraînement
        conv_outputs.append(c)

    # Fusion des 3 Conv1D : on concatène sur l'axe des canaux
    # (batch, 150, 128) × 3 → (batch, 150, 384)
    x = layers.Concatenate(axis=-1)(conv_outputs)
    x = layers.Dropout(0.3)(x)  # régularisation avant le BiGRU

    # ── Couche 3 : BiGRU (Bidirectional Gated Recurrent Unit) ─────────────
    # Pourquoi bidirectionnel ?
    # "Ce n'est pas du tout acceptable" → sans lire la suite, "acceptable" semble positif.
    # En lisant aussi de droite à gauche, le GRU comprend la négation.
    # Pourquoi GRU et pas LSTM ?
    # GRU = 2 portes (reset, update) vs LSTM = 3 portes.
    # Plus rapide à entraîner, performances similaires sur textes courts.
    # return_sequences=True : on passe TOUTES les 150 positions à Attention
    # (si False, on ne passerait que la dernière position → perd de l'info)
    x = layers.Bidirectional(
        layers.GRU(GRU_UNITS, return_sequences=True, name="gru"),
        name="bigru"
    )(x)
    # (batch, 150, 384) → (batch, 150, 128)  [64 × 2 directions]
    x = layers.LayerNormalization()(x)  # normalise par rapport à la phrase entière
                                        # (différent de BatchNorm qui normalise par batch)

    # ── Couche 4 : Attention ──────────────────────────────────────────────
    # Réduit les 150 vecteurs en UN SEUL vecteur résumé de 128 dimensions.
    # Les mots porteurs de toxicité reçoivent un poids élevé.
    x = AttentionLayer(name="attention")(x)  # (batch, 150, 128) → (batch, 128)
    x = layers.Dropout(DROPOUT_RATE)(x)      # DROPOUT_RATE = 0.4 → forte régularisation
                                             # juste avant la décision finale

    # ── Couche 5 : Dense partagé (tronc commun) ───────────────────────────
    # Pourquoi partager cette couche entre les 6 têtes ?
    # Les 6 types de toxicité sont corrélés : un texte "threat" est souvent aussi "toxic".
    # La couche partagée capture ces corrélations — les 6 têtes bénéficient
    # du même apprentissage de base, chacune se spécialise ensuite.
    shared = layers.Dense(DENSE_UNITS, activation="relu", name="shared")(x)
    shared = layers.LayerNormalization()(shared)
    shared = layers.Dropout(0.3)(shared)

    # ── Couche 6 : 6 têtes Sigmoid indépendantes ──────────────────────────
    # Pourquoi Sigmoid et pas Softmax ?
    # Softmax : force les probabilités à sommer à 1 → une seule catégorie possible.
    # Sigmoid : chaque score est indépendant entre 0 et 1 → plusieurs catégories
    #           peuvent être vraies simultanément (multi-label).
    # Ex: "obscène = 0.87, insult = 0.92, toxic = 0.95" est parfaitement valide.
    outputs = []
    for ttype in TOXICITY_TYPES:  # une tête par type : toxic, severe_toxic, ...
        head = layers.Dense(32, activation="relu", name=f"head_{ttype}")(shared)
        # couche intermédiaire de 32 neurones : spécialisation pour ce type précis
        out  = layers.Dense(1, activation="sigmoid", name=f"out_{ttype}")(head)
        # 1 neurone sigmoid → score entre 0 et 1 pour ce type
        outputs.append(out)

    # Concatène les 6 sorties scalaires en un seul vecteur (batch, 6)
    output = layers.Concatenate(name="output")(outputs)

    return keras.Model(inputs=inputs, outputs=output, name="ToxicityDetector")


# ══════════════════════════════════════════════════════════════════════════════
# BLOC 10 — ENTRAÎNEMENT
# Pourquoi ce bloc ?
# C'est ici que le modèle "apprend" réellement.
# model.fit() exécute la boucle : prédiction → calcul d'erreur → rétropropagation
# → correction des poids. Répété EPOCHS × (n_exemples / BATCH_SIZE) fois.
# Les callbacks surveillent l'entraînement et l'arrêtent/l'ajustent automatiquement.
# ══════════════════════════════════════════════════════════════════════════════
def train(model, X_train, y_train, X_val, y_val):
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        # Adam : algorithme de correction des poids.
        # 1e-3 = learning rate initial = amplitude des corrections.
        # Trop grand → oscillations. Trop petit → apprentissage trop lent.
        # Adam ajuste automatiquement le learning rate par paramètre.

        loss="binary_crossentropy",
        # Fonction d'erreur pour la classification binaire multi-label.
        # Mesure l'écart entre les scores prédits et les vrais labels (0 ou 1).
        # Pourquoi binary et pas categorical ? Car chaque tête est une décision
        # binaire indépendante (toxique ou pas), pas un choix parmi 6.

        metrics=["binary_accuracy", tf.keras.metrics.AUC(name="auc")],
        # binary_accuracy : % de labels correctement prédits (0 ou 1)
        # AUC (Area Under Curve) : mesure la qualité du classement indépendamment
        # du seuil choisi. 1.0 = parfait, 0.5 = aléatoire.
        # On surveille val_auc (sur validation) et pas val_loss pour EarlyStopping.
    )

    callbacks = [
        # ── Callback 1 : arrêt automatique ────────────────────────────────
        # Surveille val_auc à chaque epoch.
        # Si pas d'amélioration pendant 4 epochs d'affilée → arrêt.
        # restore_best_weights=True : reprend les poids du meilleur epoch
        # (pas forcément le dernier).
        keras.callbacks.EarlyStopping(
            monitor="val_auc", patience=4,
            restore_best_weights=True, mode="max", verbose=1
        ),

        # ── Callback 2 : réduction du learning rate ───────────────────────
        # Si val_loss stagne 2 epochs → divise le learning rate par 2.
        # Pourquoi ? Quand on s'approche d'un minimum, les grandes corrections
        # font dépasser la cible. On réduit l'amplitude pour affiner.
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5,
            patience=2, min_lr=1e-6, verbose=1
        ),

        # ── Callback 3 : sauvegarde du meilleur modèle ────────────────────
        # Sauvegarde automatiquement les poids sur le disque à chaque fois
        # que val_auc s'améliore. Ainsi, même si on arrête l'entraînement,
        # on a toujours le meilleur modèle sauvegardé.
        keras.callbacks.ModelCheckpoint(
            MODEL_PATH, save_best_only=True,
            monitor="val_auc", mode="max", verbose=1
        ),
    ]

    return model.fit(
        X_train, y_train,               # données d'entraînement
        validation_data=(X_val, y_val), # données de validation (jamais utilisées pour corriger)
        epochs=EPOCHS,                  # max 15 passages sur tout le dataset
        batch_size=BATCH_SIZE,          # 128 phrases par correction de poids
        callbacks=callbacks,            # surveillance automatique
        verbose=1,                      # affiche la progression dans le terminal
    )


# ══════════════════════════════════════════════════════════════════════════════
# BLOC 11 — INFÉRENCE (PRÉDICTION EN PRODUCTION)
# Pourquoi ce bloc ?
# Après entraînement, on veut utiliser le modèle sur de nouvelles phrases.
# Cette classe encapsule le chargement du modèle + tokenizer + la logique
# de prédiction dans un objet réutilisable (pattern Singleton dans l'API).
# ══════════════════════════════════════════════════════════════════════════════
class ToxicityPredictor:
    def __init__(self, model_path=MODEL_PATH, tokenizer_path=TOKENIZER_PATH):
        print("Chargement du modèle de toxicité...")
        # Chargement du modèle Keras depuis le disque.
        # custom_objects indispensable : Keras ne connaît pas AttentionLayer
        # de base → on lui dit comment la reconstruire.
        self.model = keras.models.load_model(
            model_path,
            custom_objects={"AttentionLayer": AttentionLayer}
        )
        # Chargement du tokenizer (dictionnaire mots→indices).
        # DOIT être le même que celui utilisé pendant l'entraînement.
        # Si on utilisait un tokenizer différent, "idiot" pourrait avoir
        # un indice complètement différent → prédictions incohérentes.
        with open(tokenizer_path, "rb") as f:
            self.tokenizer = pickle.load(f)
        self.thresholds = THRESHOLDS  # seuils de décision par type (modifiables à chaud)
        print("Prêt.")

    def predict(self, text: str) -> dict:
        # Étape 1 : même nettoyage que pendant l'entraînement
        # Critique : si on ne nettoie pas en inférence comme en entraînement,
        # le modèle reçoit des données dans un format qu'il n'a jamais vu.
        cleaned = clean_text(text)

        # Étape 2 : même encodage que pendant l'entraînement
        # [cleaned] → liste car encode() attend une liste de phrases
        encoded = encode(self.tokenizer, [cleaned])  # → (1, 150) tableau numpy

        # Étape 3 : prédiction — le modèle retourne 6 scores entre 0 et 1
        # [0] : on prend la première (et seule) phrase du batch
        scores = self.model.predict(encoded, verbose=0)[0]  # → array de shape (6,)

        results  = {}
        is_toxic = False

        # Étape 4 : appliquer les seuils de décision sur chaque score
        for i, ttype in enumerate(TOXICITY_TYPES):
            score     = float(scores[i])          # score brut entre 0 et 1
            threshold = self.thresholds[ttype]    # seuil spécifique à ce type
            detected  = score >= threshold        # booléen : détecté ou non ?
            if detected:
                is_toxic = True  # au moins un type détecté → la phrase est toxique

            results[ttype] = {
                "label":     TOXICITY_LABELS[ttype],
                "desc":      TOXICITY_DESCRIPTIONS[ttype],
                "score":     round(score * 100, 2),   # converti en pourcentage (0→100%)
                "detected":  detected,
                "threshold": round(threshold * 100),  # seuil aussi en %
            }

        # Score global = le score le plus élevé parmi les 6 types
        # Logique : si un seul type est très élevé, la phrase est globalement toxique
        global_score = float(np.max(scores)) * 100

        return {
            "text":         text,           # phrase originale (avant nettoyage)
            "is_toxic":     is_toxic,       # True si au moins 1 type détecté
            "global_score": round(global_score, 2),
            "types":        results,        # détail des 6 scores
        }


# ══════════════════════════════════════════════════════════════════════════════
# BLOC 12 — FONCTION PRINCIPALE (ORCHESTRATION)
# Pourquoi ce bloc ?
# Orchestre l'exécution complète dans le bon ordre :
# données → tokenisation → modèle → entraînement → évaluation → sauvegarde
# Chaque étape produit des sorties utilisées par l'étape suivante.
# ══════════════════════════════════════════════════════════════════════════════
def main():
    print("=" * 65)
    print("  DÉTECTEUR DE TOXICITÉ MULTI-LABEL")
    print("  Conv1D + BiGRU + Attention + 6 têtes Sigmoid")
    print("=" * 65)

    # ── Étape 1/5 : Chargement des données ────────────────────────────────
    print("\n[1/5] Chargement des données...")
    texts, labels = load_data()
    # texts  : liste de N phrases nettoyées
    # labels : tableau numpy (N, 6) — les "vraies réponses"

    # ── Étape 2/5 : Séparation train / validation ─────────────────────────
    print("\n[2/5] Split train/val...")
    idx   = np.random.permutation(len(texts))  # mélange aléatoire des indices
    split = int(0.85 * len(idx))               # 85% pour entraîner, 15% pour évaluer
    tr, vl = idx[:split], idx[split:]

    train_texts = [texts[i] for i in tr]
    val_texts   = [texts[i] for i in vl]
    y_train     = labels[tr]  # vraies réponses pour l'entraînement
    y_val       = labels[vl]  # vraies réponses pour la validation (mises de côté)
    print(f"  Train : {len(train_texts)} | Val : {len(val_texts)}")

    # ── Étape 3/5 : Tokenisation ──────────────────────────────────────────
    print("\n[3/5] Tokenisation...")
    # IMPORTANT : le tokenizer est entraîné UNIQUEMENT sur train_texts
    # (jamais sur val_texts) pour éviter la fuite de données.
    tokenizer = build_tokenizer(train_texts)
    X_train   = encode(tokenizer, train_texts)  # phrases train → tableaux (N_train, 150)
    X_val     = encode(tokenizer, val_texts)    # phrases val   → tableaux (N_val, 150)
    print(f"  Vocab : {len(tokenizer.word_index)} mots")
    print(f"  X_train : {X_train.shape}")

    # Sauvegarde du tokenizer MAINTENANT (avant entraînement)
    # Il sera rechargé par ToxicityPredictor lors de l'inférence.
    os.makedirs("saved_model", exist_ok=True)  # crée le dossier s'il n'existe pas
    with open(TOKENIZER_PATH, "wb") as f:
        pickle.dump(tokenizer, f)  # sérialisation binaire du dictionnaire

    # ── Étape 4/5 : Construction et entraînement ──────────────────────────
    print("\n[4/5] Construction et entraînement...")
    model = build_model()
    model.summary()  # affiche l'architecture avec le nombre de paramètres
    history = train(model, X_train, y_train, X_val, y_val)
    # history contient les courbes loss/accuracy par epoch → utile pour les graphes

    # ── Étape 5/5 : Évaluation par type de toxicité ───────────────────────
    # On compare ce que le modèle a prédit (preds) vs ce qui était attendu (y_val).
    print("\n[5/5] Évaluation par type...")
    preds = model.predict(X_val, verbose=0)  # → (N_val, 6) scores entre 0 et 1

    metrics_by_type = {}
    for i, ttype in enumerate(TOXICITY_TYPES):
        threshold = THRESHOLDS[ttype]
        pred_bin  = (preds[:, i] >= threshold).astype(int)  # 0 ou 1 prédit
        true_bin  = y_val[:, i].astype(int)                 # 0 ou 1 réel

        # Matrice de confusion simplifiée :
        tp = int(np.sum((pred_bin == 1) & (true_bin == 1)))  # prédit toxique, c'était toxique ✅
        fp = int(np.sum((pred_bin == 1) & (true_bin == 0)))  # prédit toxique, c'était clean  ❌ (faux positif)
        fn = int(np.sum((pred_bin == 0) & (true_bin == 1)))  # prédit clean,   c'était toxique ❌ (faux négatif)

        precision = tp / (tp + fp + 1e-8)  # parmi les détectés, combien étaient vraiment toxiques ?
        recall    = tp / (tp + fn + 1e-8)  # parmi les toxiques réels, combien ont été détectés ?
        f1        = 2 * precision * recall / (precision + recall + 1e-8)
        # F1 = moyenne harmonique precision/recall — équilibre les deux
        # C'est la métrique principale pour les classes déséquilibrées.
        acc = float(np.mean(pred_bin == true_bin))  # % de labels corrects (tous types confondus)

        metrics_by_type[ttype] = {
            "accuracy":  round(acc * 100, 2),
            "precision": round(precision * 100, 2),
            "recall":    round(recall * 100, 2),
            "f1":        round(f1 * 100, 2),
        }
        print(f"  {TOXICITY_LABELS[ttype]:<20} Acc={acc*100:.1f}% F1={f1*100:.1f}%")

    # Sauvegarde du rapport de métriques → exposé par GET /metrics dans l'API
    metrics = {
        "model":          "ToxicityDetector Conv1D+BiGRU+Attention",
        "n_train":        len(X_train),
        "n_val":          len(X_val),
        "vocab_size":     VOCAB_SIZE,
        "max_len":        MAX_LEN,
        "epochs_trained": len(history.history["loss"]),  # epochs réellement effectués
        "toxicity_types": TOXICITY_LABELS,
        "thresholds":     THRESHOLDS,
        "metrics_by_type": metrics_by_type,
    }

    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
        # ensure_ascii=False → garde les accents français dans le fichier

    print("\n✅ Modèle sauvegardé dans saved_model/")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


# ── Point d'entrée ────────────────────────────────────────────────────────────
# Pourquoi cette condition ?
# Si on fait "import model" depuis api.py, main() ne s'exécute PAS.
# Elle n'est exécutée que si on lance directement "python model.py".
if __name__ == "__main__":
    main()
