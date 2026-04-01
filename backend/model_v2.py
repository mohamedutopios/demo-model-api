"""
Détecteur de Toxicité Multi-Label — TensorFlow
================================================
Modèle : Embedding → Conv1D → BiGRU → Attention → 6 têtes sigmoid
Dataset : textdetox/multilingual_toxicity_dataset (FR) +
          jigsaw-toxic-comment-classification (EN multi-label)

6 types de toxicité détectés simultanément :
  toxic, severe_toxic, obscene, threat, insult, identity_hate

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
LEXIQUE DES TERMES TECHNIQUES UTILISÉS DANS CE FICHIER
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  MODÈLE         : programme mathématique qui apprend à faire des prédictions
                   à partir d'exemples. Ici il apprend à détecter la toxicité.

  DATASET        : base de données d'exemples déjà annotés par des humains
                   (ex: "cette phrase est toxique"). Sert à entraîner le modèle.

  LABEL          : la "bonne réponse" associée à un exemple du dataset.
                   Ex : la phrase "tu es nul" a le label toxic=1, insult=1.

  ENTRAÎNEMENT   : phase où le modèle compare ses prédictions aux labels réels,
                   mesure ses erreurs, et corrige ses poids. Se répète des milliers
                   de fois jusqu'à ce que les erreurs soient minimales.

  INFÉRENCE      : phase d'utilisation du modèle APRÈS entraînement.
                   On lui soumet une nouvelle phrase et il rend son verdict.
                   Le modèle ne modifie plus ses poids — il prédit seulement.

  POIDS          : les milliers de chiffres internes du réseau qui sont ajustés
                   pendant l'entraînement. C'est "ce que le modèle a appris".

  EPOCH          : un passage complet sur la totalité des données d'entraînement.
                   15 epochs = les données sont vues 15 fois en tout.

  BATCH          : petit groupe de phrases traitées ensemble avant une correction
                   des poids. Plus efficace que traiter phrase par phrase.

  LOSS           : la mesure d'erreur du modèle. Plus elle est basse, meilleur
                   il est. L'entraînement cherche à minimiser cette valeur.

  GRADIENT       : direction mathématique indiquant comment corriger les poids
                   pour réduire la loss. Calculé par rétropropagation.

  RÉTROPROPAGATION : algorithme qui remonte l'erreur de la sortie vers l'entrée
                   pour calculer comment ajuster chaque poids.

  HYPERPARAMÈTRE : réglage choisi AVANT l'entraînement (taille du réseau, learning
                   rate, nb d'epochs…). Différent des poids qui sont appris.

  LEARNING RATE  : amplitude des corrections appliquées aux poids à chaque étape.
                   Trop grand = instable. Trop petit = apprentissage trop lent.

  DROPOUT        : technique qui désactive aléatoirement des neurones pendant
                   l'entraînement. Force le réseau à ne pas mémoriser par cœur.

  SURAPPRENTISSAGE (overfitting) : le modèle mémorise les exemples d'entraînement
                   au lieu de généraliser. Performe bien en train, mal en prod.

  TOKENISATION   : conversion du texte en liste de nombres. Chaque mot du
                   dictionnaire reçoit un identifiant numérique unique.

  TOKEN          : unité de base du texte après tokenisation. Ici = un mot.
                   "idiot" est 1 token, "va te faire" est 3 tokens.

  EMBEDDING      : vecteur de nombres représentant un mot dans un espace
                   mathématique. Les mots de sens proche ont des vecteurs proches.

  VECTEUR        : liste ordonnée de chiffres. Ex: "idiot" → [0.23, -0.87, 0.11, …]
                   avec 128 chiffres. C'est la "coordonnée" du mot dans l'espace.

  SHAPE / DIMENSIONS : taille d'un tableau de données.
                   (batch=32, longueur=150, dims=128) = 32 phrases de 150 mots,
                   chaque mot représenté par 128 chiffres.

  CONV1D         : filtre glissant sur une séquence pour détecter des motifs locaux.
                   Comme un scanner qui cherche des expressions de N mots consécutifs.

  KERNEL         : taille de la fenêtre de scan d'une Conv1D.
                   kernel=3 → on regarde 3 mots à la fois.

  N-GRAMME       : séquence de N mots consécutifs.
                   bi-gramme = 2 mots ("ta gueule"), tri-gramme = 3 mots.

  GRU            : Gated Recurrent Unit. Réseau qui lit une séquence mot par mot
                   en gardant une "mémoire" de ce qu'il a vu avant.

  BiGRU          : GRU Bidirectionnel. Lit la séquence dans les DEUX sens
                   (gauche→droite ET droite→gauche) et combine les résultats.
                   Chaque mot connaît ainsi son contexte avant ET après.

  LSTM           : Long Short-Term Memory. Alternative au GRU avec plus de portes
                   (3 vs 2). Plus lourd, performances similaires sur textes courts.

  ATTENTION      : mécanisme qui attribue un score d'importance à chaque mot.
                   Permet au modèle de "se concentrer" sur les passages toxiques.

  SIGMOID        : fonction mathématique qui transforme n'importe quel nombre
                   en une valeur entre 0 et 1. Utilisée pour les probabilités.
                   Ex: sigmoid(2.3) = 0.91 → "91% de chance que ce soit vrai".

  SOFTMAX        : comme sigmoid mais force tous les scores à sommer à 1.
                   Utilisé quand les catégories s'excluent mutuellement (1 seule
                   bonne réponse). Pas adapté au multi-label.

  MULTI-LABEL    : classification où plusieurs catégories peuvent être vraies
                   simultanément. Une phrase peut être à la fois obscène ET menaçante.

  MULTI-CLASS    : classification où UNE SEULE catégorie est vraie à la fois.
                   Ex: chat / chien / lapin → une seule réponse possible.

  RELU           : Rectified Linear Unit. Activation simple : si x > 0 → x, sinon → 0.
                   Accélère l'apprentissage en éliminant les valeurs négatives.

  BATCH NORM     : BatchNormalization. Normalise les activations d'une couche pour
                   stabiliser l'entraînement. Réduit la sensibilité au learning rate.

  LAYER NORM     : LayerNormalization. Similaire à BatchNorm mais normalise sur
                   les dimensions d'un seul exemple (pas sur le batch entier).

  AUC            : Area Under Curve. Métrique mesurant la qualité du classement
                   indépendamment du seuil. 1.0 = parfait, 0.5 = aléatoire.

  PRÉCISION      : parmi les phrases signalées comme toxiques, combien l'étaient
                   vraiment ? Haute précision = peu de fausses alarmes.

  RAPPEL (recall): parmi les phrases toxiques réelles, combien ont été détectées ?
                   Haut rappel = peu de toxicité manquée.

  F1-SCORE       : moyenne harmonique de précision et rappel. Équilibre les deux.
                   C'est la métrique principale pour les classes déséquilibrées.

  X_train        : tableau numpy des phrases d'entraînement encodées.
                   X = les entrées du modèle (features). "train" = données d'entraînement.

  y_train        : tableau numpy des labels d'entraînement (les bonnes réponses).
                   y = les sorties attendues. "train" = données d'entraînement.

  X_val / y_val  : mêmes structures mais pour la validation. Ces données ne sont
                   JAMAIS utilisées pour corriger les poids — seulement pour mesurer.

  SINGLETON      : patron de conception Python : une classe dont on ne crée
                   qu'une seule instance en mémoire, réutilisée à chaque appel.

  PICKLE         : format de sérialisation Python. Convertit un objet Python
                   en fichier binaire pour le sauvegarder sur disque.

  OOV            : Out-Of-Vocabulary. Mot inconnu, jamais vu pendant l'entraînement.
                   Reçoit un indice spécial au lieu de faire planter le programme.

  PADDING        : ajout de zéros à la fin d'une séquence courte pour atteindre
                   la longueur fixe attendue par le réseau.

  FUITE DE DONNÉES (data leakage) : contamination des données de validation par
                   des informations des données d'entraînement. Fausse l'évaluation.

  CALLBACK       : fonction automatiquement appelée à chaque fin d'epoch pendant
                   l'entraînement pour surveiller et ajuster le processus.

  TP / FP / FN   : True Positive / False Positive / False Negative.
                   TP = prédit toxique, c'était toxique (bonne détection).
                   FP = prédit toxique, c'était clean (fausse alarme).
                   FN = prédit clean, c'était toxique (toxicité manquée).
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

# ══════════════════════════════════════════════════════════════════════════════
# IMPORTS
# ─ numpy      : manipulation de tableaux numériques (X_train, y_train, preds…)
# ─ tensorflow : framework de deep learning qui construit et entraîne le réseau
# ─ keras      : API haut-niveau de TensorFlow — simplifie l'écriture du modèle
# ─ pickle     : sérialisation du tokenizer (objet Python → fichier binaire)
# ─ json       : lecture/écriture des métriques dans un fichier texte structuré
# ─ os         : manipulation du système de fichiers (créer saved_model/)
# ─ re         : expressions régulières pour le nettoyage du texte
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
# BLOC 1 — CONFIGURATION GLOBALE (HYPERPARAMÈTRES)
#
# Hyperparamètre = réglage fixé AVANT l'entraînement, par opposition aux "poids"
# qui sont appris automatiquement. Ce sont les boutons de réglage du modèle.
# Les centraliser ici permet de les modifier sans chercher dans tout le code.
# ══════════════════════════════════════════════════════════════════════════════

# Les 6 types de toxicité à détecter en parallèle (classification multi-label).
# Multi-label = plusieurs types peuvent être vrais simultanément sur une même phrase.
# L'ORDRE EST IMPORTANT : l'indice 0 correspond à la colonne 0 de y_train,
# l'indice 1 à la colonne 1, etc.
TOXICITY_TYPES = [
    "toxic",          # 0 — toxicité générale
    "severe_toxic",   # 1 — toxicité extrême
    "obscene",        # 2 — contenu vulgaire
    "threat",         # 3 — menace ou appel à la violence
    "insult",         # 4 — insulte personnelle directe
    "identity_hate",  # 5 — haine identitaire (origine, genre, religion…)
]

# Libellés français retournés dans la réponse JSON de l'inférence
# Inférence = utilisation du modèle après entraînement pour prédire sur de nouvelles phrases
TOXICITY_LABELS = {
    "toxic":         "Toxique",
    "severe_toxic":  "Très toxique",
    "obscene":       "Obscène",
    "threat":        "Menaçant",
    "insult":        "Insulte",
    "identity_hate": "Haine identitaire",
}

# Descriptions longues incluses dans le JSON de réponse pour l'API
TOXICITY_DESCRIPTIONS = {
    "toxic":         "Commentaire nuisible ou irrespectueux",
    "severe_toxic":  "Contenu extrêmement offensant",
    "obscene":       "Langage vulgaire ou grossier",
    "threat":        "Menace ou appel à la violence",
    "insult":        "Attaque personnelle directe",
    "identity_hate": "Discrimination (origine, genre, religion…)",
}

# ─── Hyperparamètres du réseau de neurones ────────────────────────────────────

VOCAB_SIZE   = 30000
# Taille du vocabulaire (dictionnaire de tokens).
# Token = un mot dans notre cas. On garde les 30 000 mots les plus fréquents.
# Les mots rares (noms propres, fautes d'orthographe) apportent peu d'information
# et gonfleraient inutilement la mémoire du modèle.

MAX_LEN      = 150
# Longueur fixe de chaque séquence (en tokens) après padding/troncature.
# Padding = ajout de zéros pour les phrases courtes.
# Troncature = coupure des phrases trop longues.
# Le réseau de neurones exige des entrées de taille identique (matrices fixes).
# 150 couvre 95%+ des commentaires sans gaspiller de mémoire.

EMBED_DIM    = 128
# Dimension des vecteurs d'embedding.
# Embedding = représentation d'un mot sous forme de vecteur de chiffres.
# Vecteur = liste ordonnée de 128 chiffres. Chaque dimension capture une
# caractéristique sémantique apprise automatiquement (ex: niveau d'agressivité).

CONV_FILTERS = 128
# Nombre de filtres dans chaque couche Conv1D.
# Conv1D = Convolution 1D : fenêtre glissante sur la séquence de tokens.
# Chaque filtre = un "détecteur" d'un motif linguistique particulier.
# 128 filtres = 128 motifs différents détectés en parallèle.

CONV_KERNELS = [2, 3, 4]
# Tailles des fenêtres de scan (kernels) des Conv1D.
# Kernel = taille de la fenêtre. 3 Conv1D en parallèle :
#   kernel=2 → bi-grammes    : "ta gueule", "espèce d'", "va te"
#   kernel=3 → tri-grammes   : "va te faire", "ferme ta gueule"
#   kernel=4 → quad-grammes  : "je vais te retrouver"
# N-gramme = séquence de N mots consécutifs.

GRU_UNITS    = 64
# Nombre d'unités mémoire du GRU (dans UNE direction).
# GRU = Gated Recurrent Unit : réseau récurrent avec mémoire.
# Le BiGRU utilise 2 × 64 = 128 unités au total (une par sens de lecture).
# BiGRU = Bidirectional GRU : lit la phrase gauche→droite ET droite→gauche.

DENSE_UNITS  = 128
# Taille de la couche Dense (entièrement connectée) partagée entre les 6 têtes.
# Dense = chaque neurone de la couche est connecté à tous ceux de la couche précédente.
# "Partagée" = les 6 têtes de sortie utilisent les mêmes 128 neurones comme base.

DROPOUT_RATE = 0.4
# Taux de dropout appliqué avant les couches de décision finale.
# Dropout = désactivation aléatoire de 40% des neurones pendant l'entraînement.
# Technique anti-surapprentissage (overfitting).
# Surapprentissage = mémorisation des exemples au lieu d'apprendre des règles générales.

EPOCHS       = 15
# Nombre maximum de passages complets sur les données d'entraînement.
# Epoch = 1 passage sur la totalité du dataset.
# En pratique, EarlyStopping arrête avant 15 si plus d'amélioration.
# EarlyStopping = callback qui stoppe l'entraînement quand les performances stagnent.

BATCH_SIZE   = 128
# Nombre de phrases traitées ensemble avant une correction des poids.
# Batch = groupe de phrases. On ne corrige pas les poids après chaque phrase
# mais après chaque batch de 128 → plus stable et plus rapide.

N_JIGSAW     = 80000
# Nombre d'exemples Jigsaw chargés. Limité pour rester dans un temps raisonnable.
# Le dataset Jigsaw complet contient ~160 000 exemples.

# ─── Seuils de décision par type ──────────────────────────────────────────────
# Seuil = valeur à partir de laquelle le score sigmoid est interprété comme "détecté".
# sigmoid retourne une valeur entre 0 et 1.
# score >= seuil → detected = True.
#
# Pourquoi des seuils DIFFÉRENTS par type ?
# Chaque type n'a pas le même coût d'erreur :
#   Faux positif (fausse alarme) : on supprime un commentaire innocent → gênant
#   Faux négatif (raté)          : on laisse passer une menace → dangereux
# Pour "threat" on abaisse le seuil à 0.35 : on préfère sur-détecter les menaces.
THRESHOLDS = {
    "toxic":         0.5,   # seuil standard : équilibre fausses alarmes / ratés
    "severe_toxic":  0.4,   # légèrement abaissé : contenu grave, mieux vaut sur-détecter
    "obscene":       0.5,   # standard
    "threat":        0.35,  # très bas : une menace ratée est bien plus grave qu'une fausse alarme
    "insult":        0.5,   # standard
    "identity_hate": 0.4,   # légèrement abaissé : discrimination = priorité modération
}

# ─── Chemins de sauvegarde (fichiers générés après entraînement) ──────────────
MODEL_PATH     = "saved_model/toxicity_model.keras"
# Fichier .keras : poids du réseau + architecture + couche AttentionLayer custom.
# Chargé par ToxicityPredictor lors de l'inférence.

TOKENIZER_PATH = "saved_model/tokenizer.pkl"
# Fichier .pkl (pickle) : dictionnaire {mot: indice} appris sur les données train.
# Indispensable en inférence : sans lui, "idiot" ne sera pas converti au même
# indice qu'en entraînement → prédictions incohérentes.

METRICS_PATH   = "saved_model/metrics.json"
# Fichier .json : rapport d'évaluation (accuracy, F1, precision, recall par type).
# Exposé directement par l'endpoint GET /metrics de l'API FastAPI.


# ══════════════════════════════════════════════════════════════════════════════
# BLOC 2 — NETTOYAGE DU TEXTE
#
# Pourquoi nettoyer AVANT la tokenisation ?
# Sans nettoyage, "IDIOT", "Idiot" et "idiot" seraient 3 tokens différents
# dans le vocabulaire — 3 numéros différents — alors qu'ils ont le même sens.
# Le nettoyage uniformise toutes les phrases pour qu'elles soient comparables.
#
# Cette fonction est appelée 2 fois :
#   1. Pendant l'entraînement (sur toutes les phrases des datasets)
#   2. Pendant l'inférence (sur chaque nouvelle phrase soumise à l'API)
# Les deux DOIVENT être identiques — sinon le modèle reçoit des données
# dans un format différent de celui sur lequel il a été entraîné.
# ══════════════════════════════════════════════════════════════════════════════
def clean_text(text: str) -> str:
    text = str(text).lower()
    # .lower() → "IDIOT!!!" devient "idiot!!!"
    # Uniformise la casse. Sans ça "NULS" et "nuls" seraient 2 tokens différents.

    text = re.sub(r'https?://\S+', ' ', text)
    # re.sub = rechercher/remplacer avec une expression régulière.
    # r'https?://\S+' = tout ce qui ressemble à une URL (http:// ou https://).
    # Remplacé par un espace car les URLs ne portent aucun sens toxique.
    # Ex: "voir https://t.co/xyz pour plus" → "voir  pour plus"

    text = re.sub(r'<[^>]+>', ' ', text)
    # r'<[^>]+>' = balise HTML : tout ce qui est entre < et >.
    # Ex: "<b>tu es nul</b>" → " tu es nul "
    # Les balises HTML sont du bruit — elles n'ont aucune valeur sémantique.

    text = re.sub(r'[^\w\sàâäéèêëîïôùûüç]', ' ', text)
    # [^\w\s…] = tout caractère qui N'EST PAS une lettre, un chiffre, un espace
    # ou un caractère accentué français.
    # Supprime : !, ?, @, #, emojis…
    # Ex: "idiot!!!" → "idiot   " | "c@#$%!" → "c     "

    text = re.sub(r'\s+', ' ', text).strip()
    # r'\s+' = un ou plusieurs espaces consécutifs → remplacés par 1 seul espace.
    # .strip() supprime les espaces en début et fin de chaîne.
    # Ex: "idiot   nul  " → "idiot nul"

    return text


# ══════════════════════════════════════════════════════════════════════════════
# BLOC 3 — CHARGEMENT DES DONNÉES
#
# Dataset = base de données d'exemples annotés par des humains.
# Label   = la "bonne réponse" pour chaque exemple.
#           Ex : "tu es nul" → [toxic=1, insult=1, obscene=0, threat=0, …]
#
# On charge 2 datasets complémentaires :
#   1. textdetox (FR) : commentaires français, mais seulement 1 label binaire
#   2. Jigsaw (EN)    : commentaires anglais, 6 labels directs — la référence
#
# Pourquoi mixer français et anglais ?
# Jigsaw est en anglais. Pour que le modèle comprenne aussi le français,
# on ajoute textdetox. Les deux langues se retrouvent dans le même tokenizer
# et le modèle apprend que "idiot" et "stupid" apparaissent dans des contextes
# similaires → leurs embeddings (vecteurs) convergent naturellement.
# ══════════════════════════════════════════════════════════════════════════════
def load_data():
    from datasets import load_dataset
    # load_dataset = fonction HuggingFace pour télécharger des datasets publics.
    # HuggingFace = plateforme collaborative de partage de modèles et datasets ML.

    all_texts  = []
    # Liste de toutes les phrases nettoyées, toutes sources confondues.
    # Sera convertie en X_train / X_val après tokenisation.

    all_labels = []
    # Liste de listes. Chaque sous-liste = [toxic, severe, obscene, threat, insult, hate]
    # Ex: [[1,0,1,0,1,0], [0,0,0,0,0,0], [1,1,0,1,0,0], …]
    # Sera convertie en y_train / y_val après le split.

    # ── Source 1 : textdetox — commentaires français annotés ──────────────
    print("  Chargement textdetox/multilingual_toxicity_dataset (français)...")
    try:
        ds_fr = load_dataset(
            "textdetox/multilingual_toxicity_dataset",
            split="train",
            # split="train" = on charge la partition d'entraînement du dataset.
            # Les datasets HuggingFace sont souvent divisés en train/test/validation.
        )
        fr_data = [r for r in ds_fr if r.get("lang", "") == "fr"]
        # Filtre pour ne garder que les lignes en français.
        # r.get("lang", "") = valeur de la colonne "lang", ou "" si absente.

        if len(fr_data) == 0:
            fr_data = list(ds_fr)
            # Fallback si le dataset n'a pas de colonne "lang" (structure variable).

        for row in fr_data:
            text  = clean_text(row.get("text", row.get("comment_text", "")))
            label = int(row.get("toxic", row.get("label", 0)))
            # label binaire : 0 = pas toxique, 1 = toxique.
            # int() convertit en entier (les datasets peuvent retourner des booléens).

            if not text:
                continue
                # Ignore les lignes vides après nettoyage.

            labels_row = _expand_binary_label(label)
            # textdetox n'a qu'un seul label binaire.
            # On l'expanse en 6 labels avec des probabilités réalistes.
            # Ex: toxic=1 → [1, severe=0, obscene=1, threat=0, insult=1, hate=0]

            all_texts.append(text)
            all_labels.append(labels_row)

    except Exception as e:
        # Exception = erreur inattendue (réseau coupé, quota HuggingFace dépassé…).
        # On ne plante pas — on continue avec Jigsaw seul.
        print(f"  ⚠ textdetox non disponible ({e}), on continue avec Jigsaw seul")

    # ── Source 2 : Jigsaw — commentaires anglais avec 6 labels directs ────
    # Jigsaw = dataset Google Jigsaw Toxic Comment Classification.
    # Annoté par des humains avec les 6 types exacts — référence mondiale.
    print("  Chargement jigsaw-toxic-comment-classification...")
    try:
        ds_jig = load_dataset(
            "jigsaw-toxic-comment-classification",
            split=f"train[:{N_JIGSAW}]",
            # Syntaxe de slice HuggingFace : charge seulement les N_JIGSAW premiers exemples.
            # train[:80000] = les 80 000 premiers pour rester rapide à entraîner.
        )
        for row in ds_jig:
            text = clean_text(row.get("comment_text", ""))
            if not text:
                continue
            labels_row = [
                # Ici les 6 labels sont déjà disponibles directement — pas d'expansion.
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
        print("  → Génération de données synthétiques de remplacement...")
        all_texts, all_labels = _generate_fallback_data()
        # Fallback = solution de secours si aucune vraie donnée n'est accessible.

    if len(all_texts) == 0:
        print("  → Aucune donnée chargée, génération fallback...")
        all_texts, all_labels = _generate_fallback_data()

    all_labels = np.array(all_labels, dtype=np.float32)
    # np.array = conversion de la liste Python en tableau numpy.
    # Numpy = bibliothèque de calcul numérique. TensorFlow exige ce format.
    # dtype=np.float32 = chiffres décimaux 32 bits (format standard des réseaux de neurones).
    # Shape résultante : (n_exemples, 6)
    # Ex: (82000, 6) = 82 000 phrases, 6 labels chacune.

    print(f"\n  Total : {len(all_texts)} exemples")
    print(f"  Distribution toxique : {all_labels[:, 0].mean()*100:.1f}%")
    # all_labels[:, 0] = toute la colonne 0 (toxic).
    # .mean() = moyenne = proportion de 1 = % de phrases toxiques dans le dataset.
    # Utile pour vérifier que le dataset n'est pas trop déséquilibré.

    return all_texts, all_labels


# ══════════════════════════════════════════════════════════════════════════════
# BLOC 4 — EXPANSION LABEL BINAIRE → 6 COLONNES
#
# Problème : textdetox ne fournit qu'un seul label binaire (0 ou 1).
# Notre modèle attend 6 labels simultanés.
#
# Solution : si toxic=1, on SIMULE les 5 autres labels avec des probabilités
# basées sur les co-occurrences observées dans le dataset Jigsaw.
# Co-occurrence = fréquence à laquelle deux types apparaissent ensemble.
# Ex: dans Jigsaw, 60% des phrases toxiques sont aussi des insultes.
#
# ⚠ Ce n'est pas parfait : on introduit du "bruit" dans les labels français.
# Acceptable car Jigsaw (anglais) fournit les vrais 6 labels.
# ══════════════════════════════════════════════════════════════════════════════
def _expand_binary_label(toxic: int) -> list:
    np.random.seed(None)
    # seed=None = graine aléatoire différente à chaque appel.
    # Graine (seed) = valeur initiale du générateur aléatoire.
    # None = utilise l'horloge système → chaque phrase aura des labels différents.

    if toxic == 0:
        return [0, 0, 0, 0, 0, 0]
        # Phrase non-toxique : tous les 6 labels à 0.

    # Si toxic=1 : on active d'autres types avec des probabilités réalistes
    severe  = int(np.random.random() < 0.15)
    # np.random.random() génère un float entre 0 et 1.
    # < 0.15 = True avec 15% de probabilité → int(True) = 1.
    # 15% : la toxicité "sévère" est relativement rare.

    obscene = int(np.random.random() < 0.50)
    # 50% : la moitié des commentaires toxiques sont aussi vulgaires.

    threat  = int(np.random.random() < 0.10)
    # 10% : les menaces explicites sont peu fréquentes.

    insult  = int(np.random.random() < 0.60)
    # 60% : la majorité des toxicités contiennent une insulte personnelle.

    ident   = int(np.random.random() < 0.15)
    # 15% : la haine identitaire est une catégorie spécifique, moins fréquente.

    return [1, severe, obscene, threat, insult, ident]
    # toxic est toujours 1 ici (condition d'entrée du if).


# ══════════════════════════════════════════════════════════════════════════════
# BLOC 5 — DONNÉES DE SECOURS (FALLBACK SYNTHÉTIQUE)
#
# Fallback = plan B automatique si les vraies données sont inaccessibles.
# Cas typiques : réseau Naval Group sans accès internet, quota HuggingFace
# dépassé, machine hors-ligne.
#
# On génère 10 000 phrases fictives en combinant des phrases prédéfinies.
# Performances attendues : médiocres (données synthétiques ≠ données réelles).
# Utilité : vérifier que l'architecture du réseau compile et s'exécute sans erreur.
# ══════════════════════════════════════════════════════════════════════════════
def _generate_fallback_data(n=10000):
    np.random.seed(42)
    # seed=42 (valeur fixe) → le fallback est REPRODUCTIBLE.
    # Chaque exécution génère exactement les mêmes 10 000 phrases fictives.
    # Important pour déboguer : les résultats sont déterministes.

    texts, labels = [], []
    phrases_toxic = ["va te faire", "espèce d'idiot", "je vais te tuer",
                     "t'es nul", "ferme ta gueule", "imbécile"]
    phrases_clean = ["bonjour", "merci beaucoup", "très bien",
                     "je suis d'accord", "bonne journée", "excellent travail"]

    for i in range(n):
        if np.random.random() < 0.3:
            # 30% toxique : ratio volontairement déséquilibré comme dans la réalité.
            # La plupart des commentaires ne sont pas toxiques (70%).
            text  = np.random.choice(phrases_toxic) + " " + np.random.choice(phrases_toxic)
            # np.random.choice = choisit aléatoirement un élément de la liste.
            # Concatène 2 phrases toxiques pour créer plus de variété.
            label = _expand_binary_label(1)
        else:
            text  = np.random.choice(phrases_clean) + " " + np.random.choice(phrases_clean)
            label = [0, 0, 0, 0, 0, 0]
        texts.append(text)
        labels.append(label)
    return texts, labels


# ══════════════════════════════════════════════════════════════════════════════
# BLOC 6 — CONSTRUCTION DU TOKENIZER (VOCABULAIRE)
#
# Tokenisation = conversion du texte en séquence d'entiers.
# Token = unité de base du texte. Ici un token = un mot.
# Le tokenizer construit un dictionnaire : {mot: indice_unique}
# Ex: {"<OOV>": 1, "tu": 2, "es": 3, "vraiment": 4, "stupide": 5, …}
#
# RÈGLE CRITIQUE : le tokenizer est entraîné UNIQUEMENT sur les données train.
# Jamais sur val. Sinon on a de la "fuite de données" (data leakage) :
# le modèle bénéficierait d'informations sur les données de validation pendant
# son entraînement, ce qui fausserait l'évaluation de ses performances réelles.
# ══════════════════════════════════════════════════════════════════════════════
def build_tokenizer(texts):
    tok = keras.preprocessing.text.Tokenizer(
        num_words=VOCAB_SIZE,
        # num_words = taille max du vocabulaire.
        # Seuls les VOCAB_SIZE (30 000) mots les plus fréquents sont gardés.
        # Les mots moins fréquents sont traités comme OOV (inconnus).
        # Réduire à 30 000 évite que des noms propres rares ou des fautes de frappe
        # gonflent inutilement le dictionnaire.

        oov_token="<OOV>",
        # OOV = Out-Of-Vocabulary = mot inconnu.
        # Reçoit l'indice 1. Tout mot pas dans le vocabulaire → indice 1.
        # Sans ça, un mot inconnu en inférence provoquerait une erreur.

        char_level=False,
        # char_level=False → on travaille au niveau des MOTS (pas des lettres).
        # "idiot" = 1 token (indice 1203).
        # Si True : "i","d","i","o","t" = 5 tokens séparés. Moins efficace ici.
    )
    tok.fit_on_texts(texts)
    # fit_on_texts = parcourt toutes les phrases, compte la fréquence de chaque mot,
    # attribue l'indice 2 au mot le plus fréquent, 3 au suivant, etc.
    # (indice 1 est réservé à <OOV>, indice 0 est réservé au padding)

    return tok


# ══════════════════════════════════════════════════════════════════════════════
# BLOC 7 — ENCODAGE ET ALIGNEMENT À TAILLE FIXE
#
# Après tokenisation, chaque phrase a une longueur différente :
#   "idiot" → [1047]                    (1 token)
#   "tu es vraiment stupide" → [23, 8, 412, 1047]   (4 tokens)
#
# Le réseau de neurones exige des matrices de taille FIXE en entrée.
# On aligne tout à MAX_LEN = 150 tokens avec deux opérations :
#   - Padding   : phrase courte → on ajoute des 0 à la fin
#   - Troncature: phrase longue → on coupe après le 150e mot
# ══════════════════════════════════════════════════════════════════════════════
def encode(tokenizer, texts):
    seqs = tokenizer.texts_to_sequences(texts)
    # texts_to_sequences = applique le dictionnaire à chaque phrase.
    # ["idiot"] → [[1047]]
    # ["tu es vraiment stupide"] → [[23, 8, 412, 1047]]
    # Chaque mot est remplacé par son indice. Mot inconnu → 1 (OOV).

    return keras.preprocessing.sequence.pad_sequences(
        seqs,
        maxlen=MAX_LEN,
        # maxlen = longueur cible (150). Toutes les séquences auront exactement 150 valeurs.

        padding="post",
        # "post" = zéros ajoutés EN FIN de séquence (après le dernier mot).
        # [23, 8, 412, 1047] → [23, 8, 412, 1047, 0, 0, 0, … 0] (150 valeurs)
        # Alternative "pre" : zéros au début. "post" est plus naturel pour l'attention.

        truncating="post"
        # "post" = si la séquence dépasse 150 tokens, on coupe la FIN.
        # On garde le DÉBUT de la phrase qui contient souvent les informations clés.
    ).astype(np.int32)
    # .astype(np.int32) = convertit en entiers 32 bits.
    # C'est le type de données attendu par la couche Embedding de Keras.
    # int32 = entiers entre -2 147 483 648 et +2 147 483 647. Largement suffisant.


# ══════════════════════════════════════════════════════════════════════════════
# BLOC 8 — COUCHE D'ATTENTION PERSONNALISÉE
#
# Attention = mécanisme qui attribue un "score d'importance" à chaque token.
# Dans "tu es vraiment stupide et tu devrais mourir" :
#   "tu", "es", "et" → importance faible (mots grammaticaux neutres)
#   "stupide", "mourir" → importance élevée (porteurs de toxicité)
#
# Résultat : au lieu de traiter les 150 tokens également, on crée un résumé
# pondéré qui met en avant les parties toxiques de la phrase.
# Ce résumé est UN SEUL vecteur de 128 valeurs représentant toute la phrase.
#
# C'est une couche CUSTOM (non incluse dans Keras de base) → on doit la
# redéclarer dans custom_objects lors du chargement du modèle sauvegardé.
# ══════════════════════════════════════════════════════════════════════════════
class AttentionLayer(layers.Layer):
    # layers.Layer = classe de base pour toute couche Keras personnalisée.
    # On hérite de cette classe pour que notre couche s'intègre dans le pipeline.

    def build(self, input_shape):
        # build() = initialise les poids de la couche.
        # Appelé automatiquement lors du premier passage de données.
        # input_shape = dimensions du tenseur entrant : (batch, 150, 128).
        # Tenseur = tableau multidimensionnel de chiffres (généralisation de matrice).

        self.W = self.add_weight(
            name="W",
            shape=(input_shape[-1], 1),
            # input_shape[-1] = 128 (la dernière dimension = dim de l'embedding BiGRU).
            # shape=(128, 1) : matrice de projection qui transforme chaque vecteur de
            # 128 dims en un score scalaire (1 chiffre d'importance).
            initializer="glorot_uniform"
            # glorot_uniform = initialisation de Xavier.
            # Génère des petites valeurs aléatoires bien calibrées pour le démarrage.
            # Évite les problèmes de vanishing/exploding gradients au début.
        )
        self.b = self.add_weight(
            name="b",
            shape=(input_shape[1], 1),
            # input_shape[1] = 150 (longueur de séquence).
            # shape=(150, 1) : un biais par position dans la séquence.
            # Biais = valeur ajoutée au score avant l'activation.
            initializer="zeros"
            # zeros = biais initialement nuls (neutre).
        )
        super().build(input_shape)
        # Appel obligatoire à la classe parente pour finaliser la construction.

    def call(self, x):
        # call() = calcul effectué à chaque passage de données (forward pass).
        # Forward pass = le chemin des données de l'entrée vers la sortie.
        # x shape entrant : (batch, 150, 128)
        # batch = nombre de phrases traitées ensemble.

        e = tf.tanh(tf.matmul(x, self.W) + self.b)
        # tf.matmul = multiplication matricielle.
        # x × W : (batch, 150, 128) × (128, 1) → (batch, 150, 1)
        # = 1 score brut par token.
        # tf.tanh = tangente hyperbolique. Borne le résultat entre -1 et +1.
        # Borne = limite les valeurs pour éviter les explosions numériques.

        a = tf.nn.softmax(e, axis=1)
        # softmax sur axis=1 = normalise les 150 scores pour qu'ils somment à 1.
        # softmax = exponentielle normalisée. Transforme des scores bruts en probabilités.
        # Résultat : chaque token reçoit un poids entre 0 et 1, total = 1.
        # Ex: "stupide"=0.31, "mourir"=0.50, "tu"=0.02, "es"=0.01…

        return tf.reduce_sum(x * a, axis=1)
        # x * a = chaque vecteur de 128 dims multiplié par son poids d'attention.
        # tf.reduce_sum sur axis=1 = somme sur les 150 positions.
        # (batch, 150, 128) → (batch, 128) : 150 vecteurs → 1 vecteur résumé.

    def get_config(self):
        return super().get_config()
        # get_config() = nécessaire pour sauvegarder le modèle avec model.save().
        # Sans ça, Keras ne sait pas comment reconstruire cette couche custom.


# ══════════════════════════════════════════════════════════════════════════════
# BLOC 9 — ARCHITECTURE DU RÉSEAU (build_model)
#
# Architecture = structure du réseau : quelles couches, dans quel ordre, comment connectées.
# Chaque couche a un rôle que les autres ne peuvent pas remplir.
#
# Flux de données :
#   Input (150 entiers)
#     ↓ Embedding        → 150 vecteurs de 128 dims (sens des mots)
#     ↓ Conv1D × 3       → détecte les n-grammes toxiques locaux
#     ↓ Concatenate      → fusionne les 3 échelles (384 canaux)
#     ↓ BiGRU            → comprend le contexte global (gauche ET droite)
#     ↓ Attention        → résume en 1 vecteur pondéré de 128 dims
#     ↓ Dense partagé    → 128 neurones communs aux 6 têtes
#     ↓ 6 × sigmoid      → 6 scores indépendants entre 0 et 1
# ══════════════════════════════════════════════════════════════════════════════
def build_model() -> keras.Model:

    # ── Entrée ────────────────────────────────────────────────────────────
    inputs = keras.Input(shape=(MAX_LEN,), name="input")
    # keras.Input = point d'entrée du modèle. Shape = (150,) sans le batch.
    # Le batch est ajouté automatiquement → shape réelle pendant l'entraînement : (128, 150).

    # ── Couche 1 : Embedding ──────────────────────────────────────────────
    # Embedding = couche qui transforme chaque indice de token en vecteur dense.
    # Dense (en ML) = tous les éléments ont des valeurs (opposé de sparse/creux).
    # Les vecteurs sont APPRIS pendant l'entraînement par rétropropagation.
    # Après entraînement : "idiot" et "stupide" auront des vecteurs similaires
    # car ils apparaissent dans les mêmes contextes toxiques.
    x = layers.Embedding(
        VOCAB_SIZE,         # taille du dictionnaire : 30 000
        EMBED_DIM,          # dimension de chaque vecteur : 128
        mask_zero=False,    # mask_zero=True ignorerait les tokens 0 (padding).
                            # On le laisse à False car nos Conv1D gèrent ça mieux.
        name="embed"
    )(inputs)
    # Input : (batch, 150)       = 150 entiers par phrase
    # Output: (batch, 150, 128)  = 150 vecteurs de 128 dims par phrase

    x = layers.SpatialDropout1D(0.2)(x)
    # SpatialDropout1D = variante du dropout pour les séquences.
    # Dropout classique = désactive des neurones individuels aléatoirement.
    # SpatialDropout1D = désactive des CANAUX entiers (toute une dimension sur les 150 positions).
    # Plus efficace sur les embeddings : force le réseau à ne pas dépendre d'une
    # seule dimension pour reconnaître la toxicité.

    # ── Couche 2 : Conv1D multi-échelle (3 tailles en parallèle) ──────────
    # Conv1D = Convolution 1D. Filtre glissant sur la séquence.
    # Principe : une fenêtre de k tokens glisse sur les 150 positions.
    # À chaque position, elle calcule si un motif toxique est présent.
    # Différent des images (Conv2D) où la fenêtre glisse en 2D (hauteur × largeur).
    # Ici elle glisse en 1D (gauche → droite sur la séquence).
    #
    # Pourquoi 3 kernels EN PARALLÈLE ?
    # Kernel = taille de la fenêtre. Un seul kernel rate des motifs d'autres tailles.
    # Avec 3 en parallèle, on couvre bi-grammes + tri-grammes + quad-grammes.
    # Les 3 résultats sont fusionnés → représentation multi-échelle.
    conv_outputs = []
    for k in CONV_KERNELS:  # k = 2, puis 3, puis 4 — 3 Conv1D indépendantes
        c = layers.Conv1D(
            CONV_FILTERS,       # 128 filtres = 128 détecteurs de motifs différents
            k,                  # taille du kernel (fenêtre de scan)
            activation="relu",
            # relu = Rectified Linear Unit.
            # relu(x) = max(0, x) : garde les valeurs positives, met les négatives à 0.
            # Signal positif = motif détecté. Négatif = motif absent → on met à 0.
            # Introduit la non-linéarité nécessaire pour apprendre des relations complexes.
            padding="same",
            # padding="same" : la sortie a la MÊME longueur que l'entrée (150).
            # Des zéros sont ajoutés aux bords pour que le kernel puisse scanner
            # les premiers et derniers tokens sans sortir du tableau.
            name=f"conv_{k}"
        )(x)
        c = layers.BatchNormalization()(c)
        # BatchNormalization = normalisation par batch.
        # Normalise les activations pour qu'elles aient une moyenne ≈ 0 et écart-type ≈ 1.
        # Batch = groupe de phrases traité ensemble.
        # Avantage : stabilise l'entraînement, permet des learning rates plus élevés,
        # réduit le problème de covariate shift (distribution changeante des activations).
        conv_outputs.append(c)

    x = layers.Concatenate(axis=-1)(conv_outputs)
    # Concatenate = fusionne les 3 tenseurs sur l'axe des canaux (axis=-1 = dernier axe).
    # (batch, 150, 128) × 3 → (batch, 150, 384)
    # Chaque position de la séquence a maintenant 384 features (128 × 3 échelles).

    x = layers.Dropout(0.3)(x)
    # Dropout standard : désactive 30% des 384 features aléatoirement.
    # Régularisation avant le BiGRU.
    # Régularisation = technique pour éviter le surapprentissage.

    # ── Couche 3 : BiGRU ──────────────────────────────────────────────────
    # GRU = Gated Recurrent Unit. Réseau récurrent avec "portes" de contrôle.
    # Récurrent = traite la séquence token par token en maintenant un état interne.
    # Porte (gate) = mécanisme appris qui contrôle ce qu'on garde en mémoire.
    # GRU a 2 portes : reset gate (oubli) et update gate (mise à jour).
    # Vs LSTM qui a 3 portes → GRU plus léger, performances similaires sur textes courts.
    #
    # Bidirectional = encapsule le GRU pour le faire tourner dans les 2 sens.
    # GRU gauche→droite : "tu es vraiment stupide" → voit "tu" avant "stupide"
    # GRU droite→gauche : "stupide vraiment es tu" → voit "mourir" avant "devrais"
    # Les 2 sorties (64 dims chacune) sont concaténées → 128 dims par token.
    # Chaque token connaît ainsi tout son contexte : avant ET après lui.
    x = layers.Bidirectional(
        layers.GRU(
            GRU_UNITS,              # 64 unités de mémoire par direction
            return_sequences=True,  # retourne l'état caché pour CHAQUE position (150 positions).
                                    # return_sequences=False retournerait seulement le dernier.
                                    # True est nécessaire pour passer toutes les positions à Attention.
            name="gru"
        ),
        name="bigru"
    )(x)
    # Input : (batch, 150, 384)     → sortie Conv1D
    # Output: (batch, 150, 128)     → 128 = 64 gauche-droite + 64 droite-gauche

    x = layers.LayerNormalization()(x)
    # LayerNormalization = normalise sur les dimensions d'UN SEUL exemple (pas sur le batch).
    # Différence avec BatchNorm : BatchNorm normalise sur tous les exemples du batch.
    # LayerNorm est préféré après les couches récurrentes (RNN, GRU, LSTM).
    # Stabilise les activations et accélère la convergence.

    # ── Couche 4 : Attention ──────────────────────────────────────────────
    # Applique la couche custom définie dans BLOC 8.
    # Réduit les 150 vecteurs en UN SEUL vecteur résumé de 128 dims.
    x = AttentionLayer(name="attention")(x)
    # Input : (batch, 150, 128)   → 150 vecteurs avec contexte BiGRU
    # Output: (batch, 128)        → 1 vecteur résumé pondéré par importance

    x = layers.Dropout(DROPOUT_RATE)(x)
    # DROPOUT_RATE = 0.4 → fort dropout (40%) juste avant la décision finale.
    # À cette étape critique, on force le modèle à ne pas s'appuyer sur
    # un seul chemin d'activation pour rendre son verdict.

    # ── Couche 5 : Dense partagé ──────────────────────────────────────────
    # Dense = couche entièrement connectée. Chaque neurone est connecté à tous
    # les 128 inputs. Apprend des combinaisons non-linéaires de features.
    # "Partagé" = les 6 têtes de sortie utilisent TOUTES cette même couche.
    # Bénéfice : apprentissage mutualisé. Si le réseau apprend que "menacer"
    # est lié à "threat", ce savoir profite aussi aux têtes "toxic" et "insult".
    shared = layers.Dense(DENSE_UNITS, activation="relu", name="shared")(x)
    shared = layers.LayerNormalization()(shared)
    shared = layers.Dropout(0.3)(shared)

    # ── Couche 6 : 6 têtes Sigmoid (sorties multi-label) ──────────────────
    # Sigmoid = fonction qui mappe n'importe quel nombre réel vers ]0, 1[.
    # sigmoid(x) = 1 / (1 + e^(-x))
    # sigmoid(0)   = 0.50 → incertitude totale
    # sigmoid(3)   = 0.95 → très probablement détecté
    # sigmoid(-3)  = 0.05 → très probablement absent
    #
    # Pourquoi PAS Softmax ?
    # Softmax : tous les scores somment à 1.
    #   → Si "insult" monte à 90%, les autres descendent automatiquement.
    #   → Suppose une seule catégorie possible (multi-class).
    # Sigmoid : chaque score est INDÉPENDANT.
    #   → "insult=0.92, obscene=0.87, toxic=0.95" est parfaitement valide.
    #   → Permet la classification multi-label (plusieurs vrais simultanément).
    outputs = []
    for ttype in TOXICITY_TYPES:
        head = layers.Dense(32, activation="relu", name=f"head_{ttype}")(shared)
        # 32 neurones intermédiaires spécifiques à ce type.
        # Permet à chaque tête de se spécialiser sur ses propres patterns.
        # Ex: la tête "threat" peut se spécialiser sur les tournures menaçantes.

        out = layers.Dense(1, activation="sigmoid", name=f"out_{ttype}")(head)
        # 1 neurone sigmoid = 1 score entre 0 et 1 pour ce type.
        outputs.append(out)

    output = layers.Concatenate(name="output")(outputs)
    # Fusionne les 6 scalaires en un vecteur (batch, 6).
    # Ex: [0.91, 0.44, 0.21, 0.68, 0.79, 0.04]
    #      toxic  sev  obs  threat insult hate

    return keras.Model(inputs=inputs, outputs=output, name="ToxicityDetector")
    # keras.Model = objet final qui encapsule toute l'architecture.
    # inputs/outputs = connexions d'entrée et de sortie du graphe de calcul.


# ══════════════════════════════════════════════════════════════════════════════
# BLOC 10 — ENTRAÎNEMENT
#
# C'est ici que le modèle "apprend" concrètement.
# model.fit() exécute en boucle pour chaque batch :
#   1. Forward pass  : données → prédictions (les scores sigmoid)
#   2. Loss          : mesure l'écart entre prédictions et labels réels (y_train)
#   3. Backward pass : rétropropagation du gradient de la loss
#   4. Optimizer     : corrige tous les poids selon le gradient calculé
#
# Ce cycle répété sur 80 000 exemples × 15 epochs = 9 375 corrections minimum.
# C'est pour ça qu'"idiot" et "stupide" finissent proches dans l'espace vectoriel.
# ══════════════════════════════════════════════════════════════════════════════
def train(model, X_train, y_train, X_val, y_val):
    # X_train : tableau numpy (N_train, 150) — phrases d'entraînement encodées.
    #           X = convention : les ENTRÉES du modèle (features).
    # y_train : tableau numpy (N_train, 6)  — les vraies réponses pour le train.
    #           y = convention : les SORTIES attendues (labels, targets).
    # X_val   : tableau numpy (N_val, 150)  — phrases de validation encodées.
    # y_val   : tableau numpy (N_val, 6)    — labels de validation (jamais utilisés
    #           pour corriger les poids — seulement pour mesurer les performances).

    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        # Optimizer = algorithme qui calcule comment corriger les poids après chaque batch.
        # Adam = Adaptive Moment Estimation. Variant populaire de la descente de gradient.
        # Descente de gradient = méthode d'optimisation qui suit la pente de la loss.
        # Adam ajuste automatiquement le learning rate pour chaque paramètre séparément.
        # 1e-3 = 0.001 = learning rate initial. La taille d'un "pas" dans la correction.
        # Trop grand → le modèle oscille et ne converge pas.
        # Trop petit → apprentissage très lent.

        loss="binary_crossentropy",
        # Loss = fonction d'erreur. Mesure à quel point les prédictions s'écartent des labels.
        # binary_crossentropy = loss standard pour la classification binaire.
        # Formule : -[y·log(p) + (1-y)·log(1-p)]
        # y = label réel (0 ou 1), p = prédiction sigmoid (0→1).
        # Si y=1 et p=0.91 → faible loss (bonne prédiction).
        # Si y=1 et p=0.12 → forte loss (mauvaise prédiction).
        # Pourquoi "binary" et pas "categorical" ?
        # Chaque tête est une décision binaire indépendante (toxic ou pas).
        # Categorical serait pour un choix parmi N catégories mutuellement exclusives.

        metrics=["binary_accuracy", tf.keras.metrics.AUC(name="auc")],
        # Métriques = indicateurs calculés et affichés à chaque epoch (ne modifient pas les poids).
        # binary_accuracy = % de labels (0 ou 1) correctement prédits après seuil.
        # AUC (Area Under ROC Curve) = mesure la capacité de discrimination du modèle.
        # Indépendant du seuil choisi. 1.0 = parfait. 0.5 = aléatoire (comme pile/face).
        # On surveille val_auc (sur validation) pour EarlyStopping.
    )

    callbacks = [
        # Callback = fonction automatiquement appelée à la fin de chaque epoch.
        # Elle peut modifier l'entraînement (arrêter, ajuster le learning rate, sauvegarder).

        keras.callbacks.EarlyStopping(
            # EarlyStopping = surveille une métrique et arrête si elle ne s'améliore plus.
            # Évite le surapprentissage : au-delà d'un certain point, le modèle mémorise
            # les données train au lieu de généraliser → la val_loss remonte.
            monitor="val_auc",          # surveille l'AUC sur les données de validation
            patience=4,                 # attend 4 epochs sans amélioration avant d'arrêter
            restore_best_weights=True,  # restaure les poids du MEILLEUR epoch (pas le dernier)
            mode="max",                 # "max" car on veut maximiser l'AUC (≠ loss qu'on minimise)
            verbose=1                   # affiche un message quand il s'arrête
        ),

        keras.callbacks.ReduceLROnPlateau(
            # ReduceLROnPlateau = réduit le learning rate quand les performances stagnent.
            # Analogie : on fait des grands pas pour avancer vite, puis des petits pas
            # pour s'ajuster précisément quand on approche de la cible.
            monitor="val_loss",  # surveille la loss de validation
            factor=0.5,          # multiplie le learning rate par 0.5 (divise par 2)
            patience=2,          # attend 2 epochs de stagnation avant de réduire
            min_lr=1e-6,         # learning rate minimum : on ne descend pas en dessous
            verbose=1
        ),

        keras.callbacks.ModelCheckpoint(
            # ModelCheckpoint = sauvegarde le modèle sur le disque à chaque amélioration.
            # Ainsi, si l'ordinateur plante ou si EarlyStopping intervient, on a
            # toujours le meilleur état du modèle sauvegardé.
            MODEL_PATH,          # chemin : "saved_model/toxicity_model.keras"
            save_best_only=True, # sauvegarde SEULEMENT si val_auc s'améliore
            monitor="val_auc",
            mode="max",
            verbose=1
        ),
    ]

    return model.fit(
        X_train, y_train,
        # X_train = entrées  : les phrases encodées (tableaux de 150 entiers)
        # y_train = sorties  : les labels attendus (tableaux de 6 floats : 0.0 ou 1.0)

        validation_data=(X_val, y_val),
        # Données de validation évaluées à la fin de chaque epoch.
        # Le modèle ne se corrige PAS avec ces données.
        # Elles servent uniquement à mesurer la performance réelle (hors entraînement).

        epochs=EPOCHS,          # maximum 15 epochs (EarlyStopping peut arrêter avant)
        batch_size=BATCH_SIZE,  # 128 phrases par batch avant correction des poids
        callbacks=callbacks,    # les 3 callbacks de surveillance
        verbose=1,              # affichage terminal : barre de progression + métriques
    )
    # Retourne l'objet history contenant les courbes loss/accuracy par epoch.
    # history.history["loss"] = liste des loss d'entraînement epoch par epoch.
    # history.history["val_auc"] = liste des AUC de validation epoch par epoch.


# ══════════════════════════════════════════════════════════════════════════════
# BLOC 11 — PRÉDICTION EN PRODUCTION (INFÉRENCE)
#
# Inférence = utilisation du modèle APRÈS entraînement sur de nouvelles phrases.
# Le modèle ne modifie plus ses poids — il prédit seulement.
#
# Pattern Singleton = on crée UNE SEULE instance de ToxicityPredictor en mémoire
# au premier appel, puis on la réutilise pour toutes les requêtes suivantes.
# Chargement du modèle Keras = 3-10 secondes. Le singleton évite de le recharger
# à chaque requête HTTP → performances bien meilleures en production.
# ══════════════════════════════════════════════════════════════════════════════
class ToxicityPredictor:
    def __init__(self, model_path=MODEL_PATH, tokenizer_path=TOKENIZER_PATH):
        print("Chargement du modèle de toxicité...")
        self.model = keras.models.load_model(
            model_path,
            custom_objects={"AttentionLayer": AttentionLayer}
            # custom_objects = dictionnaire des classes customs utilisées dans le modèle.
            # Keras sait reconstruire ses couches natives (Dense, GRU, Conv1D…).
            # Mais AttentionLayer est une classe qu'on a écrite nous-mêmes.
            # On doit indiquer à Keras comment la retrouver pour la reconstruire.
            # Sans ça : erreur "Unknown layer: AttentionLayer".
        )
        with open(tokenizer_path, "rb") as f:
            self.tokenizer = pickle.load(f)
        # pickle.load = désérialisation binaire. Recrée l'objet Python depuis le fichier .pkl.
        # Sérialisation = conversion objet Python → fichier binaire.
        # Désérialisation = opération inverse.
        # CRITIQUE : doit être LE MÊME tokenizer que celui utilisé en entraînement.
        # Si on reconstruisait un nouveau tokenizer, les indices seraient différents :
        # "idiot" = 1047 en train, peut-être 2891 avec un nouveau tokenizer.
        # Le modèle recevrait des données incohérentes → prédictions aléatoires.

        self.thresholds = THRESHOLDS
        # Les seuils de décision (par type) peuvent être modifiés à chaud
        # via l'endpoint /predict avec threshold_override sans redémarrer le serveur.
        print("Prêt.")

    def predict(self, text: str) -> dict:
        # Étape 1 : nettoyage — MÊME traitement qu'en entraînement
        # Si on ne nettoie pas ici, "IDIOT" devient le token <OOV> car le tokenizer
        # a appris "idiot" (minuscule) mais pas "IDIOT" (majuscule).
        cleaned = clean_text(text)

        # Étape 2 : encodage — MÊME tokenizer qu'en entraînement
        # [cleaned] = liste d'une phrase (encode() attend une liste).
        encoded = encode(self.tokenizer, [cleaned])
        # encoded shape : (1, 150)
        # 1 = une seule phrase, 150 = MAX_LEN tokens.

        # Étape 3 : forward pass (prédiction)
        # Le modèle reçoit le tableau de 150 entiers et retourne 6 scores sigmoid.
        scores = self.model.predict(encoded, verbose=0)[0]
        # .predict() = inférence : pas de rétropropagation, pas de modification des poids.
        # Retourne un tableau numpy de shape (1, 6).
        # [0] = on sélectionne la première (et seule) phrase du batch.
        # scores shape finale : (6,) = 6 valeurs entre 0 et 1.

        results  = {}
        is_toxic = False

        # Étape 4 : application des seuils par type
        for i, ttype in enumerate(TOXICITY_TYPES):
            score     = float(scores[i])
            # float() = conversion numpy float32 → float Python standard.
            # Nécessaire pour la sérialisation JSON (numpy float32 n'est pas sérialisable).

            threshold = self.thresholds[ttype]
            # Seuil spécifique à ce type. Ex: 0.35 pour "threat", 0.5 pour "toxic".

            detected  = score >= threshold
            # Comparaison booléenne. True = détecté, False = absent.
            # score=0.68 vs threshold=0.35 → detected=True (pour "threat").
            # score=0.68 vs threshold=0.5  → detected=True (pour "toxic").
            # score=0.42 vs threshold=0.5  → detected=False.

            if detected:
                is_toxic = True
                # is_toxic = True dès qu'AU MOINS UN type est détecté.
                # Une phrase peut être propre pour 5 types mais toxique sur 1 → is_toxic=True.

            results[ttype] = {
                "label":     TOXICITY_LABELS[ttype],
                "desc":      TOXICITY_DESCRIPTIONS[ttype],
                "score":     round(score * 100, 2),   # 0.91 → 91.0 (en %)
                "detected":  detected,
                "threshold": round(threshold * 100),  # 0.35 → 35 (en %)
            }

        global_score = float(np.max(scores)) * 100
        # np.max = maximum des 6 scores.
        # Score global = le score le plus élevé parmi les 6 types.
        # Logique : si un seul type atteint un score élevé, la phrase est globalement toxique.

        return {
            "text":         text,           # phrase originale (avant clean_text)
            "is_toxic":     is_toxic,       # True si au moins 1 type dépasse son seuil
            "global_score": round(global_score, 2),
            "types":        results,        # dictionnaire détaillé des 6 types
        }


# ══════════════════════════════════════════════════════════════════════════════
# BLOC 12 — ORCHESTRATION PRINCIPALE (main)
#
# Orchestre les 5 étapes dans le bon ordre de dépendance :
#   Données → Split → Tokenisation → Modèle/Entraînement → Évaluation/Sauvegarde
#
# Chaque étape produit des variables utilisées par la suivante.
# C'est le script à lancer une fois pour entraîner : python model.py
# Après, l'API (api.py) charge les fichiers produits ici.
# ══════════════════════════════════════════════════════════════════════════════
def main():
    print("=" * 65)
    print("  DÉTECTEUR DE TOXICITÉ MULTI-LABEL")
    print("  Conv1D + BiGRU + Attention + 6 têtes Sigmoid")
    print("=" * 65)

    # ── Étape 1/5 : Chargement des données ────────────────────────────────
    print("\n[1/5] Chargement des données...")
    texts, labels = load_data()
    # texts  : liste Python de N chaînes de caractères (phrases nettoyées)
    # labels : tableau numpy (N, 6) — les labels annotés par des humains.
    #          N = total d'exemples (≈ 82 000 si les deux datasets sont chargés).

    # ── Étape 2/5 : Séparation train / validation ─────────────────────────
    # Split = division du dataset en deux parties indépendantes.
    # Pourquoi séparer ? Si on entraîne ET évalue sur les mêmes données,
    # on mesure si le modèle a mémorisé (surapprentissage), pas s'il généralise.
    print("\n[2/5] Split train/val...")
    idx   = np.random.permutation(len(texts))
    # np.random.permutation = génère les indices mélangés aléatoirement.
    # Ex: [0,1,2,…,81999] → [42311, 7, 80001, …, 15632] (ordre aléatoire)
    # Mélanger garantit que les deux parties ont la même distribution de classes.

    split = int(0.85 * len(idx))  # 85% des indices pour l'entraînement
    tr, vl = idx[:split], idx[split:]
    # tr = indices d'entraînement (85%)
    # vl = indices de validation (15%)

    train_texts = [texts[i] for i in tr]
    val_texts   = [texts[i] for i in vl]
    y_train     = labels[tr]
    # y_train = tableau numpy (N_train, 6) des labels d'entraînement.
    # y = convention ML pour les sorties/labels attendus.
    # Ces labels sont comparés aux prédictions du modèle pour calculer la loss.

    y_val       = labels[vl]
    # y_val = tableau numpy (N_val, 6) des labels de validation.
    # Ces labels ne sont JAMAIS utilisés pour corriger les poids pendant fit().
    # Servent uniquement à mesurer val_loss et val_auc après chaque epoch.
    # Et en étape 5 pour calculer les métriques finales (precision, recall, F1).
    print(f"  Train : {len(train_texts)} | Val : {len(val_texts)}")

    # ── Étape 3/5 : Tokenisation ──────────────────────────────────────────
    print("\n[3/5] Tokenisation...")
    tokenizer = build_tokenizer(train_texts)
    # Construit le dictionnaire mots→indices sur les données TRAIN uniquement.
    # Si on incluait val_texts ici : fuite de données (data leakage).
    # Les mots présents seulement en validation seraient connus du tokenizer
    # avant l'évaluation → biais dans la mesure des performances.

    X_train = encode(tokenizer, train_texts)
    # X_train : tableau numpy (N_train, 150)
    # X = convention ML pour les entrées/features.
    # Majuscule : convention pour les matrices (plusieurs exemples).
    # Chaque ligne = 1 phrase encodée sur 150 positions.

    X_val   = encode(tokenizer, val_texts)
    # X_val : tableau numpy (N_val, 150)
    # Utilise le MÊME tokenizer que X_train.
    # Les mots inconnus (présents en val mais pas en train) → indice 1 (OOV).

    print(f"  Vocab : {len(tokenizer.word_index)} mots")
    print(f"  X_train : {X_train.shape}")

    os.makedirs("saved_model", exist_ok=True)
    # os.makedirs = crée le dossier et tous ses parents si nécessaire.
    # exist_ok=True = ne plante pas si le dossier existe déjà.

    with open(TOKENIZER_PATH, "wb") as f:
        pickle.dump(tokenizer, f)
    # Sérialise le tokenizer en binaire sur le disque.
    # pickle.dump = écrit l'objet Python dans le fichier binaire ouvert en "wb" (write binary).
    # Sauvegardé MAINTENANT avant l'entraînement car il ne change plus après.
    # Sera rechargé tel quel par ToxicityPredictor pour l'inférence.

    # ── Étape 4/5 : Construction et entraînement ──────────────────────────
    print("\n[4/5] Construction et entraînement...")
    model = build_model()
    model.summary()
    # model.summary() = affiche l'architecture dans le terminal :
    # nom de chaque couche, shape de sortie, nombre de paramètres (poids).
    # Exemple : la couche Embedding a 30000 × 128 = 3 840 000 paramètres.
    # Paramètre = un seul poids. Le modèle total en a plusieurs millions.

    history = train(model, X_train, y_train, X_val, y_val)
    # history.history = dictionnaire des métriques par epoch.
    # history.history["loss"]    = [0.43, 0.31, 0.24, …]  (décroissant = bon signe)
    # history.history["val_auc"] = [0.87, 0.91, 0.93, …]  (croissant = bon signe)

    # ── Étape 5/5 : Évaluation par type ───────────────────────────────────
    # On compare les prédictions finales aux labels réels sur les données val.
    # Évaluation sur VAL (jamais vue pendant l'entraînement) = mesure objective.
    print("\n[5/5] Évaluation par type...")
    preds = model.predict(X_val, verbose=0)
    # preds : tableau numpy (N_val, 6) de scores sigmoid entre 0 et 1.
    # Ex: preds[0] = [0.91, 0.44, 0.21, 0.68, 0.79, 0.04]
    #                 toxic  sev  obs  threat insult hate

    metrics_by_type = {}
    for i, ttype in enumerate(TOXICITY_TYPES):
        threshold = THRESHOLDS[ttype]
        pred_bin  = (preds[:, i] >= threshold).astype(int)
        # preds[:, i] = colonne i de preds = tous les scores pour ce type.
        # >= threshold = comparaison vectorielle → tableau de booléens.
        # .astype(int) = True/False → 1/0.
        # pred_bin = ce que le modèle a PRÉDIT (0 ou 1 après seuil).

        true_bin  = y_val[:, i].astype(int)
        # y_val[:, i] = colonne i de y_val = tous les vrais labels pour ce type.
        # true_bin = ce qui ÉTAIT ATTENDU (0 ou 1 d'après le dataset).

        # Matrice de confusion simplifiée (2×2) :
        # tp = True Positive  : prédit 1, vrai label 1 → bonne détection ✅
        # fp = False Positive : prédit 1, vrai label 0 → fausse alarme ❌
        # fn = False Negative : prédit 0, vrai label 1 → toxicité manquée ❌
        # (tn = True Negative non calculé ici mais = prédit 0, vrai label 0 ✅)
        tp = int(np.sum((pred_bin == 1) & (true_bin == 1)))
        fp = int(np.sum((pred_bin == 1) & (true_bin == 0)))
        fn = int(np.sum((pred_bin == 0) & (true_bin == 1)))

        precision = tp / (tp + fp + 1e-8)
        # Précision = parmi les phrases signalées comme toxiques (tp + fp),
        # quelle proportion l'étaient vraiment (tp) ?
        # Haute précision = peu de fausses alarmes.
        # 1e-8 = epsilon, très petit nombre pour éviter la division par zéro.

        recall = tp / (tp + fn + 1e-8)
        # Rappel (recall) = parmi les vraies phrases toxiques (tp + fn),
        # quelle proportion a été détectée (tp) ?
        # Haut rappel = peu de toxicité manquée.

        f1 = 2 * precision * recall / (precision + recall + 1e-8)
        # F1-score = moyenne harmonique de précision et rappel.
        # Équilibre les deux. Si l'un est très faible, F1 est faible aussi.
        # C'est la métrique principale pour les classes déséquilibrées
        # (il y a bien plus de phrases non-toxiques que toxiques dans le dataset).

        acc = float(np.mean(pred_bin == true_bin))
        # Accuracy = % de labels correctement prédits (vrais positifs + vrais négatifs).
        # np.mean(booléens) = proportion de True = accuracy.

        metrics_by_type[ttype] = {
            "accuracy":  round(acc * 100, 2),
            "precision": round(precision * 100, 2),
            "recall":    round(recall * 100, 2),
            "f1":        round(f1 * 100, 2),
        }
        print(f"  {TOXICITY_LABELS[ttype]:<20} Acc={acc*100:.1f}% F1={f1*100:.1f}%")

    # Sauvegarde du rapport complet dans metrics.json
    # Ce fichier sera retourné tel quel par GET /metrics dans l'API FastAPI.
    metrics = {
        "model":          "ToxicityDetector Conv1D+BiGRU+Attention",
        "n_train":        len(X_train),
        "n_val":          len(X_val),
        "vocab_size":     VOCAB_SIZE,
        "max_len":        MAX_LEN,
        "epochs_trained": len(history.history["loss"]),
        # len(history.history["loss"]) = nombre d'epochs réellement effectués.
        # Peut être < EPOCHS si EarlyStopping a arrêté l'entraînement tôt.
        "toxicity_types": TOXICITY_LABELS,
        "thresholds":     THRESHOLDS,
        "metrics_by_type": metrics_by_type,
    }

    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    # json.dump = sérialisation en JSON (format texte lisible).
    # indent=2 = indentation de 2 espaces pour la lisibilité.
    # ensure_ascii=False = conserve les accents français (é, è, à…) dans le fichier.
    # Sans ça, "Très toxique" deviendrait "\u00e8s toxique" dans le JSON.

    print("\n✅ Modèle sauvegardé dans saved_model/")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


# ── Point d'entrée du script ──────────────────────────────────────────────────
# __name__ == "__main__" = condition qui vaut True SEULEMENT quand ce fichier
# est exécuté directement : "python model.py"
# Vaut False si ce fichier est importé depuis un autre : "from model import ToxicityPredictor"
# Pourquoi c'est important ? api.py fait "from model import ToxicityPredictor".
# Sans cette condition, main() s'exécuterait AUSSI lors de l'import →
# le serveur FastAPI lancerait un entraînement complet au démarrage. Catastrophique.
if __name__ == "__main__":
    main()
