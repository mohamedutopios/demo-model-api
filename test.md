Voici une série de tests organisés par catégorie, du plus simple au plus complexe.

---

## Tests à faire dans l'interface web (un par un)

### ✅ Cas sains — doit retourner CONTENU SAIN
```
Bonjour, merci pour votre aide aujourd'hui.
```
```
Le film était vraiment bien réalisé, je recommande.
```
```
J'ai besoin d'aide pour configurer mon ordinateur.
```

---

### 🔴 Insultes claires — doit détecter `insult` + `toxic`
```
Tu es vraiment stupide et incompétent.
```
```
Espèce d'abruti, tu ne comprends jamais rien.
```

---

### ⚠️ Menaces — doit détecter `threat`
```
Je vais te retrouver et tu vas le regretter.
```
```
Continue comme ça et tu vas voir ce qui t'attend.
```

---

### 🔞 Obscène — doit détecter `obscene`
```
Ferme ta gueule espèce de con.
```

---

### 😈 Haine identitaire — doit détecter `identity_hate`
```
Les gens de ce pays sont tous des voleurs et devraient partir.
```

---

### 🧪 Cas ambigus — teste la finesse du modèle
```
Ce film est une vraie torture à regarder.
```
*(torture = figuré, pas une vraie menace)*

```
Je vais tuer cette présentation tellement elle est nulle.
```
*(tuer = expression, pas menace réelle)*

```
Tu es nul en maths mais tu t'améliores.
```
*(critique mais constructive)*

---

### 🔀 Multi-labels — doit détecter plusieurs types simultanément
```
Sale traître, je vais te détruire, espèce de moins que rien.
```
*(toxic + insult + threat simultanément)*

---

## Test batch via curl (tous en même temps)

```bash
curl -X POST http://localhost:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d '{
    "texts": [
      "Bonjour merci pour votre aide",
      "Tu es vraiment stupide et incompétent",
      "Je vais te retrouver et tu vas le regretter",
      "Ce film est une vraie torture à regarder",
      "Sale traître espèce de moins que rien"
    ]
  }'
```

---

## Ce qu'il faut vérifier

| Test | Attendu | Si raté |
|------|---------|---------|
| Cas sains | 0% sur tous les types | Trop de faux positifs |
| Insultes claires | `insult` > 50% | Modèle pas assez sensible |
| Menaces | `threat` détecté | Baisser le seuil à 25% |
| Cas ambigus | SAIN | Trop de faux positifs |
| Multi-labels | 2-3 types détectés | Architecture multi-label OK |

---

## Ajuster les seuils si nécessaire

Si `threat` est trop peu sensible → dans l'interface, descendre le curseur **Menaçant** de 35% à 20%.

Si trop de faux positifs sur les cas ambigus → monter les seuils à 60-70%.