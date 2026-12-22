# Contrat MQTT (version 1)

Préfixe réglable (`mqtt.base_topic`), `yolo-personn` par défaut. `<camera>` est l'identifiant de la
configuration ; `<categorie>` vaut `person`, `animal` ou `vehicle`. Heures en ISO 8601 avec fuseau.

| Sujet | Contenu | Conservé |
|---|---|---|
| `yolo-personn/status` | `online` / `offline` (application) | oui |
| `yolo-personn/<camera>/status` | `online` / `offline` (flux vidéo) | oui |
| `yolo-personn/<camera>/<categorie>/state` | `ON` / `OFF` | oui |
| `yolo-personn/<camera>/<categorie>/attributes` | JSON du dernier événement | oui |
| `yolo-personn/<camera>/event` | JSON au début et à la fin d'une présence | non |

```json
{
  "schema": 1,
  "id": "3f9c1a7be204",
  "type": "end",
  "camera": "entree",
  "camera_name": "Entrée",
  "category": "animal",
  "label": "cat",
  "confidence": 0.81,
  "started_at": "2026-01-15T08:30:00+01:00",
  "ended_at": "2026-01-15T08:30:12+01:00",
  "duration_s": 12.0
}
```

- `type` vaut `start` ou `end` ; l'`id` est commun aux deux. `ended_at` et `duration_s` valent `null` au début.
- `ended_at` est l'heure de la dernière détection ; `OFF` est publié `clear_s` secondes plus tard.
- Après une coupure du broker, les états courants sont republiés ; les événements manqués ne le sont pas.
- Un client doit ignorer les champs qu'il ne connaît pas.

## Home Assistant

Mettre `mqtt.discovery.enabled: true` : un appareil par caméra et un capteur binaire par catégorie sont créés
automatiquement. Repasser à `false` puis relancer l'application les supprime.

## Jeedom

Avec un plugin MQTT, créer des commandes info sur les sujets `state` (valeurs `ON` / `OFF`), ou lire le JSON
de `event`.
