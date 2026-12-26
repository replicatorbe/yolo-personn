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
| `yolo-personn/<camera>/plate` | JSON d'une plaque lue | non |
| `yolo-personn/<camera>/spot/<place>` | JSON de l'état d'une place de parking | oui |
| `yolo-personn/alert` | JSON d'une alerte | non |

```json
{
  "schema": 1,
  "id": "3f9c1a7be204",
  "type": "end",
  "camera": "entree",
  "camera_name": "Entrée",
  "category": "animal",
  "label": "animal",
  "confidence": 0.81,
  "started_at": "2026-01-15T08:30:00+01:00",
  "ended_at": "2026-01-15T08:30:12+01:00",
  "duration_s": 12.0
}
```

- `type` vaut `start` ou `end` ; l'`id` est commun aux deux. `ended_at` et `duration_s` valent `null` au début.
- `ended_at` est l'heure de la dernière détection ; `OFF` est publié `clear_s` secondes plus tard.
- Après une coupure du broker, les états courants sont republiés ; les événements manqués ne le sont pas.
- `label` précise un véhicule (`car`, `truck`, `bicycle`…). Pour un animal il vaut toujours `animal` : l'espèce rendue
  par le modèle était trop souvent fausse.
- Un client doit ignorer les champs qu'il ne connaît pas.

## Plaques

```json
{
  "schema": 1,
  "id": "8143b4b68180",
  "camera": "portail",
  "camera_name": "Portail",
  "plate": "1ABC234",
  "complete": true,
  "confidence": 0.95,
  "readings": 5,
  "known": true,
  "name": "Maman",
  "group": "famille",
  "seen_at": "2026-01-15T08:30:00+01:00"
}
```

- Un message par passage : dès que la plaque est sûre, sinon au départ du véhicule.
- `?` remplace un caractère incertain (deux au plus) ; `complete` vaut alors `false`.
- `name` et `group` valent `null` si le véhicule n'est pas enregistré, ou si une lecture partielle peut en
  désigner plusieurs.
- Ne pas ouvrir un portail sur cette seule information : une plaque se copie avec une feuille imprimée.

## Places de parking

```json
{
  "schema": 1,
  "camera": "allee",
  "camera_name": "Allée",
  "spot": "place1",
  "name": "Voiture de Maman",
  "occupied": true,
  "since": "2026-01-15T18:02:10+01:00",
  "vehicle": "Voiture de Maman",
  "usual": true,
  "visitor": null
}
```

- `occupied` dit qu'une voiture est sur la place, sans dire laquelle : un visiteur garé là compte aussi.
- L'identité vient toujours d'une plaque lue. Elle demande `plate` dans la configuration de la place ; sinon `vehicle`,
  `usual` et `visitor` restent `null`.

| Voiture sur la place | `vehicle` | `usual` | `visitor` |
|---|---|---|---|
| l'habituelle | son nom | `true` | `null` |
| une autre | nom enregistré, sinon « Autre véhicule » | `false` | comme `vehicle` |
| non identifiée (plaque illisible, souvent la nuit) | `null` | `null` | `null` |

- Pour savoir si la voiture habituelle est là : `occupied` et `usual` vrais. `null` veut dire « on ne sait pas ».
- Le message est renvoyé si la voiture est identifiée plus tard : plaque lisible au matin, ou lue au départ.
- Home Assistant : le capteur suit la voiture habituelle et passe à « inconnu » si elle n'est pas identifiée.
- `since` vaut `null` si l'arrivée n'a pas été vue. Il est gardé après un arrêt de moins de 15 minutes, comme l'identité.
- Le changement est publié une quinzaine de secondes après le mouvement.
- Ce message est conservé et dit si quelqu'un est chez vous : protéger le broker par un mot de passe.

## Alertes

```json
{
  "schema": 1,
  "rule": "nuit",
  "name": "Personne la nuit",
  "camera": "jardin",
  "camera_name": "Jardin",
  "category": "person",
  "label": "person",
  "confidence": 0.78,
  "event": "3f9c1a7be204",
  "at": "2026-01-15T02:14:09+01:00"
}
```

- `event` est l'`id` de la présence publiée sur `yolo-personn/<camera>/event`.
- Une alerte par présence, et au plus une par règle toutes les `repeat_s` secondes.
- Avec `alert_zone`, seulement si quelqu'un entre dans la zone ; la présence, elle, est publiée dans tous les cas.

## Home Assistant

Mettre `mqtt.discovery.enabled: true` : un appareil par caméra et un capteur binaire par catégorie sont créés
automatiquement, plus un capteur « Plaque » pour les caméras qui les lisent, un capteur
binaire par place de parking et un capteur « Dernière alerte ». Repasser à `false` puis relancer l'application les supprime.

Notification à chaque alerte :

```yaml
automation:
  - alias: Personne la nuit
    triggers:
      - trigger: mqtt
        topic: yolo-personn/alert
    actions:
      - action: notify.notify
        data:
          message: "{{ trigger.payload_json.name }} : {{ trigger.payload_json.camera_name }}"
```

## Jeedom

Avec un plugin MQTT, créer des commandes info sur les sujets `state` (valeurs `ON` / `OFF`), ou lire le JSON
de `event`.

Pour les places et les alertes, créer une commande info sur `yolo-personn/<camera>/spot/<place>` ou
`yolo-personn/alert`, puis un scénario déclenché par sa mise à jour.
