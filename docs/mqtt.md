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
| `yolo-personn/alert/photo` | image JPEG de l'alerte, si `mqtt.alert_photo` | non |
| `yolo-personn/house/person` | JSON : où des personnes sont vues | oui |
| `yolo-personn/house/car/<place>` | JSON : voiture habituelle présente ou non | oui |
| `yolo-personn/house/object/<objet>` | JSON : objet suivi (remorque…) à sa place ou non | oui |
| `yolo-personn/house/traffic` | JSON d'un véhicule qui passe dans la rue | non |
| `yolo-personn/house/traffic_today` | JSON : montées et descentes du jour | oui |
| `yolo-personn/house/surveillance` | JSON : toutes les caméras répondent-elles | oui |
| `yolo-personn/house/entrance` | JSON : une voiture entre ou sort par le portail | non |
| `yolo-personn/house/movement` | JSON d'une arrivée ou d'un départ de véhicule | non |
| `yolo-personn/house/gate` | JSON : quelqu'un attend au portail | non |
| `yolo-personn/house/gate_vehicle` | JSON : véhicule garé devant le portail ou non | oui, sans la plaque |
| `yolo-personn/house/gate_vehicle/photo` | image JPEG de ce véhicule, si `mqtt.alert_photo` | non |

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
  "place": "property",
  "started_at": "2026-01-15T08:30:00+01:00",
  "ended_at": "2026-01-15T08:30:12+01:00",
  "duration_s": 12.0
}
```

- `place` est le lieu le plus proche de la maison atteint : `property`, `gate` (devant le portail) ou `street`. Une entrée est
  publiée aussitôt dans `attributes` ; `event` la donne à la fin.
- `type` vaut `start` ou `end` ; l'`id` est commun aux deux. `ended_at` et `duration_s` valent `null` au début.
- `ended_at` est l'heure de la dernière détection ; `OFF` est publié `clear_s` secondes plus tard.
- Après une coupure du broker, les états courants sont republiés ; les événements manqués ne le sont pas.
  Une alerte partie juste au moment de la coupure peut arriver en retard : `at` donne son heure.
- `label` précise un véhicule (`car`, `truck`, `bicycle`…). Pour un animal il vaut toujours `animal` : l'espèce rendue
  par le modèle était trop souvent fausse.
- Un client doit ignorer les champs qu'il ne connaît pas.

## La maison

Un seul sujet par question, toutes caméras réunies.

`house/person`, quelqu'un est-il chez moi :

```json
{"schema": 1, "property": true, "gate": false, "street": true, "place": "property", "cameras": ["jardin"], "complete": true}
```

- `property`, `gate` et `street` disent où des personnes sont vues en ce moment ; `cameras` lesquelles les voient au plus près.
- `complete` vaut `false` si une caméra ne répond pas : « personne » n'est alors pas certain. `house/surveillance` les nomme.
- L'application ne sait pas qui est la personne : un habitant compte comme un inconnu.

`house/car/<place>`, ma voiture est-elle là, pour chaque place qui a une `plate` :

```json
{"schema": 1, "name": "Voiture de Maman", "state": "home", "since": "2026-01-15T18:02:10+01:00"}
```

- `home` : identifiée sur sa place. `away` : place vide, ou prise par un autre véhicule. `unknown` : une voiture est là, mais
  sa plaque n'a pas été lue.

`house/object/<objet>`, un objet suivi comme une remorque est-il à sa place :

```json
{"schema": 1, "name": "Remorque", "state": "home", "since": null}
```

- `home` ou `away`. Dans le doute (nuit noire, objectif bouché, quelqu'un devant), l'état précédent est gardé.
- `since` vaut `null` tant qu'aucun changement n'a été vu.

`house/movement`, une fois par arrivée ou départ sur une place :

```json
{
  "schema": 1,
  "event_type": "arrival",
  "spot": "place1",
  "vehicle": "Voiture de Maman",
  "group": "famille",
  "known": true,
  "usual": true,
  "at": "2026-01-15T18:02:10+01:00"
}
```

- `event_type` vaut `arrival` ou `departure`. `vehicle` vaut `null` si le véhicule n'est pas identifié à cet instant.

`house/entrance`, dès qu'une voiture franchit le portail, avant de savoir laquelle et sans attendre qu'elle soit garée :

```json
{"schema": 1, "event_type": "enter", "camera": "portail", "at": "2026-01-15T18:01:58+01:00"}
```

- `event_type` vaut `enter` ou `leave`. L'identité vient ensuite, avec `house/movement` et `house/car/<place>`.

`house/traffic`, une fois par véhicule qui passe dans la rue, juste après son passage :

```json
{
  "schema": 1,
  "event_type": "up",
  "type": "suv",
  "color": "red",
  "text": "SUV rouge qui monte",
  "camera": "portail",
  "at": "2026-01-15T14:32:07+01:00"
}
```

- `event_type` est le sens : `up` (monte) ou `down` (descend). Un véhicule qui entre chez vous ou en sort n'est pas compté.
- `type` : `car`, `suv`, `van`, `pickup`, `truck`, `bicycle`, `motorcycle` ou `bus`. `color` : `black`, `gray`, `white`, `red`,
  `yellow`, `green`, `blue` ou `purple`.
- Type et couleur sont des **estimations**, justes environ trois fois sur quatre de jour. La nuit, ils valent `null`.

`house/traffic_today` : `{"schema": 1, "date": "2026-01-15", "up": 84, "down": 79}`. Remis à zéro à minuit.

`house/gate`, quelqu'un reste devant le portail et va sans doute sonner :

```json
{
  "schema": 1,
  "event_type": "waiting",
  "camera": "portail",
  "camera_name": "Portail",
  "property": false,
  "at": "2026-01-15T18:02:10+01:00"
}
```

- `property` vaut `true` si quelqu'un est déjà chez vous : c'est peut-être un habitant.

`house/gate_vehicle`, un visiteur ou un livreur est garé devant le portail :

```json
{
  "schema": 1,
  "occupied": true,
  "since": "2026-01-15T14:32:07+01:00",
  "type": "van",
  "color": "white",
  "delivery": true,
  "vehicle": null,
  "text": "Camionnette blanche au portail, sans doute une livraison",
  "camera": "portail",
  "plate": null
}
```

- Reste à `occupied: true` jusqu'au départ, constaté 5 à 20 secondes après. Les autres champs sont alors vides.
- `delivery` est une supposition : le véhicule est une camionnette, un camion ou un pick-up. Un livreur en voiture passe pour
  un visiteur. La nuit, `type` et `color` valent `null`.
- `vehicle` est le nom d'un véhicule enregistré, reconnu par sa plaque.
- Si la plaque est lue, le message est suivi d'une copie **non conservée** avec `plate`.
- Une voiture qui sort de chez vous n'est pas annoncée. Une voiture de la maison qui rentre peut l'être un instant, tant que sa
  plaque n'est pas lue.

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

- Pour savoir si la voiture habituelle est là, lire plutôt `house/car/<place>`.
- Le message est renvoyé si la voiture est identifiée plus tard : plaque lisible au matin, ou lue au départ.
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
  "place": "property",
  "photo": "yolo-personn/alert/photo",
  "event": "3f9c1a7be204",
  "at": "2026-01-15T02:14:09+01:00"
}
```

- `event` est l'`id` de la présence publiée sur `yolo-personn/<camera>/event`.
- Une alerte par présence, et au plus une par règle toutes les `repeat_s` secondes.
- Pour les caméras de `confirm`, un modèle plus précis doit d'abord voir la personne lui aussi (environ une demi-seconde).
- Seulement si quelqu'un est sur la propriété (`property_zone`) ; la présence, elle, est publiée dans tous les cas.
- `photo` est le sujet de l'image, envoyée juste avant l'alerte, ou `null`. Elle montre des personnes : protéger le broker.

## Home Assistant

Mettre `mqtt.discovery.enabled: true` : un appareil par caméra et un capteur binaire par catégorie sont créés
automatiquement, plus un capteur « Plaque » pour les caméras qui les lisent, un capteur binaire par place sans `plate` et un
capteur « Dernière alerte ». Repasser à `false` puis relancer l'application les supprime.

Un appareil « Maison » réunit l'essentiel :

| Entité | État |
|---|---|
| Personne sur la propriété, Personne au portail, Personne dans la rue | présence |
| Une par voiture suivie | présente, absente, ou inconnu |
| Une par objet suivi | présent ou absent |
| Surveillance complète | connectée si toutes les caméras répondent |
| Quelqu'un attend au portail | événement `waiting` |
| Véhicule au portail | présence, avec type, couleur et heure d'arrivée |
| Photo du véhicule au portail | image, avec `mqtt.alert_photo: true` |
| Voiture au passage du portail | événement `enter` ou `leave`, sans attendre qu'elle soit garée |
| Arrivée ou départ | événement `arrival` ou `departure` |
| Véhicule dans la rue | événement `up` ou `down`, avec type et couleur |
| Montées, Descentes aujourd'hui | compteurs |
| Photo de la dernière alerte | image, avec `mqtt.alert_photo: true` |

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

Quelqu'un attend au portail alors que personne n'est chez vous :

```yaml
automation:
  - alias: Quelqu'un au portail
    triggers:
      - trigger: mqtt
        topic: yolo-personn/house/gate
    conditions: "{{ not trigger.payload_json.property }}"
    actions:
      - action: notify.notify
        data:
          message: "Quelqu'un attend au portail"
```

## Jeedom

Avec un plugin MQTT, créer des commandes info sur les sujets `state` (valeurs `ON` / `OFF`), ou lire le JSON
de `event`.

Pour les places et les alertes, créer une commande info sur `yolo-personn/<camera>/spot/<place>` ou
`yolo-personn/alert`, puis un scénario déclenché par sa mise à jour.
