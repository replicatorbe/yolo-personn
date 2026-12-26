# yolo-personn

Détection de **personnes**, d'**animaux** et de **véhicules** sur des caméras de vidéosurveillance
existantes, avec publication des résultats en **MQTT** pour Home Assistant, Jeedom ou tout autre
client. Lecture des plaques d'immatriculation en option.

![Personne, vélo et voitures détectés dans une rue](docs/images/detection-rue.jpg)

## Principes

- Analyse locale : aucune image n'est envoyée vers un service extérieur.
- Lecture seule : la configuration des caméras et de l'enregistreur n'est jamais modifiée.
- MQTT universel : messages JSON documentés, découverte automatique Home Assistant en option.
- Architecture MVC : modèles, vues et contrôleurs séparés, services interchangeables.

## Fonctionnement

```text
flux RTSP → mouvement → YOLO → suivi et zones → présence → MQTT
```

- Un objet est confirmé sur plusieurs images avant d'être signalé.
- Un véhicule garé ou une statue d'animal, qui n'ont jamais bougé, ne sont pas signalés.
- Un véhicule qui se gare n'est plus « présent » après `rest_after_s` ; son départ est un nouvel événement.
- Une caméra motorisée qui tourne ne fait pas passer un objet immobile pour un objet qui bouge.
- Aucune image n'est enregistrée, sauf si les photos de passage sont activées.

## Installation

Prérequis : macOS ou Linux, [uv](https://docs.astral.sh/uv/), un broker MQTT et des caméras RTSP.

L'application choisit seule le moteur le plus rapide de l'ordinateur (`device: auto`). Installer selon la machine :

| Machine | Calcul | Installation |
|---|---|---|
| Mac Apple Silicon | puce graphique (Metal) | `uv sync` |
| PC avec carte NVIDIA | carte graphique (CUDA) | `uv sync` |
| Serveur Intel sans carte graphique | processeur (OpenVINO) | voir [Serveur sans carte graphique](docs/utilisation.md#serveur-sans-carte-graphique) |

Exemple mesuré : 8 caméras sur un Intel i3-9300, dans un conteneur limité à 2 cœurs, occupent environ un cœur et 1,3 Go de mémoire.

Puis préparer les réglages :

```bash
cp .env.example .env                               # adresses et identifiants
cp config/config.example.yaml config/config.yaml   # caméras et réglages
```

`.env` et `config/config.yaml` sont ignorés par git. Le modèle est téléchargé au premier lancement.

## Utilisation

```bash
uv run yolo-personn check                  # teste chaque caméra et le broker
uv run yolo-personn run --dry-run          # affiche les messages sans les envoyer
uv run yolo-personn run                    # surveille et publie
uv run yolo-personn replay entree video.mp4  # rejoue une vidéo avec les réglages d'une caméra
```

Sur un Mac, empêcher la mise en veille : `caffeinate -is uv run yolo-personn run`.

Toutes les commandes sont dans [docs/utilisation.md](docs/utilisation.md). Les messages, Home Assistant et Jeedom sont décrits dans [docs/mqtt.md](docs/mqtt.md). Protéger le broker par
un mot de passe : ces messages disent quand un lieu est occupé.

## Plaques (option)

```bash
uv sync --extra plates
```

Ajouter `plates: true` et le flux principal (HD) à la caméra concernée, voir `config/config.example.yaml`.
La plaque doit faire environ 100 pixels de large : une vue générale de la rue ne suffit pas.

De nuit, phares et feux éblouissent la caméra : la plaque est souvent illisible, et l'application préfère ne rien
enregistrer plutôt qu'inventer.

Caméra au-dessus d'une place de parking : `plate_area` lit la plaque dans une zone fixe, une fois par arrivée,
après rotation de l'image. Une voiture déjà garée au démarrage n'est pas signalée.

![Voiture détectée sur une place de parking, plaque masquée](docs/images/detection-parking.jpg)

Véhicules connus, recherche et export : voir [docs/utilisation.md](docs/utilisation.md).

Les passages sont gardés dans `data/yolo-personn.db` pendant `plates.retention_days` jours (0 : sans limite).

## Photos de passage (option)

`photos: [vehicle]` garde la meilleure image de chaque véhicule qui passe, reliée à sa plaque si elle est lue.
Photos et présences sont effacées après `storage.retention_days` jours, 30 par défaut.

`photos: [person]` garde de même la meilleure image de chaque personne ; un flux HD (`subtype=0`) rend les visages
bien plus nets. La photo d'une plaque lue par `plate_area` est toujours gardée.

## Places de parking et alertes (option)

`spots` dit si une place est occupée, de jour comme de nuit, même quand la plaque est illisible. `alerts` publie un
message quand une personne est vue pendant les heures choisies. Réglages dans
[docs/utilisation.md](docs/utilisation.md), messages dans [docs/mqtt.md](docs/mqtt.md).

## Interface web

http://127.0.0.1:8080 pendant que l'application tourne : direct, passages, présences, véhicules connus et tracé
des zones. Elle n'est accessible que depuis la machine. Pour l'ouvrir au réseau, mettre `web.host: 0.0.0.0` et
un mot de passe `WEB_PASSWORD` dans `.env` ; hors du réseau local, la placer derrière un proxy HTTPS.

**Direct** : ce que voit chaque caméra, et qui est présent.

![Page Direct : trois caméras, une personne présente](docs/images/interface-direct.jpg)

**Passages** : photos, plaques et véhicules connus.

![Page Passages : photos, plaques et noms des véhicules](docs/images/interface-passages.jpg)

*Images de démonstration : plaques inventées, vraies plaques et visages masqués. Photo de rue : « [Female cyclist on
N Dearborn Street bike lane, Chicago, 2025](https://commons.wikimedia.org/wiki/File:Female_cyclist_on_N_Dearborn_Street_bike_lane,_Chicago,_2025.jpg) », Wikimedia Commons, CC0.*

## Architecture (MVC)

| Couche | Dossier | Rôle |
|---|---|---|
| Modèles | `yolo_personn/models/` | domaine, zones, plaques et base SQLite |
| Vues | `yolo_personn/views/` | messages MQTT, pages web, images et export CSV |
| Contrôleurs | `yolo_personn/controllers/` | boucle d'une caméra et routes web |
| Services | `yolo_personn/services/` | vidéo, mouvement, détection, suivi, présence, plaques, photos, transport MQTT, serveur web |

## Développement

```bash
git config core.hooksPath .githooks   # contrôle anti-secrets avant chaque commit (requiert gitleaks)
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

## Feuille de route

1. Détection des personnes, animaux et véhicules, publication MQTT (disponible)
2. Plaques : véhicules connus, historique des passages, liste sur une période (disponible)
3. Photos de passage, interface web et tracé des zones (disponible)
4. Affinage du modèle

## Vie privée

Filmer la voie publique et enregistrer des plaques constitue un traitement de données personnelles.
Il appartient à l'exploitant de respecter la réglementation applicable.

## Licence

AGPL-3.0, voir [LICENSE](LICENSE).
