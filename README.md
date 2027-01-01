# yolo-personn

Vos caméras filment déjà. yolo-personn regarde leurs flux et dit ce qui s'y passe : une **personne**, un **animal**, un
**véhicule**. Le résultat part en **MQTT**, donc vers Home Assistant, Jeedom ou ce que vous voulez.

![Personne, vélo et voitures détectés dans une rue](docs/images/detection-rue.jpg)

Tout tourne chez vous. Aucune image ne part sur Internet, et l'application ne fait que lire les flux : elle ne touche
jamais aux réglages des caméras ni de l'enregistreur.

## Ce que ça fait

De base, pour chaque caméra : y a-t-il une personne, un animal, un véhicule, et depuis quand.

Le reste s'active caméra par caméra, selon ce qu'elle voit :

- **Chez moi, au portail ou dans la rue** : un passant sur le trottoir n'est pas quelqu'un dans le jardin.
- **Alerte** si une personne est vue pendant certaines heures, la nuit par exemple.
- **Portail** : quelqu'un attend devant, un livreur s'est garé, une voiture entre ou sort.
- **Places de parking** : occupée ou vide, et par quelle voiture.
- **Plaques** : véhicules connus, historique, recherche et export CSV.
- **Rue** : sens de passage, type et couleur des véhicules, compteurs du jour.
- **Objet à surveiller** : une remorque est-elle toujours à sa place ?
- **Photos** de chaque passage, à retrouver dans l'interface web.

## Ce que ça ne fait pas

- Reconnaître les gens. Un habitant compte comme un inconnu.
- Lire toutes les plaques. De nuit, les phares éblouissent souvent la caméra. Dans le doute, rien n'est enregistré.
- Ne jamais se tromper. Un chien vu de près et d'en haut passe parfois pour une personne. On peut
  [lui apprendre le vôtre](docs/utilisation.md#apprendre-son-animal), et d'autres réglages aident :
  [Fausses personnes](docs/utilisation.md#fausses-personnes).

## Installation

Il faut un Mac ou une machine Linux, [uv](https://docs.astral.sh/uv/), des caméras accessibles en RTSP et un broker MQTT.

```bash
git clone https://github.com/replicatorbe/yolo-personn.git
cd yolo-personn
uv sync                                            # avec les plaques : uv sync --extra plates
cp .env.example .env                               # adresses et mots de passe
cp config/config.example.yaml config/config.yaml   # caméras et réglages
```

`.env` et `config/config.yaml` restent chez vous, git les ignore. Pour commencer, une caméra avec son `id`, son `name` et
son `url` suffit ; l'exemple montre toutes les options, commentées. Les modèles se téléchargent au premier lancement.

Le calcul se fait sur la puce graphique d'un Mac Apple Silicon ou sur une carte NVIDIA. Sans carte graphique, un
processeur Intel s'en sort bien avec OpenVINO, mais l'installation est un peu différente : voir
[Serveur sans carte graphique](docs/utilisation.md#serveur-sans-carte-graphique).

Pour donner une idée, chez moi 8 caméras tournent sur un Intel i3-9300, dans un conteneur limité à 2 cœurs. Elles en
occupent un peu plus d'un, et moins de 2 Go de mémoire.

## Premiers pas

```bash
uv run yolo-personn check            # les caméras et le broker répondent-ils ?
uv run yolo-personn run --dry-run    # affiche les messages sans rien envoyer
uv run yolo-personn run              # c'est parti
```

Pour régler une caméra sans attendre que quelqu'un passe, on peut lui rejouer une vidéo :

```bash
uv run yolo-personn replay entree video.mp4
```

La suite est dans la documentation :

- [docs/utilisation.md](docs/utilisation.md) : toutes les commandes et le réglage de chaque option ;
- [docs/mqtt.md](docs/mqtt.md) : les messages, Home Assistant et Jeedom.

## Home Assistant et les autres

Avec `mqtt.discovery.enabled: true`, les entités se créent toutes seules dans Home Assistant. Ailleurs, ce sont de simples
messages JSON. Par exemple, sur `yolo-personn/house/person` :

```json
{"schema": 1, "property": true, "gate": false, "street": false, "place": "property", "cameras": ["jardin"], "complete": true}
```

Mettez un mot de passe sur le broker : ces messages disent quand la maison est vide.

## Interface web

Elle est sur http://127.0.0.1:8080 pendant que l'application tourne. On y voit le direct, les passages et les véhicules
connus, et on y trace les zones directement sur l'image.

![Page Direct : trois caméras, une personne présente](docs/images/interface-direct.jpg)

![Page Passages : photos, plaques et noms des véhicules](docs/images/interface-passages.jpg)

Par défaut, elle n'est visible que depuis la machine elle-même. Pour l'ouvrir au réseau, mettre `web.host: 0.0.0.0` et un
`WEB_PASSWORD` dans `.env`. Pour y accéder depuis l'extérieur, la placer derrière un proxy HTTPS.

## Lire les plaques

La plaque doit faire une centaine de pixels de large : il faut le flux principal de la caméra (HD), et une vue générale de
la rue ne suffira pas. Une caméra placée au-dessus d'une place de parking marche bien, même si la plaque est de travers :
`plate_area` redresse l'image avant de lire.

![Voiture détectée sur une place de parking, plaque masquée](docs/images/detection-parking.jpg)

## Comment ça marche

```text
flux RTSP → mouvement → YOLO → suivi et zones → présence → MQTT
```

YOLO ne travaille à plein régime que si quelque chose bouge. Un objet doit être vu sur plusieurs images avant d'être
annoncé, et une voiture garée depuis des heures ne l'est pas.

| Modèle | À quoi il sert |
|---|---|
| YOLO26n | surveille toutes les caméras |
| YOLO26m | plus lent et plus précis, donne un second avis quand on le lui demande |
| fast-alpr | lit les plaques |
| CLIP | estime le type des véhicules dans la rue, et reconnaît votre animal si vous le lui apprenez |

Le code suit une architecture MVC, dans `yolo_personn/` :

| Dossier | Contenu |
|---|---|
| `models/` | les règles : zones, places, plaques, alertes, et la base SQLite |
| `views/` | messages MQTT, pages web, export CSV |
| `controllers/` | la boucle de chaque caméra et les routes web |
| `services/` | vidéo, détection, suivi, lecture des plaques, MQTT |

## Contribuer

```bash
git config core.hooksPath .githooks   # bloque un commit qui contient un secret (demande gitleaks)
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

Une idée, un bug, une caméra qui résiste : ouvrez une issue. Pensez à masquer les plaques, les visages et les adresses.

## Vie privée

Filmer la rue et garder des plaques, c'est traiter des données personnelles. Renseignez-vous sur les règles de votre pays
avant d'activer ces options. Photos et passages sont effacés après 30 jours par défaut, et ce délai se règle.

## Licence

AGPL-3.0, voir [LICENSE](LICENSE).

*Les images sont des démonstrations : plaques inventées, vraies plaques et visages masqués. Photo de rue : « [Female
cyclist on N Dearborn Street bike lane, Chicago,
2025](https://commons.wikimedia.org/wiki/File:Female_cyclist_on_N_Dearborn_Street_bike_lane,_Chicago,_2025.jpg) »,
Wikimedia Commons, CC0.*
