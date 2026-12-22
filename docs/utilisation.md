# Utilisation

Toutes les commandes se lancent depuis le dossier du projet.

## Surveiller

```bash
uv run yolo-personn check                        # teste chaque caméra et le broker
uv run yolo-personn run --dry-run                # affiche les messages, n'envoie et n'enregistre rien
uv run yolo-personn run                          # surveille, enregistre et publie
caffeinate -is uv run yolo-personn run           # idem sur un Mac, sans mise en veille
```

`Ctrl+C` arrête proprement : l'application s'annonce `offline` sur le broker.

## Véhicules connus

```bash
uv run yolo-personn vehicles add 1-ABC-234 "Maman" --group famille
uv run yolo-personn vehicles add 2-XYZ-567 "Colis" --group livreurs
uv run yolo-personn vehicles list
uv run yolo-personn vehicles remove 1-ABC-234
```

Un véhicule enregistré après coup donne aussi son nom à ses anciens passages.

## Historique des plaques

```bash
uv run yolo-personn passages                                             # tout
uv run yolo-personn passages --from 2026-01-10 --to 2026-01-12           # dernier jour compris
uv run yolo-personn passages --from 2026-01-10T22:00 --to 2026-01-11T06:00
uv run yolo-personn passages --unknown                                   # véhicules non enregistrés
uv run yolo-personn passages --plate "AB?23"                             # morceau, ? = caractère inconnu
uv run yolo-personn passages --camera portail
uv run yolo-personn passages --from 2026-01-10 --to 2026-01-12 --csv liste.csv
```

Le fichier CSV s'ouvre dans un tableur. Il contient des données personnelles : le supprimer après usage.

## Régler une caméra

```bash
uv run yolo-personn replay portail video.mp4     # rejoue une vidéo avec les réglages de la caméra
```

Trop de fausses détections : monter `confidence` ou exclure une zone. Objets manqués : baisser `confidence`.
