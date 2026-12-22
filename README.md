# yolo-personn

Détection de **personnes**, d'**animaux** et de **véhicules** sur des caméras de vidéosurveillance
existantes, avec publication des résultats en **MQTT** pour Home Assistant, Jeedom ou tout autre
client. La lecture des plaques d'immatriculation est prévue dans un second temps.

> Projet en cours de conception : le code applicatif n'est pas encore disponible.

## Principes

- Analyse locale : aucune image n'est envoyée vers un service extérieur.
- Lecture seule : la configuration des caméras et de l'enregistreur n'est jamais modifiée.
- MQTT universel : messages JSON documentés, découverte automatique Home Assistant en option.
- Architecture MVC : modèles, vues et contrôleurs séparés, services interchangeables.

## Feuille de route

1. Détection des personnes, animaux et véhicules, publication MQTT
2. Lecture et historique des plaques
3. Interface web et tracé des zones
4. Affinage du modèle

## Configuration des secrets

```bash
cp .env.example .env
git config core.hooksPath .githooks   # contrôle anti-secrets avant chaque commit (requiert gitleaks)
```

`.env`, la configuration réelle, les images et les bases de données sont ignorés par git.

## Vie privée

Filmer la voie publique et enregistrer des plaques constitue un traitement de données personnelles.
Il appartient à l'exploitant de respecter la réglementation applicable.

## Licence

AGPL-3.0, voir [LICENSE](LICENSE).
