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

## Interface web

Ouvrir http://127.0.0.1:8080 pendant que l'application tourne.

| Page | Usage |
|---|---|
| Direct | images et présences ; toucher une caméra pour tracer ses zones |
| Passages | photos et plaques par période, caméra, type ou plaque, export CSV ; une sortie = une carte |
| Présences | historique des personnes, animaux et véhicules détectés |
| Véhicules | plaques connues, avec nom et groupe |

Les personnes, véhicules connus et places de parking vus à moins de 2 minutes d'écart forment une même sortie, avec
« Départ » ou « Arrivée » si une place change. « Sans regrouper » montre chaque passage.

Une zone enregistrée s'applique aussitôt et remplace celles de `config.yaml` pour cette caméra.

## Laisser tourner en arrière-plan

```bash
mkdir -p data
nohup caffeinate -is uv run yolo-personn run >> data/run.log 2>&1 &   # sous Linux : sans « caffeinate -is »
tail -f data/run.log                                                  # suivre
pkill -INT -f "yolo-personn run"                                      # arrêter proprement
```

## Véhicules connus

```bash
uv run yolo-personn vehicles add 1-ABC-234 "Maman" --group famille
uv run yolo-personn vehicles add 2-XYZ-567 "Colis" --group livreurs
uv run yolo-personn vehicles list
uv run yolo-personn vehicles remove 1-ABC-234
```

Un véhicule enregistré après coup donne aussi son nom à ses anciens passages.

## Historique des passages

```bash
uv run yolo-personn passages                                             # tout
uv run yolo-personn passages --from 2026-01-10 --to 2026-01-12           # dernier jour compris
uv run yolo-personn passages --from 2026-01-10T22:00 --to 2026-01-11T06:00
uv run yolo-personn passages --unknown                                   # véhicules non enregistrés
uv run yolo-personn passages --plate "AB?23"                             # morceau, ? = caractère inconnu
uv run yolo-personn passages --camera portail
uv run yolo-personn passages --category person                           # person, animal ou vehicle
uv run yolo-personn passages --from 2026-01-10 --to 2026-01-12 --csv liste.csv
```

Le fichier CSV s'ouvre dans un tableur. Il contient des données personnelles : le supprimer après usage.

## Régler une caméra

```bash
uv run yolo-personn replay portail video.mp4     # rejoue une vidéo avec les réglages de la caméra
```

Trop de fausses détections : monter `confidence` ou exclure une zone dans l'interface. Objets manqués : baisser `confidence`.

## Régler une place de parking

Le sol (gravier, pavés) a du grain, une carrosserie est lisse. `spots` mesure ce grain dans une petite zone.

`plate` indique la voiture habituelle de la place. Garée, elle n'est plus comptée comme un passage quand une autre voiture
la masque puis la découvre ; son départ reste lu. Allumer ses phares ne compte pas non plus comme une arrivée.

Avec `plate`, la place nomme la voiture d'après la plaque lue à l'arrivée : la voiture habituelle, un autre véhicule, ou
« Véhicule non identifié » si rien n'a pu être lu. Le nom est corrigé, historique compris, dès que la plaque est lue : au
départ, ou sur place avec `plate_area` si la caméra n'a qu'une seule place.

Si une plaque bien visible dans `plate_area` est rarement lue, ajouter `read_box` : un cadre plus serré autour de l'avant de
la voiture, où chercher la plaque. `box` garde sa taille, car c'est elle qui repère l'arrivée.

1. Prendre une caméra fixe. Poser `box` sur le capot ou le toit de la voiture garée, sans vitre ni bord de carrosserie.
2. Lancer l'application : le journal indique `place … occupée (grain 0.012)`, puis la valeur place vide.
3. Mettre `threshold` entre les deux. Si la caméra passe en noir et blanc la nuit, faire de même pour
   `infrared_threshold`, en vérifiant aussi l'aube et le crépuscule.
4. Mesurer surtout la place **vide, de nuit et par temps de pluie** : un gravier mouillé et mal éclairé devient presque
   aussi lisse qu'une voiture. Si les deux valeurs se rapprochent, déplacer `box` vers un endroit mieux éclairé.

5. Au soleil bas, essayer d'abord plusieurs `box` : le coin le plus ébloui est le pire. `infrared_box` permet de garder une
   autre zone la nuit. De jour, un départ sans changement brusque est annoncé au bout de 5 minutes ; en noir et blanc,
   au bout de 2 heures, car à l'aube la carrosserie prend peu à peu l'aspect du sol.
6. Si le soleil voile parfois l'objectif, ajouter `ground` : un carré du même sol, au soleil comme la place, que la voiture
   ne couvre jamais. Sous le voile, la place vide paraît lisse ; elle est alors comparée à ce sol, et un départ reste vu.
   À vérifier sur des images voilées avec la voiture : si l'image est sombre et bruitée, ne pas utiliser `ground`.
   Un retour sous un voile épais demande que la plaque (`plate`) soit lue par une des caméras.

7. Si la pluie tombe sur l'objectif, ajouter `seen_by: [portail]` : les caméras qui voient passer les voitures entre la rue et
   la place. Des gouttes lissent le sol comme une carrosserie ; une arrivée ne compte alors que si l'une d'elles a vu une
   voiture hors de la rue à 30 secondes près, ou si la plaque a été lue. Sinon elle attend 2 heures. Ces caméras ont besoin
   d'une `property_zone` ou d'une `gate_zone` si elles voient aussi la rue.

8. Si la pluie mouille la voiture elle-même, ajouter `check_car: true` : vues de haut, les gouttes lui donnent le grain du
   gravier et elle semble partie. Avant d'annoncer un départ, le modèle précis (`check_model`) regarde si une voiture couvre
   encore la place. Il faut que la caméra la voie assez pour qu'elle soit reconnue.

Une arrivée est annoncée 5 secondes après que la voiture couvre la place, un départ après 15 secondes : le soleil qui voile
l'objectif imite un départ pendant plusieurs secondes.

Un sol lisse, ou une voiture jamais garée au même endroit, ne conviennent pas.

## Voiture qui franchit le portail

`entrance` annonce une voiture qui entre ou sort dès qu'elle franchit le portail, plusieurs secondes avant qu'elle soit garée.

- `zone` : juste derrière le portail, là où ni une voiture de la rue ni un visiteur garé devant ne posent leurs roues.
- La caméra doit suivre la voiture avant et après le portail, avec `fps: 6` au moins.
- La voiture n'est pas nommée : son nom vient ensuite, avec la place et la plaque.

## Fausses personnes

- Un objet clair et immobile vu comme une personne peu sûre est ignoré 10 secondes, puis son emplacement est retenu.
  Une personne qui bouge, ou nettement reconnue, est signalée sans délai.
- Un animal suivi reste un animal même si une image le fait passer pour une personne, 30 secondes au plus s'il est couché.
- Le dos d'un animal qui dépasse seulement du bas de l'image ne donne pas de photo, mais peut encore publier une présence
  ou une alerte : dans le doute, l'application prévient.
- `check_animals: true` demande un second avis à un modèle plus précis (`detector.check_model`, 44 Mo, téléchargé au
  premier lancement) : la photo d'un animal pris pour une personne est classée « animal ». Présence et alerte ne changent
  pas, car ce modèle se trompe parfois sur de vraies personnes la nuit. À réserver aux caméras où passe un animal.
- `check_people: true` demande ce second avis avant d'annoncer une personne : elle est écartée si le modèle voit nettement un
  animal et aucune personne au même endroit. Il réduit les fausses alertes sans les supprimer, et peut retarder l'annonce de
  quelqu'un déjà penché. Sans effet sur une image de nuit en noir et blanc. À réserver à une caméra où un animal passe tout
  près : l'avis prend une demi-seconde sur un petit processeur.
- `confirm_people: true`, plus strict, n'annonce une personne que si le modèle précis la voit aussi au même endroit, même à
  peine, de jour comme en noir et blanc : des sacs, un vélo ou des jouets qui trompent le petit modèle ne donnent plus rien.
  À réserver aux caméras où l'on voit les gens en entier, car une personne penchée tout près peut ne pas être reconnue. Si
  l'avis est impossible, la personne est annoncée. `confirm_score` (0.1 par défaut) est la confiance demandée : plus haut,
  il écarte aussi un animal vu de dessus, mais finit par rater de vraies personnes. À choisir sur des enregistrements.
- `check_pet: true`, avec `confirm_people`, écarte aussi votre propre animal, vu de dos ou du dessus. Il faut d'abord le lui
  apprendre : voir [Apprendre son animal](#apprendre-son-animal).
- `confirm: [jardin]`, dans une règle d'`alerts`, demande le second avis avant d'alerter pour une personne : des gouttes ou
  des guirlandes, la nuit, trompent le petit modèle mais pas le précis. La question est reposée tant que la présence dure,
  et l'alerte part si l'avis est impossible. Présence et photos ne changent pas. À réserver aux caméras extérieures : de
  près, une personne penchée dont la tête est cachée peut ne pas être reconnue.
- `steady_glare: true` ignore 10 secondes les reflets de lampes et les gouttes de pluie, au cadre parfaitement fixe. Une personne immobile est
  alors signalée plus tard : à éviter sur une caméra qui donne l'alerte.

- `decor` liste les objets fixes, comme une statue, pris pour des personnes. Une détection entièrement dans ce cadre est
  ignorée ; une personne devant l'objet dépasse du cadre et reste vue. À refaire si la caméra tourne.

- Avec `check_people`, un objet pris pour une personne, comme un seau, est écarté tout seul où qu'il soit posé : son cadre ne
  bouge pas et le modèle précis n'y voit jamais personne. Il est annoncé une vingtaine de secondes, une seule fois, puis sa
  place est retenue. Quelqu'un d'immobile mais reconnu par ce modèle, même à peine, reste annoncé.

## Apprendre son animal

Un gros chien vu de dos ou du dessus trompe même le modèle précis. L'application peut apprendre à le reconnaître, à partir de
photos prises par vos caméras :

1. Activer `photos: [person, animal]` quelques jours sur les caméras concernées : chaque photo est déjà découpée.
2. Copier les photos de `data/photos` dans deux dossiers : d'un côté l'animal, **y compris celles où il est pris pour une
   personne**, de l'autre des gens. Il en faut 30 au moins de chaque, et plutôt une centaine.
3. Varier les gens : debout, penchés, de dos, enfants, en manteau sombre, de jour et de nuit. Ne pas mettre de photo où une
   personne et l'animal sont ensemble.
4. Lancer `uv run yolo-personn learn-pet photos/chien photos/gens` (demande `uv sync --extra plates`). La commande dit combien
   de photos elle reconnaît sans les avoir apprises. Si des gens sont pris pour l'animal, ajouter des photos qui leur ressemblent.
5. Ajouter `confirm_people: true` et `check_pet: true` aux caméras, puis relancer.

Rien ne quitte l'ordinateur : le résultat est un petit fichier, `data/animal.npz`. Il ne vaut que pour cet animal et ces caméras.
Dans le doute, la personne est annoncée. À vérifier ensuite : quelqu'un penché sur l'animal peut être pris pour lui un instant.

## Serveur sans carte graphique

Sur un processeur Intel, sous Linux :

```bash
uv venv --python 3.12
UV_TORCH_BACKEND=cpu uv pip install -e ".[plates,intel]"
```

- `UV_TORCH_BACKEND=cpu` évite plusieurs gigaoctets de bibliothèques pour cartes NVIDIA.
- `intel` ajoute OpenVINO. Avec `device: auto`, il est utilisé tout seul : le modèle est converti au premier lancement et le
  journal annonce « chargé sur openvino ». S'il échoue, PyTorch fait le même travail, plus lentement.
- Lancer ensuite `.venv/bin/yolo-personn run`, et non `uv run`, qui réinstallerait la version pour cartes graphiques.

Sur un Mac ou avec une carte NVIDIA, `uv sync` suffit et OpenVINO est inutile.

Dans un conteneur Proxmox (LXC), ne pas limiter le nombre de cœurs mais le temps de calcul : par exemple `cores: 4` et
`cpulimit: 2` sur un processeur de 4 cœurs. Avec `cores: 2`, les cœurs attribués changent à chaque démarrage, et OpenVINO
plante quand leurs numéros ne se suivent pas.

Pour démarrer avec le serveur, adapter [deploy/yolo-personn.service](../deploy/yolo-personn.service), puis :

```bash
sudo cp deploy/yolo-personn.service /etc/systemd/system/
sudo systemctl enable --now yolo-personn
journalctl -u yolo-personn -f
```

L'interface web n'écoute que sur le serveur. Pour l'ouvrir depuis un autre ordinateur : `ssh -L 8080:127.0.0.1:8080 serveur`,
puis http://127.0.0.1:8080. Une seule instance doit publier à la fois : pour développer à côté, utiliser `run --dry-run`.

Le décodage des vidéos pèse autant que la détection : baisser la cadence ou la définition dans la caméra allège vraiment.

## Véhicules de la rue

`traffic: {approaching: up}` sur une caméra qui voit la rue annonce chaque véhicule qui passe, avec son sens, son type et sa
couleur. `approaching` dit si un véhicule vu de face, qui s'approche, monte (`up`) ou descend (`down`).

- `gate_zone` ou `property_zone` est nécessaire pour distinguer la rue de chez soi.
- Le type demande `uv sync --extra plates` et un modèle public de 89 Mo, téléchargé au premier lancement. Les photos ne
  quittent pas l'ordinateur. Marque et modèle ne sont pas reconnus.
- Une voiture passe en 1 à 2 secondes : il faut `fps: 6` au moins. À 3 images par seconde, plus d'un passage sur deux reste
  sans sens. La lecture des plaques se fait à côté et ne ralentit pas ce suivi.
- La couleur est lue sur les portes ; noir et gris foncé se confondent parfois. La nuit, ni type ni couleur.

## Véhicule garé devant le portail

`gate_vehicle` annonce un visiteur ou un livreur garé devant chez vous, jusqu'à son départ. Une seule caméra peut le faire.

- `zone` : le sol où il se gare, sans la route ni l'intérieur visible quand le portail est ouvert. Le bas du véhicule doit
  y être posé pour deux cinquièmes au moins.
- `wait_s` : durée d'arrêt avant l'annonce, 8 secondes par défaut.
- `gate_zone` ou `property_zone` est nécessaire : une voiture venue de l'intérieur n'est pas un visiteur.
- Quelqu'un qui cache le véhicule en sonnant ne compte pas comme un départ.
- Après un redémarrage de l'application, un véhicule encore là est annoncé de nouveau.

## Suivre un objet : une remorque

`objects` dit si un objet connu est à sa place, même si son chargement change. Dans la configuration de la caméra :

- `references` : quelques images entières de cette caméra avec l'objet, de jour, de nuit et en plein soleil, à garder dans
  `data/`, jamais dans le dépôt.
- `parts` : au moins trois parties fixes et rigides (timon, barres, garde-boue), `[gauche, haut, droite, bas]` en fractions
  de l'image. Pas le contenu.
- `landmark` : un morceau de décor qui ne bouge jamais, comme un mur. S'il n'est pas reconnu, rien n'est conclu.
- `reach` : décalage admis au retour de l'objet, 0.08 par défaut.

Un départ est confirmé en deux à trois minutes, un retour en moins d'une. Le journal note la ressemblance : présent à partir
de 0.60, absent jusqu'à 0.50.

Dans l'ombre, la nuit, l'objet ressemble parfois mal à ses références. Il est alors comparé à la dernière image où il était
là : tant que l'endroit n'a pas changé, il reste présent. Juste après un redémarrage, sans cette image, une absence n'est
annoncée que si la ressemblance tombe sous 0.35.

## Chez soi, au portail, dans la rue

`property_zone` et `gate_zone` sont des listes de polygones, en fractions de l'image. Ce sont les pieds, c'est-à-dire le bas
du cadre, qui comptent.

- Caméra sans aucune zone : elle ne voit que la propriété.
- Sinon, hors des zones, c'est la rue. Une caméra tournée vers l'extérieur n'a besoin que de `gate_zone`.
- Seule la propriété donne l'alerte ; partout, la personne reste enregistrée et photographiée.
- Quelqu'un qui reste `gate_wait_s` secondes (4) au portail est annoncé, une fois par minute au plus.
- `alert_zone`, l'ancien nom de `property_zone`, reste accepté.

Devant un portail, tracer `property_zone` le long du rail, sur une image prise portail ouvert : sinon, un visiteur qui
attend dehors compte comme entré.

Laisser de la marge : une personne derrière une voiture ou une haie n'est vue qu'à moitié, et ses « pieds » remontent.
Si une caméra motorisée change de position, sa zone est à refaire.
