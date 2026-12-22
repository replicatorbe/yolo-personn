"""Noms français affichés dans l'interface et sur les images."""

LABELS = {
    "person": "personne",
    "animal": "animal",
    "vehicle": "véhicule",
    "bird": "oiseau",
    "cat": "chat",
    "dog": "chien",
    "horse": "cheval",
    "sheep": "mouton",
    "cow": "vache",
    "bicycle": "vélo",
    "car": "voiture",
    "motorcycle": "moto",
    "bus": "bus",
    "truck": "camion",
}


def label_fr(label: str | None) -> str:
    return LABELS.get(label, label) if label else ""
