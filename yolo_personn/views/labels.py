"""Noms français affichés dans l'interface et sur les images."""

LABELS = {
    "person": "personne",
    "animal": "animal",
    "vehicle": "véhicule",
    "bicycle": "vélo",
    "car": "voiture",
    "motorcycle": "moto",
    "bus": "bus",
    "truck": "camion",
    # espèces gardées dans un ancien historique, souvent fausses
    **dict.fromkeys(("bird", "cat", "dog", "horse", "sheep", "cow"), "animal"),
}


def label_fr(label: str | None) -> str:
    return LABELS.get(label, label) if label else ""
