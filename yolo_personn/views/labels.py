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


KINDS = {  # nom, féminin
    "car": ("voiture", True),
    "suv": ("SUV", False),
    "van": ("camionnette", True),
    "pickup": ("pick-up", False),
    "truck": ("camion", False),
    "bicycle": ("vélo", False),
    "motorcycle": ("moto", True),
    "bus": ("bus", False),
}
COLORS = {
    "black": ("noir", "noire"),
    "gray": ("gris", "grise"),
    "white": ("blanc", "blanche"),
    "red": ("rouge", "rouge"),
    "yellow": ("jaune", "jaune"),
    "green": ("vert", "verte"),
    "blue": ("bleu", "bleue"),
    "purple": ("violet", "violette"),
}


def vehicle_fr(kind: str | None, color: str | None) -> str:
    name, feminine = KINDS.get(kind, ("véhicule", False))
    return f"{name} {COLORS[color][feminine]}" if color in COLORS else name


def label_fr(label: str | None) -> str:
    return LABELS.get(label, label) if label else ""
