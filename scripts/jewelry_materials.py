"""Metals and gemstones: what `img2cad render` shows and what STEP files get as their display colour.

Colours are linear RGB. Metal colours are reflectances at normal incidence; alloys vary by maker,
and white gold is shown rhodium plated, as it is sold. For stones, `ior` and `density` (g/cm3) are the usual gemmological values, `dispersion` is the B-G fire figure
(n at 430.8 nm minus n at 686.7 nm), and `body` is the light left after going down and back up through the stone.
`display` is the plain sRGB colour written to CAD files.
"""

from __future__ import annotations

import re

METALS = {
    "24k yellow gold": {"color": (1.00, 0.71, 0.29), "display": (0.93, 0.73, 0.28)},
    "18k yellow gold": {"color": (0.95, 0.74, 0.37), "display": (0.88, 0.71, 0.38)},
    "14k yellow gold": {"color": (0.91, 0.72, 0.44), "display": (0.85, 0.71, 0.46)},
    "18k rose gold": {"color": (0.93, 0.62, 0.47), "display": (0.87, 0.62, 0.50)},
    "18k white gold": {"color": (0.77, 0.755, 0.735), "display": (0.82, 0.81, 0.78)},
    "platinum": {"color": (0.70, 0.67, 0.62), "display": (0.76, 0.75, 0.73)},
    "silver": {"color": (0.95, 0.93, 0.89), "display": (0.85, 0.85, 0.84)},
}

GEMS = {
    "diamond": {"ior": 2.417, "dispersion": 0.044, "density": 3.52, "body": (1.0, 1.0, 1.0), "display": (0.90, 0.92, 0.96)},
    "cubic zirconia": {"ior": 2.16, "dispersion": 0.060, "density": 5.8, "body": (1.0, 1.0, 1.0), "display": (0.92, 0.93, 0.95)},
    "moissanite": {"ior": 2.65, "dispersion": 0.104, "density": 3.22, "body": (0.98, 0.99, 0.96), "display": (0.92, 0.94, 0.92)},
    "ruby": {"ior": 1.766, "dispersion": 0.018, "density": 4.0, "body": (0.72, 0.03, 0.09), "display": (0.72, 0.06, 0.18)},
    "sapphire": {"ior": 1.766, "dispersion": 0.018, "density": 4.0, "body": (0.13, 0.24, 0.58), "display": (0.16, 0.27, 0.62)},
    "pink sapphire": {"ior": 1.766, "dispersion": 0.018, "density": 4.0, "body": (0.90, 0.33, 0.55), "display": (0.88, 0.45, 0.63)},
    "emerald": {"ior": 1.577, "dispersion": 0.014, "density": 2.72, "body": (0.06, 0.56, 0.27), "display": (0.05, 0.50, 0.30)},
    "aquamarine": {"ior": 1.577, "dispersion": 0.014, "density": 2.72, "body": (0.62, 0.88, 0.94), "display": (0.62, 0.84, 0.90)},
    "morganite": {"ior": 1.58, "dispersion": 0.014, "density": 2.80, "body": (0.95, 0.72, 0.68), "display": (0.93, 0.74, 0.72)},
    "amethyst": {"ior": 1.55, "dispersion": 0.013, "density": 2.65, "body": (0.42, 0.14, 0.66), "display": (0.48, 0.26, 0.66)},
    "citrine": {"ior": 1.55, "dispersion": 0.013, "density": 2.65, "body": (0.96, 0.62, 0.12), "display": (0.90, 0.64, 0.20)},
    "garnet": {"ior": 1.79, "dispersion": 0.024, "density": 3.9, "body": (0.45, 0.03, 0.04), "display": (0.48, 0.07, 0.10)},
    "peridot": {"ior": 1.67, "dispersion": 0.020, "density": 3.34, "body": (0.52, 0.76, 0.12), "display": (0.58, 0.72, 0.22)},
    "tanzanite": {"ior": 1.695, "dispersion": 0.021, "density": 3.35, "body": (0.22, 0.17, 0.72), "display": (0.33, 0.30, 0.70)},
    "topaz": {"ior": 1.62, "dispersion": 0.014, "density": 3.53, "body": (0.50, 0.82, 0.95), "display": (0.50, 0.76, 0.88)},
}

# Other words a label may use, longest match first.
ALIASES = {"yellow gold": "18k yellow gold", "rose gold": "18k rose gold", "pink gold": "18k rose gold", "white gold": "18k white gold",
           "sterling silver": "silver", "gold": "18k yellow gold", "cz": "cubic zirconia"}


def find_material(text: str) -> tuple[str, str, dict] | None:
    """("metal" | "gem", name, values) for the longest material name that appears as words in `text`."""
    clean = " " + re.sub(r"[^a-z0-9]+", " ", text.lower()) + " "
    names = {name: ("metal", name, METALS[name]) for name in METALS} | {name: ("gem", name, GEMS[name]) for name in GEMS}
    names |= {alias: names[name] for alias, name in ALIASES.items()}
    for name in sorted(names, key=len, reverse=True):
        if f" {name} " in clean:
            return names[name]
    return None
