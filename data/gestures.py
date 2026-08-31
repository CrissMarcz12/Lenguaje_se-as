"""Catálogo editable de gestos para el entrenador LSP.

Las plantillas están orientadas a Lengua de Señas Peruana (LSP). Cuando una
referencia no está validada se marca como pendiente para evitar falsos positivos.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

FINGERS = ["thumb", "index", "middle", "ring", "pinky"]
FINGER_NAMES_ES = {
    "thumb": "Pulgar",
    "index": "Índice",
    "middle": "Medio",
    "ring": "Anular",
    "pinky": "Meñique",
}

@dataclass(frozen=True)
class FingerRule:
    state: str  # extended, flexed, irrelevant
    hint: str = ""

@dataclass(frozen=True)
class RelationRule:
    name: str
    points: Tuple[int, int]
    expected: str  # close, apart
    threshold: float
    hint: str

@dataclass(frozen=True)
class GestureTemplate:
    label: str
    category: str
    status: str  # implemented, pending_lsp_reference
    hands: int
    kind: str  # static, dynamic
    description: str
    reference_image: str
    fingers: Dict[str, FingerRule] = field(default_factory=dict)
    relations: List[RelationRule] = field(default_factory=list)
    orientation: str = "frontal o ligeramente lateral"
    lsp_note: str = "Plantilla editable para LSP; reemplazar imagen/reglas si una fuente validada lo requiere."


def _rules(extended=(), flexed=(), irrelevant=()) -> Dict[str, FingerRule]:
    rules: Dict[str, FingerRule] = {}
    for finger in FINGERS:
        if finger in extended:
            rules[finger] = FingerRule("extended", f"Extiende el dedo {FINGER_NAMES_ES[finger].lower()}.")
        elif finger in flexed:
            rules[finger] = FingerRule("flexed", f"Flexiona el dedo {FINGER_NAMES_ES[finger].lower()}.")
        else:
            rules[finger] = FingerRule("irrelevant", "No es determinante para esta seña.")
    return rules

GESTURES: Dict[str, GestureTemplate] = {
    "A": GestureTemplate("A", "letra", "implemented", 1, "static", "Puño cerrado; pulgar apoyado al frente/lado de la mano.", "assets/signs/A.png", _rules(flexed=("index", "middle", "ring", "pinky")), [RelationRule("pulgar cerca de palma", (4, 9), "close", 1.15, "Acerca el pulgar al centro de la palma.")]),
    "B": GestureTemplate("B", "letra", "implemented", 1, "static", "Dedos índice, medio, anular y meñique extendidos; pulgar recogido.", "assets/signs/B.png", _rules(extended=("index", "middle", "ring", "pinky"), flexed=("thumb",))),
    "C": GestureTemplate("C", "letra", "implemented", 1, "static", "Mano curva formando una C; pulgar e índice separados sin cerrarse.", "assets/signs/C.png", _rules(irrelevant=FINGERS), [RelationRule("apertura C", (4, 8), "apart", 0.45, "Separa pulgar e índice para formar la curva de la C.")]),
    "D": GestureTemplate("D", "letra", "implemented", 1, "static", "Índice extendido; medio, anular y meñique flexionados; pulgar cerca del medio.", "assets/signs/D.png", _rules(extended=("index",), flexed=("middle", "ring", "pinky")), [RelationRule("pulgar cerca del medio", (4, 12), "close", 0.58, "Acerca el pulgar hacia el dedo medio.")]),
    "E": GestureTemplate("E", "letra", "implemented", 1, "static", "Dedos flexionados hacia la palma; pulgar cerca del índice.", "assets/signs/E.png", _rules(flexed=FINGERS), [RelationRule("pulgar cerca del índice", (4, 8), "close", 0.75, "Lleva el pulgar hacia los dedos flexionados.")]),
    "F": GestureTemplate("F", "letra", "implemented", 1, "static", "Pulgar e índice se acercan; medio, anular y meñique extendidos.", "assets/signs/F.png", _rules(extended=("middle", "ring", "pinky"), flexed=("index",)), [RelationRule("círculo índice-pulgar", (4, 8), "close", 0.38, "Une o acerca más el pulgar con el índice.")]),
    "1": GestureTemplate("1", "numero", "implemented", 1, "static", "Índice extendido; los demás dedos flexionados.", "assets/signs/1.png", _rules(extended=("index",), flexed=("middle", "ring", "pinky"))),
    "2": GestureTemplate("2", "numero", "implemented", 1, "static", "Índice y medio extendidos; anular y meñique flexionados.", "assets/signs/2.png", _rules(extended=("index", "middle"), flexed=("ring", "pinky"))),
    "3": GestureTemplate("3", "numero", "implemented", 1, "static", "Índice, medio y anular extendidos; meñique flexionado.", "assets/signs/3.png", _rules(extended=("index", "middle", "ring"), flexed=("pinky",))),
    "4": GestureTemplate("4", "numero", "implemented", 1, "static", "Cuatro dedos extendidos; pulgar recogido.", "assets/signs/4.png", _rules(extended=("index", "middle", "ring", "pinky"), flexed=("thumb",))),
    "5": GestureTemplate("5", "numero", "implemented", 1, "static", "Cinco dedos extendidos.", "assets/signs/5.png", _rules(extended=FINGERS)),
    "6": GestureTemplate("6", "numero", "implemented", 2, "static", "Dos manos: una muestra cinco y la otra uno.", "assets/signs/6.png", _rules(irrelevant=FINGERS)),
    "7": GestureTemplate("7", "numero", "implemented", 2, "static", "Dos manos: una muestra cinco y la otra dos.", "assets/signs/7.png", _rules(irrelevant=FINGERS)),
    "8": GestureTemplate("8", "numero", "implemented", 2, "static", "Dos manos: una muestra cinco y la otra tres.", "assets/signs/8.png", _rules(irrelevant=FINGERS)),
    "9": GestureTemplate("9", "numero", "implemented", 2, "static", "Dos manos: una muestra cinco y la otra cuatro.", "assets/signs/9.png", _rules(irrelevant=FINGERS)),
    "BIEN": GestureTemplate("BIEN", "palabra", "implemented", 1, "static", "Pulgar extendido con los otros dedos flexionados. Validar/reemplazar según referencia LSP local.", "assets/signs/BIEN.png", _rules(extended=("thumb",), flexed=("index", "middle", "ring", "pinky"))),
    "MAL": GestureTemplate("MAL", "palabra", "implemented", 1, "static", "Mano abierta como referencia inicial. Validar/reemplazar según referencia LSP local.", "assets/signs/MAL.png", _rules(extended=("index", "middle", "ring", "pinky"))),
    "HOLA": GestureTemplate("HOLA", "palabra", "pending_lsp_reference", 1, "dynamic", "Pendiente: requiere referencia dinámica validada de LSP; no se fuerza detección.", "assets/signs/HOLA.png", _rules(irrelevant=FINGERS)),
    "ADIÓS": GestureTemplate("ADIÓS", "palabra", "pending_lsp_reference", 1, "dynamic", "Pendiente: requiere referencia dinámica validada de LSP; no se fuerza detección.", "assets/signs/ADIOS.png", _rules(irrelevant=FINGERS)),
}

LETTER_SEQUENCE = ["A", "B", "C", "D", "E", "F"]
NUMBER_SEQUENCE = [str(i) for i in range(1, 10)]
WORD_SEQUENCE = ["HOLA", "ADIÓS", "BIEN", "MAL"]
ALL_SEQUENCE = LETTER_SEQUENCE + NUMBER_SEQUENCE + WORD_SEQUENCE

PENDING_GESTURES = ["G", "H", "I", "J", "K", "L", "M", "N", "Ñ", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z", "GRACIAS", "POR FAVOR", "AYUDA", "AGUA", "COMIDA", "NOMBRE"]
