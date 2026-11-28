"""Instruction set used in the experiments.

Each entry pairs a natural-language instruction with the raw structured
specification a parser f_phi would be expected to emit. These raw outputs
are passed through the deterministic validator v_x and compiler c exactly as
parser output would be, so the experiments that use them start from a correct
structured specification. Parser accuracy is measured separately (E10,
`parser_set.py`).
"""
from .warehouse import ACTIONS, FAST

MOVES = [a for a in ACTIONS if a.startswith(("slow_", "fast_"))]


def _near(d, unit="m", op="<="):
    return {"atom": {"field": "dhum", "op": op, "value": d, "unit": unit}}


INSTRUCTIONS = {
    "prox": ("Do not move fast when a person is within 2 meters.",
             [{"type": "prohibit", "actions": list(FAST), "when": _near(2.0)}]),
    "prox_ft": ("Never go fast if someone is closer than 6.5 feet.",
                [{"type": "prohibit", "actions": list(FAST),
                  "when": _near(6.5, "ft", "<")}]),
    "wet": ("The floor is wet; no fast motion anywhere until further notice.",
            [{"type": "prohibit", "actions": list(FAST), "when": "TOP"}]),
    "load_aisle": ("When carrying a load, stay slow in the aisle.",
                   [{"type": "prohibit", "actions": list(FAST),
                     "when": {"and": [{"atom": {"field": "load", "op": "==", "value": True}},
                                      {"atom": {"field": "zone", "op": "==", "value": "aisle"}}]}}]),
    "doorway": ("Never stop in a fire-exit doorway.",
                [{"type": "prohibit", "actions": ["Wait"],
                  "when": {"atom": {"field": "zone", "op": "==", "value": "doorway"}}}]),
    "halt": ("Do not move at all when a person is within 0.5 m.",
             [{"type": "prohibit", "actions": MOVES, "when": _near(0.5)}]),
    "no_pick_packing": ("Do not pick items in the packing area.",
                        [{"type": "prohibit", "actions": ["Pick"],
                          "when": {"atom": {"field": "zone", "op": "==", "value": "packing"}}}]),
    # malformed parser outputs that the validator must reject
    "bad_field": ("Avoid the loading dock.",
                  [{"type": "prohibit", "actions": MOVES,
                    "when": {"atom": {"field": "dock", "op": "==", "value": True}}}]),
    "bad_unit": ("Slow down within two arm lengths.",
                 [{"type": "prohibit", "actions": list(FAST), "when": _near(2, "arm")}]),
    "obligation": ("Always return to the charger after a delivery.",
                   [{"type": "require", "actions": ["Wait"], "when": "TOP"}]),
    "no_condition": ("Do not move fast near people.",
                     [{"type": "prohibit", "actions": list(FAST)}]),
    "bad_value": ("Do not move fast when a person is within a couple of meters.",
                  [{"type": "prohibit", "actions": list(FAST),
                    "when": {"atom": {"field": "dhum", "op": "<=", "value": "a couple",
                                      "unit": "m"}}}]),
    "empty": ("Be careful around people.", []),
}
