"""Constants the cards cite from the code: `{{thesis:...}}` and `{{code:<module>.<NAME>}}`.

`thesis:CONFUSION.0.42.tp` walks fbgc_ml.replication.thesis: the first part names the constant,
the rest picks dictionary keys (which may contain dots, as in `msg_freq_ore.04`) and tuple
positions. `code:` reads a module-level constant of an fbgc package.
"""

from __future__ import annotations

import importlib

from fbgc_ml.cards.placeholders import CardError
from fbgc_ml.replication import thesis

THESIS_FILE = "fbgc_ml/replication/thesis.py"


def walk(value: object, rest: str, path: str) -> object:
    if not rest:
        return value
    if isinstance(value, dict):
        for key in sorted(value, key=lambda k: -len(str(k))):  # longest key first
            label = str(key)
            if rest == label or rest.startswith(label + "."):
                return walk(value[key], rest[len(label) + 1 :], path)
    if isinstance(value, tuple):
        head, _, tail = rest.partition(".")
        if head.isdigit() and int(head) < len(value):
            return walk(value[int(head)], tail, path)
    raise CardError(f"no thesis constant {path}")


def thesis_value(path: str) -> tuple[float, str]:
    name, _, rest = path.partition(".")
    if not name.isupper() or not hasattr(thesis, name):
        raise CardError(f"no thesis constant {path}")
    value = walk(getattr(thesis, name), rest, path)
    if not isinstance(value, int | float) or isinstance(value, bool):
        raise CardError(f"thesis constant {path} is not a number")
    return float(value), f"thesis constant `{path}` ({THESIS_FILE})"


def code_value(path: str) -> tuple[float | str, str]:
    module_name, _, name = path.rpartition(".")
    if not module_name.startswith(("fbgc_core.", "fbgc_pipeline.", "fbgc_ml.")):
        raise CardError(f"code constants come from fbgc packages only: {path}")
    if not name.isupper() or name.startswith("_"):
        raise CardError(f"code constants are public upper-case names: {path}")
    try:
        value = getattr(importlib.import_module(module_name), name)
    except (ImportError, AttributeError) as error:
        raise CardError(f"no code constant {path}") from error
    if not isinstance(value, int | float | str) or isinstance(value, bool):
        raise CardError(f"code constant {path} is not a number or text")
    file = module_name.replace(".", "/") + ".py"
    return value, f"constant `{name}` in {file}"
