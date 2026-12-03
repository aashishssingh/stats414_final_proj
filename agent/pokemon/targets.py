"""Doubles-turn target fix, kept out of ``examples/``.

When a chosen move has exactly one legal target, the model's ``target`` is
replaced with that target before the course adapter validates the answer.
Before, a wrong target raised ``InvalidChoice`` and cost a whole extra model
call. The model still picks the move; code only fills in the one legal target.
Each fix is reported through ``on_fix`` so it lands in the decision log.
"""

from __future__ import annotations

from typing import Any, Callable

from altruagent import GameState
from altruagent.models import LegalAction
from examples.llm.base import Choice
from examples.llm.pokemon import doubles_choice


def _slot_options(action: LegalAction) -> list[list[dict]]:
    slots = sorted(action.input["action"]["slots"], key=lambda slot: slot.get("slot", 0))
    return [slot["options"] for slot in slots]


def fix_single_targets(answer: Any, options: list[list[dict]]) -> tuple[Any, list[str]]:
    """Return (answer with single-target moves filled in, one note per fix).

    Never raises: anything unexpected leaves the answer unchanged, and the
    adapter's own validation then decides.
    """
    notes: list[str] = []
    try:
        if not isinstance(answer, dict):
            return answer, notes
        fixed = dict(answer)
        for number, slot_options in enumerate(options):
            key = f"slot_{number}"
            slot = fixed.get(key)
            if not isinstance(slot, dict):
                continue
            index = slot.get("option")
            if not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < len(slot_options):
                continue
            option = slot_options[index]
            targets = option.get("targets") or []
            if option.get("type") != "move" or len(targets) != 1:
                continue
            given, only = slot.get("target"), targets[0]
            if isinstance(given, bool) or given != only:
                fixed[key] = {**slot, "target": only}
                notes.append(f"TARGET_FIXED: {key} {option.get('move_id')} target {given!r} -> {only!r} (only legal target)")
        return fixed, notes
    except Exception:  # noqa: BLE001 - never break a decision over this fix
        return answer, []


def single_target_doubles_choice(
    action: LegalAction, state: GameState, *, on_fix: Callable[[str], None] | None = None
) -> Choice:
    """``examples.llm.pokemon.doubles_choice`` with the single-target fix in front of ``build``."""
    choice = doubles_choice(action, state)
    try:
        options = _slot_options(action)
    except Exception:  # noqa: BLE001 - malformed template: let the course adapter handle it
        return choice
    original_build = choice.build

    def build(answer: dict) -> Any:
        fixed, notes = fix_single_targets(answer, options)
        value = original_build(fixed)
        for note in notes:  # only report fixes that were actually played
            if on_fix is not None:
                try:
                    on_fix(note)
                except Exception:  # noqa: BLE001
                    pass
        return value

    choice.build = build
    return choice
