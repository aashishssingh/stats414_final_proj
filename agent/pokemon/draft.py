"""Snake-draft card scoring.

    score = 0.35 raw power + 0.25 team fit + 0.20 matchup + 0.20 denial

each part min-max normalized over the cards we may legally pick right now:

- raw power: best STAB move power x the matching attacking stat (/100), plus speed.
- team fit: covers types our roster is weak to (2+ members weak), keeps a
  physical/special mix, adds roles we lack (Fake Out, Intimidate, speed
  control, spread attacker, redirection).
- matchup: super-effective hits on the opponent's drafted Pokémon, and
  resistances to their STAB types.
- denial: the team fit (and role bonus) this card would give the OPPONENT's roster.

plus a role bonus (not normalized) from the card's actual moves and ability: Prankster /
Gale Wings Tailwind, Tailwind, Fake Out, Intimidate, Spore, Follow Me / Rage Powder, spread
attacks, Unseen Fist / Beads or Sword of Ruin. A role's bonus drops once our roster has it.
Dondozo without Tatsugiri and Trick Room cards are penalized.
"""

from __future__ import annotations

from dataclasses import dataclass

from agent.pokemon.calc import Mon, make_mon, roles, stat, type_multiplier
from agent.pokemon.data import TYPES

WEIGHTS = {"power": 0.35, "fit": 0.25, "matchup": 0.20, "denial": 0.20}
ROLE_NAMES = {"FAKE_OUT": "Fake Out", "INTIMIDATE": "Intimidate", "SPEED_CONTROL": "speed control",
              "SPREAD": "spread attacks", "REDIRECTION": "redirection"}


@dataclass
class CardScore:
    card_id: str
    species: str
    score: float
    parts: dict[str, float]
    reason: str


def raw_power(mon: Mon) -> float:
    best = 0.0
    for mv in mon.moves:
        if not mv.damaging:
            continue
        attack = stat(mon, "atk" if mv.category == "physical" else "spa")
        power = mv.power * (1.0 if mv.type in mon.types else 1 / 1.5)
        best = max(best, power * attack / 100)
    return best + stat(mon, "spe")


def _main_category(mon: Mon) -> str | None:
    damaging = [m for m in mon.moves if m.damaging]
    if not damaging:
        return None
    physical = sum(1 for m in damaging if m.category == "physical")
    return "physical" if physical * 2 >= len(damaging) else "special"


def team_fit(mon: Mon, roster: list[Mon]) -> tuple[float, list[str]]:
    notes: list[str] = []
    fit = 0.0
    weak_types = [t for t in TYPES if sum(1 for m in roster if type_multiplier(t, m) > 1) >= 2]
    covers = [t for t in weak_types if type_multiplier(t, mon) < 1]
    if covers:
        fit += len(covers)
        notes.append("resists our " + "/".join(t.title() for t in covers[:2]) + " weakness")
    cats = [_main_category(m) for m in roster]
    mine = _main_category(mon)
    if mine and (not roster or cats.count(mine) < cats.count("special" if mine == "physical" else "physical")):
        fit += 1
        notes.append(f"adds a {mine} attacker")
    new_roles = roles(mon) - set().union(*(roles(m) for m in roster)) if roster else roles(mon)
    if new_roles:
        fit += len(new_roles)
        notes.append("adds " + ", ".join(ROLE_NAMES[r] for r in sorted(new_roles)))
    return fit, notes


def matchup(mon: Mon, opponents: list[Mon]) -> tuple[float, list[str]]:
    if not opponents:
        return 0.0, []
    total, hits = 0.0, []
    for opp in opponents:
        if any(m.damaging and type_multiplier(m.type, opp) >= 2 for m in mon.moves):
            total += 1
            hits.append(opp.species)
        stabs = opp.types or []
        total += sum(1 for t in stabs if type_multiplier(t, mon) < 1) / max(1, len(stabs))
    notes = [f"hits {', '.join(hits[:2])} super-effectively"] if hits else []
    return total, notes


SPREAD_ATTACKS = {"heatwave", "rockslide", "makeitrain", "dazzlinggleam", "earthquake"}
STRONG_ABILITIES = {"unseenfist", "beadsofruin", "swordofruin"}


def _ids(mon: Mon) -> set[str]:
    return {m.id for m in mon.moves}


def card_roles(mon: Mon) -> set[str]:
    """Roles from the card's actual moves and ability."""
    moves, out = _ids(mon), set()
    if "tailwind" in moves:
        out.add("TAILWIND")
        if mon.ability in ("prankster", "galewings"):
            out.add("PRIORITY_TAILWIND")
    if "fakeout" in moves:
        out.add("FAKE_OUT")
    if mon.ability == "intimidate":
        out.add("INTIMIDATE")
    if "spore" in moves:
        out.add("SPORE")
    if moves & {"followme", "ragepowder"}:
        out.add("REDIRECTION")
    if moves & SPREAD_ATTACKS:
        out.add("SPREAD")
    if mon.ability in STRONG_ABILITIES:
        out.add("STRONG_ABILITY")
    return out


# (bonus while the roster lacks the role, bonus once it already has one)
ROLE_BONUS = {
    "PRIORITY_TAILWIND": (0.30, 0.04),
    "TAILWIND": (0.18, 0.02),
    "FAKE_OUT": (0.18, 0.02),
    "INTIMIDATE": (0.12, 0.04),
    "SPORE": (0.08, 0.01),
    "REDIRECTION": (0.08, 0.01),
    "SPREAD": (0.06, 0.03),
    "STRONG_ABILITY": (0.08, 0.08),
}
ROLE_LABELS = {"PRIORITY_TAILWIND": "Prankster/Gale Wings Tailwind", "TAILWIND": "Tailwind", "FAKE_OUT": "Fake Out",
               "INTIMIDATE": "Intimidate", "SPORE": "Spore", "REDIRECTION": "Follow Me/Rage Powder",
               "SPREAD": "spread attack", "STRONG_ABILITY": "strong ability"}


def role_bonus(mon: Mon, roster: list[Mon]) -> tuple[float, list[str]]:
    """Target team: 1 Fake Out user + 1 Tailwind setter + 2-3 attackers + Intimidate; a filled role's bonus drops."""
    have: set[str] = set().union(*(card_roles(m) for m in roster)) if roster else set()
    mine = card_roles(mon)
    bonus, notes = 0.0, []
    for role in mine:
        if role == "TAILWIND" and "PRIORITY_TAILWIND" in mine:
            continue  # counted once, as the stronger role
        missing, filled = ROLE_BONUS[role]
        filled_already = role in have or (role == "PRIORITY_TAILWIND" and "TAILWIND" in have)
        bonus += filled if filled_already else missing
        if not filled_already and missing >= 0.08:
            notes.append(ROLE_LABELS[role])
    species = {m.species for m in roster}
    if mon.species == "dondozo" and "tatsugiri" not in species:
        bonus -= 0.25
        notes.append("Dondozo without Tatsugiri")
    slow_attacker = mon.base.get("spe", 80) <= 35 and mon.species != "dondozo" \
        and not mine & {"SPORE", "REDIRECTION", "FAKE_OUT", "INTIMIDATE"}
    if "trickroom" in _ids(mon) or slow_attacker:
        bonus -= 0.15
        notes.append("Trick Room card")
    return bonus, notes


def _normalize(values: list[float]) -> list[float]:
    lo, hi = min(values), max(values)
    return [0.5 if hi == lo else (v - lo) / (hi - lo) for v in values]


def score_cards(candidates: list[dict], our_cards: list[dict], their_cards: list[dict]) -> list[CardScore]:
    """Rank the legal cards (dicts with card_id, species, item, ability, nature, evs, moves)."""
    if not candidates:
        return []
    ours = [make_mon(None, c) for c in our_cards]
    theirs = [make_mon(None, c) for c in their_cards]
    mons = [make_mon(None, c) for c in candidates]
    power = [raw_power(m) for m in mons]
    fits = [team_fit(m, ours) for m in mons]
    matches = [matchup(m, theirs) for m in mons]
    denials = [team_fit(m, theirs)[0] + 5 * max(0.0, role_bonus(m, theirs)[0]) for m in mons]
    bonuses = [role_bonus(m, ours) for m in mons]
    parts = {
        "power": _normalize(power),
        "fit": _normalize([f for f, _ in fits]),
        "matchup": _normalize([m for m, _ in matches]),
        "denial": _normalize(denials),
    }
    out = []
    for i, card in enumerate(candidates):
        p = {k: parts[k][i] for k in parts}
        total = sum(WEIGHTS[k] * p[k] for k in WEIGHTS) + bonuses[i][0]
        p["roles"] = round(bonuses[i][0], 3)
        notes = [f"role: {', '.join(bonuses[i][1])}"] if bonuses[i][1] else []
        if p["power"] >= 0.7:
            best = max((m for m in mons[i].moves if m.damaging), key=lambda m: m.power, default=None)
            notes.append("strong attacker" + (f" ({best.id})" if best else ""))
        notes += fits[i][1] + matches[i][1]
        if p["denial"] >= 0.7 and their_cards:
            notes.append("would complete their team")
        out.append(CardScore(card.get("card_id", "?"), str(card.get("species", "?")), total, p,
                             "; ".join(notes[:3]) or "solid all-rounder"))
    return sorted(out, key=lambda c: (-c.score, c.card_id))
