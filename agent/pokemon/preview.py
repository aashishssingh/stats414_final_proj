"""Team Preview: a 6x6 matchup matrix and the best bring-4 options.

Pair value v(ours, theirs) = min(our best hit %, 100) - min(their best hit %, 100)
+ 10 if we are faster. A bring-4 option scores the mean over their six of our
best pair value, + 8 per team role covered, - 25 per type that 3 of the 4 are
weak to, - 15 per weakness the two back Pokémon share; options where all 4
share a weakness are dropped. Our Tailwind setter and Fake Out user are always
brought (when we have them) and lead together.
"""

from __future__ import annotations

from itertools import combinations

from agent.pokemon.calc import Mon, best_attack, effective_speed, roles, type_multiplier
from agent.pokemon.data import TYPES


def pair(ours: Mon, theirs: Mon) -> dict:
    deal = best_attack(ours, theirs)
    take = best_attack(theirs, ours)
    faster = effective_speed(ours) > effective_speed(theirs)
    value = min((deal[0] + deal[1]) / 2, 100) - min((take[0] + take[1]) / 2, 100) + (10 if faster else 0)
    return {"deal": deal, "take": take, "faster": faster, "value": value}


def matrix(ours: list[Mon], theirs: list[Mon]) -> list[str]:
    rows = []
    for u in ours:
        cells = []
        for t in theirs:
            p = pair(u, t)
            cells.append(f"vs {t.species}: deal {p['deal'][0]:.0f}-{p['deal'][1]:.0f}%, take "
                         f"{p['take'][0]:.0f}-{p['take'][1]:.0f}%, {'faster' if p['faster'] else 'slower'}")
        rows.append(f"{u.species}: " + "; ".join(cells))
    return rows


def _shared_weakness(team: list[Mon]) -> tuple[int, list[str]]:
    worst, types = 0, []
    for t in TYPES:
        weak = sum(1 for m in team if type_multiplier(t, m) > 1)
        if weak >= 3:
            types.append(t)
        worst = max(worst, weak)
    return worst, types


def key_roles(team: list[Mon]) -> tuple[Mon | None, Mon | None]:
    """(Tailwind setter, Fake Out user): Prankster / Gale Wings setters and Intimidate Fake Out users first."""
    setters = [m for m in team if any(mv.id == "tailwind" for mv in m.moves)]
    setter = max(setters, key=lambda m: m.ability in ("prankster", "galewings"), default=None)
    users = [m for m in team if any(mv.id == "fakeout" for mv in m.moves) and m is not setter]
    fake_out = max(users, key=lambda m: m.ability == "intimidate", default=None)
    return setter, fake_out


def _attack(m: Mon, theirs: list[Mon]) -> float:
    return sum(pair(m, t)["deal"][1] for t in theirs)


def suggest_leads(team: list[Mon], theirs: list[Mon]) -> list[Mon]:
    """Tailwind setter + Fake Out user; else Fake Out + the strongest spread attacker; else setter + attacker."""
    by_attack = sorted(team, key=lambda m: -_attack(m, theirs))
    setter, fake_out = key_roles(team)
    if setter and fake_out:
        return [fake_out, setter]
    if fake_out:
        spread = [m for m in by_attack if m is not fake_out and "SPREAD" in roles(m)]
        partner = spread[0] if spread else next(m for m in by_attack if m is not fake_out)
        return [fake_out, partner]
    if setter:
        return [setter, next(m for m in by_attack if m is not setter)]
    return by_attack[:2]


def _shared(a: Mon, b: Mon) -> list[str]:
    return [t for t in TYPES if type_multiplier(t, a) > 1 and type_multiplier(t, b) > 1]


def bring_options(ours: list[Mon], theirs: list[Mon], top: int = 3) -> list[dict]:
    """Always bring our Tailwind setter and Fake Out user (when we have them) and lead with them."""
    if len(ours) < 4:
        return []
    values = {(u.species, t.species): pair(u, t)["value"] for u in ours for t in theirs}
    must_all = [m for m in key_roles(ours) if m is not None]
    options: list[dict] = []
    for must in (must_all, []):  # drop the must-bring rule only if no legal bring-4 keeps it
        if options:
            break
        _collect(ours, theirs, values, must, options)
    return sorted(options, key=lambda o: -o["score"])[:top]


def _collect(ours: list[Mon], theirs: list[Mon], values: dict, must: list[Mon], options: list[dict]) -> None:
    for combo in combinations(ours, 4):
        team = list(combo)
        if any(m not in team for m in must):
            continue
        worst, weak_types = _shared_weakness(team)
        if worst == 4:
            continue  # never bring four with a common weakness
        coverage = sum(max(values[(u.species, t.species)] for u in team) for t in theirs) / max(1, len(theirs))
        team_roles = set().union(*(roles(m) for m in team))
        leads = suggest_leads(team, theirs) if theirs else team[:2]
        back = [m for m in team if m not in leads]
        back_shared = _shared(*back) if len(back) == 2 else []
        score = coverage + 8 * len(team_roles) - 25 * len(weak_types) - 15 * len(back_shared)
        options.append({"bring": [m.species for m in team], "leads": [m.species for m in leads], "score": round(score, 1),
                        "roles": sorted(team_roles), "shared_weakness": weak_types})
