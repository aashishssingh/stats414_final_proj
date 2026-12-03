"""Pokémon doubles fundamentals (poke-tactics): forced turn-1 Fake Out and Tailwind, Protect
recommendation, self-weakening move vetoes, support ranking, no early double switch, draft role
bonuses, Team Preview bring/leads, and the shorter system prompt."""

from __future__ import annotations

import time

import pytest

from agent.pokemon import battle
from agent.pokemon.calc import damage_range, make_mon
from agent.pokemon.data import move
from agent.pokemon.draft import card_roles, role_bonus, score_cards
from agent.pokemon.preview import bring_options, key_roles
from agent.pokemon_strategy import SYSTEM_PROMPT, PokemonStrategy
from altruagent import WithReasoning
from altruagent.models import GameState
from pokemon_fixtures import (BY_ID, CTX, FOE_NAMES, GARCH, INC, RILLA, URSH, card, doubles_raw, draft_raw,
                              inc_options, mv, rilla_options, state, summary)

TORN = summary("Tornadus", ["flying"], {"hp": 79, "atk": 115, "def": 70, "spa": 125, "spd": 80, "spe": 111})
GHOLD = summary("Gholdengo", ["steel", "ghost"], {"hp": 87, "atk": 60, "def": 95, "spa": 133, "spd": 91, "spe": 84})
FLUTTER = summary("Flutter Mane", ["ghost", "fairy"], {"hp": 55, "atk": 55, "def": 55, "spa": 135, "spd": 135, "spe": 135})
DRAGON = summary("Baxcalibur", ["dragon", "ice"], {"hp": 115, "atk": 145, "def": 92, "spa": 75, "spd": 86, "spe": 87})
KNOCK = {"type": "move", "move_id": "knockoff", "target": 1}
WOOD = {"type": "move", "move_id": "woodhammer", "target": 1}


@pytest.fixture(autouse=True)
def _forcing_on(monkeypatch):
    monkeypatch.setenv("POKEMON_FORCE_TACTICS", "1")


def strat():
    return PokemonStrategy(log=lambda _: None)


def decide(s, raw, slot_0, slot_1, reason="Model choice."):
    st = state(raw)
    s.observe(st, CTX)
    return s.review_action(WithReasoning({"type": "doubles_turn", "slot_0": slot_0, "slot_1": slot_1}, reason), st, CTX)


def events(s):
    return s.drain_events()


def board_of(raw, s=None):
    s = s or strat()
    st = state(raw)
    s.observe(st, CTX)
    return s.turn_tables(st)[0]


# -- 1. turn-1 Fake Out ---------------------------------------------------------------------


def test_turn1_fake_out_is_forced_on_the_bigger_threat_and_logged():
    s = strat()
    raw = doubles_raw(inc_options(), rilla_options())
    out = decide(s, raw, KNOCK, WOOD)
    want = battle.biggest_threat(board_of(raw))
    assert out.action["slot_0"] == {"type": "move", "move_id": "fakeout", "target": want}
    assert out.action["slot_1"] == WOOD  # the partner's choice is kept
    assert any(e.startswith("FAKE_OUT_FORCED: slot 0 incineroar") for e in events(s))


def test_fake_out_goes_to_a_lone_speed_control_setter():
    setter = summary("Garchomp", ["dragon", "ground"], GARCH["base_stats"], moves=["Tailwind", "Dragon Claw"])
    s = strat()
    out = decide(s, doubles_raw(inc_options(), rilla_options(), foes=(URSH, setter)), KNOCK, WOOD)
    assert out.action["slot_0"] == {"type": "move", "move_id": "fakeout", "target": 2}


def test_model_fake_out_choice_is_kept_and_not_logged():
    s = strat()
    mine = {"type": "move", "move_id": "fakeout", "target": 2}
    out = decide(s, doubles_raw(inc_options(), rilla_options()), mine, WOOD)
    assert out.action["slot_0"] == mine
    assert not any("FAKE_OUT_FORCED" in e for e in events(s))


@pytest.mark.parametrize("foes", [(GHOLD, FLUTTER)])
def test_no_forced_fake_out_into_ghost_types(foes):
    names = [(1, "opponent", "gholdengo"), (2, "opponent", "fluttermane")]
    opts = [mv("fakeout", "normal", "physical", 40, [1, 2], names), mv("knockoff", "dark", "physical", 65, [1, 2], names)]
    s = strat()
    out = decide(s, doubles_raw(opts, rilla_options(), foes=foes), KNOCK, WOOD)
    assert out.action["slot_0"] == KNOCK
    assert not any("FAKE_OUT_FORCED" in e for e in events(s))


def test_psychic_terrain_blocks_grounded_targets_but_not_flying_ones():
    s = strat()
    out = decide(s, doubles_raw(inc_options(), rilla_options(), fields=["psychicterrain"]), KNOCK, WOOD)
    assert out.action["slot_0"] == KNOCK  # both foes grounded

    s = strat()
    out = decide(s, doubles_raw(inc_options(), rilla_options(), foes=(URSH, TORN), fields=["psychicterrain"]), KNOCK, WOOD)
    assert out.action["slot_0"] == {"type": "move", "move_id": "fakeout", "target": 2}  # Tornadus flies


def test_inner_focus_covert_cloak_and_armor_tail_block_the_forced_fake_out():
    for extra in ({"ability": "Inner Focus"}, {"item": "Covert Cloak"}):
        foes = (summary("Urshifu-Rapid-Strike", ["fighting", "water"], URSH["base_stats"], **extra),
                summary("Garchomp", ["dragon", "ground"], GARCH["base_stats"], **extra))
        s = strat()
        assert decide(s, doubles_raw(inc_options(), rilla_options(), foes=foes), KNOCK, WOOD).action["slot_0"] == KNOCK
    armor = summary("Farigiraf", ["normal", "psychic"], {"hp": 120, "atk": 90, "def": 70, "spa": 110, "spd": 70, "spe": 60},
                    ability="Armor Tail")
    s = strat()
    assert decide(s, doubles_raw(inc_options(), rilla_options(), foes=(URSH, armor)), KNOCK, WOOD).action["slot_0"] == KNOCK


def test_no_forced_fake_out_after_the_first_turn_out_or_when_switched_off(monkeypatch):
    s = strat()
    decide(s, doubles_raw(inc_options(), rilla_options(), turn=1), {"type": "move", "move_id": "fakeout", "target": 1}, WOOD)
    assert decide(s, doubles_raw(inc_options(), rilla_options(), turn=2), KNOCK, WOOD).action["slot_0"] == KNOCK
    monkeypatch.setenv("POKEMON_FORCE_TACTICS", "0")
    s = strat()
    assert decide(s, doubles_raw(inc_options(), rilla_options()), KNOCK, WOOD).action["slot_0"] == KNOCK


# -- 2. Tailwind ----------------------------------------------------------------------------


def torn_options():
    return [mv("tailwind", "flying", "status", 0, []), mv("bleakwindstorm", "flying", "special", 100, [])]


def tw_raw(torn=TORN, turn=2, **extra):
    return doubles_raw(inc_options(), torn_options(), ours=(INC, torn), turn=turn, **extra)


BLEAK = {"type": "move", "move_id": "bleakwindstorm"}


def _after_turn_one(s, **extra):
    decide(s, tw_raw(turn=1, **extra), {"type": "move", "move_id": "fakeout", "target": 1}, BLEAK)
    events(s)


def test_tailwind_is_forced_when_not_up_and_logged():
    s = strat()
    _after_turn_one(s)
    out = decide(s, tw_raw(), KNOCK, BLEAK)
    assert out.action["slot_1"] == {"type": "move", "move_id": "tailwind"}
    assert any(e.startswith("TAILWIND_FORCED: slot 1 tornadus") for e in events(s))


def test_turn1_forces_fake_out_and_tailwind_together():
    s = strat()
    out = decide(s, tw_raw(turn=1), KNOCK, BLEAK)
    assert out.action["slot_0"]["move_id"] == "fakeout" and out.action["slot_1"] == {"type": "move", "move_id": "tailwind"}


@pytest.mark.parametrize("extra", [{"side_conditions": {"tailwind": 3}}, {"fields": ["trickroom"]}])
def test_no_tailwind_while_ours_or_trick_room_is_up(extra):
    s = strat()
    _after_turn_one(s)
    assert decide(s, tw_raw(**extra), KNOCK, BLEAK).action["slot_1"] == BLEAK


def test_tailwind_is_reset_once_it_expires():
    s = strat()
    _after_turn_one(s)
    decide(s, tw_raw(turn=2, side_conditions={"tailwind": 4}), KNOCK, BLEAK)
    assert decide(s, tw_raw(turn=6), KNOCK, BLEAK).action["slot_1"] == {"type": "move", "move_id": "tailwind"}


def test_no_forced_tailwind_into_a_likely_ko_unless_prankster():
    frail = summary("Tornadus", ["flying"], TORN["base_stats"], hp=0.05)
    s = strat()
    decide(s, tw_raw(torn=frail, turn=1), {"type": "move", "move_id": "fakeout", "target": 1}, BLEAK)
    assert decide(s, tw_raw(torn=frail), KNOCK, BLEAK).action["slot_1"] == BLEAK

    prankster = summary("Tornadus", ["flying"], TORN["base_stats"], hp=0.05, ability="Prankster")
    s = strat()
    decide(s, tw_raw(torn=prankster, turn=1), {"type": "move", "move_id": "fakeout", "target": 1}, BLEAK)
    assert decide(s, tw_raw(torn=prankster), KNOCK, BLEAK).action["slot_1"] == {"type": "move", "move_id": "tailwind"}


# -- 3. Protect recommendation --------------------------------------------------------------


def test_protect_recommended_for_a_slot_facing_a_likely_ko():
    weak = summary("Rillaboom", ["grass"], RILLA["base_stats"], hp=0.05)
    s = strat()
    st = state(doubles_raw(inc_options(), rilla_options(), ours=(INC, weak)))
    s.observe(st, CTX)
    ranked = s.prompt_context(st, CTX, "doubles_turn")["slot_1_options_ranked"]
    assert ranked[0].startswith("opt 2: protect") and "PROTECT RECOMMENDED" in ranked[0]


def test_no_protect_recommendation_after_protecting_last_turn():
    weak = summary("Rillaboom", ["grass"], RILLA["base_stats"], hp=0.05)
    s = strat()
    decide(s, doubles_raw(inc_options(), rilla_options(), ours=(INC, weak), turn=1), KNOCK, {"type": "move", "move_id": "protect"})
    st = state(doubles_raw(inc_options(), rilla_options(), ours=(INC, weak), turn=2))
    s.observe(st, CTX)
    ranked = s.prompt_context(st, CTX, "doubles_turn")["slot_1_options_ranked"]
    assert not any("PROTECT RECOMMENDED" in r for r in ranked)


# -- 4. self-weakening moves ----------------------------------------------------------------


def bax_options():
    return [mv("glaiverush", "dragon", "physical", 120, [1, 2], FOE_NAMES),
            mv("iceshard", "ice", "physical", 40, [1, 2], FOE_NAMES),
            mv("protect", "normal", "status", 0, [])]


def test_glaive_rush_two_turns_in_a_row_is_vetoed(monkeypatch):
    monkeypatch.setenv("POKEMON_FORCE_TACTICS", "0")
    s = strat()
    glaive = {"type": "move", "move_id": "glaiverush", "target": 2}
    first = decide(s, doubles_raw(inc_options(), bax_options(), ours=(INC, DRAGON), turn=1), KNOCK, glaive)
    assert first.action["slot_1"] == glaive
    second = decide(s, doubles_raw(inc_options(), bax_options(), ours=(INC, DRAGON), turn=2), KNOCK, glaive)
    assert second.action["slot_1"]["move_id"] != "glaiverush"
    assert any("glaiverush two turns in a row" in v for v in s.vetoes)


def _draco_board(spa_stage, foe_hp=1.0):
    me = summary("Dragapult", ["dragon", "ghost"], {"hp": 88, "atk": 120, "def": 75, "spa": 100, "spd": 75, "spe": 142},
                 boosts={"spa": spa_stage})
    foe = summary("Garchomp", ["dragon", "ground"], GARCH["base_stats"], hp=foe_hp)
    opts = [mv("dracometeor", "dragon", "special", 130, [1, 2], FOE_NAMES),
            mv("dragonpulse", "dragon", "special", 85, [1, 2], FOE_NAMES)]
    return doubles_raw(inc_options(), opts, ours=(INC, me), foes=(URSH, foe), turn=3)


def _slot1(raw):
    s = strat()
    st = state(raw)
    s.observe(st, CTX)
    return s.turn_tables(st)[1][1]


def test_draco_meteor_at_minus_two_is_demoted_below_the_alternative():
    rows = [r for r in _slot1(_draco_board(-2)) if r.target == 2]
    assert rows[0].move_id == "dragonpulse" and "demoted" in next(r for r in rows if r.move_id == "dracometeor").text
    fresh = [r for r in _slot1(_draco_board(0)) if r.target == 2]
    assert fresh[0].move_id == "dracometeor"  # no demotion at +0


def test_draco_meteor_stays_when_it_is_the_only_likely_ko():
    me = make_mon(summary("Dragapult", ["dragon", "ghost"], {"hp": 88, "atk": 120, "def": 75, "spa": 100, "spd": 75,
                                                                  "spe": 142}, boosts={"spa": -2}))
    foe = make_mon(GARCH)
    draco_low = damage_range(me, foe, move("dracometeor"))[0]
    pulse_high = damage_range(me, foe, move("dragonpulse"))[1]
    assert draco_low > pulse_high
    hp = (draco_low + pulse_high) / 2 / 100  # Draco KOs, Dragon Pulse doesn't
    rows = _slot1(_draco_board(-2, foe_hp=hp))
    draco = next(r for r in rows if r.move_id == "dracometeor" and r.target == 2)
    assert draco.ko == "likely" and "demoted" not in draco.text


def test_close_combat_is_vetoed_when_another_move_does_80_percent_of_it(monkeypatch):
    monkeypatch.setenv("POKEMON_FORCE_TACTICS", "0")
    opts = [mv("closecombat", "fighting", "physical", 120, [1, 2], FOE_NAMES),
            mv("woodhammer", "grass", "physical", 120, [1, 2], FOE_NAMES)]
    s = strat()
    out = decide(s, doubles_raw(inc_options(), opts, turn=2), KNOCK, {"type": "move", "move_id": "closecombat", "target": 1})
    assert out.action["slot_1"]["move_id"] == "woodhammer"
    assert any("closecombat" in v for v in s.vetoes)

    weak_alt = [mv("closecombat", "fighting", "physical", 120, [1, 2], FOE_NAMES),
                mv("tackle", "normal", "physical", 40, [1, 2], FOE_NAMES)]
    s = strat()
    cc = {"type": "move", "move_id": "closecombat", "target": 2}
    assert decide(s, doubles_raw(inc_options(), weak_alt, turn=2), KNOCK, cc).action["slot_1"] == cc


# -- 5. support moves -----------------------------------------------------------------------


def test_follow_me_is_preferred_while_the_partner_sets_tailwind():
    indeedee = summary("Indeedee-F", ["psychic", "normal"], {"hp": 70, "atk": 55, "def": 65, "spa": 95, "spd": 105, "spe": 85},
                       moves=["Follow Me", "Psychic"])
    torn = summary("Tornadus", ["flying"], TORN["base_stats"], moves=["Tailwind", "Bleakwind Storm"])
    opts = [mv("followme", "normal", "status", 0, []), mv("psychic", "psychic", "special", 90, [1, 2], FOE_NAMES)]
    rows = _slot0(doubles_raw(opts, torn_options(), ours=(indeedee, torn), turn=2))
    assert rows[0].move_id == "followme" and "REDIRECT" in rows[0].text


def _slot0(raw):
    s = strat()
    st = state(raw)
    s.observe(st, CTX)
    return s.turn_tables(st)[1][0]


def test_spore_ranks_high_on_the_biggest_threat_and_not_on_grass_types():
    opts = [mv("spore", "grass", "status", 0, [1, 2], FOE_NAMES), mv("pollenpuff", "bug", "special", 90, [1, 2], FOE_NAMES)]
    amoon = summary("Amoonguss", ["grass", "poison"], {"hp": 114, "atk": 85, "def": 70, "spa": 85, "spd": 80, "spe": 30})
    raw = doubles_raw(opts, rilla_options(), ours=(amoon, RILLA), turn=2)
    rows = _slot0(raw)
    want = battle.biggest_threat(board_of(raw))
    assert rows[0].move_id == "spore" and rows[0].target == want
    grass = summary("Rillaboom", ["grass"], RILLA["base_stats"])
    rows = _slot0(doubles_raw(opts, rilla_options(), ours=(amoon, RILLA), foes=(grass, grass), turn=2))
    assert all("no effect" in r.text for r in rows if r.move_id == "spore")


def test_will_o_wisp_ranks_on_physical_attackers_only():
    opts = [mv("willowisp", "fire", "status", 0, [1, 2], [(1, "opponent", "urshifu"), (2, "opponent", "gholdengo")])]
    rows = _slot0(doubles_raw(opts, rilla_options(), foes=(URSH, GHOLD), turn=2))
    by_target = {r.target: r.score for r in rows if r.move_id == "willowisp"}
    assert by_target[1] > by_target[2]


# -- 6. switching ---------------------------------------------------------------------------


def test_no_double_switch_unless_both_slots_face_a_likely_ko(monkeypatch):
    monkeypatch.setenv("POKEMON_FORCE_TACTICS", "0")
    s = strat()
    inc_sw = {"type": "switch", "species": "Amoonguss"}
    rilla = rilla_options() + [{"type": "switch", "species": "Tornadus"}]
    out = decide(s, doubles_raw(inc_options(), rilla, turn=2), inc_sw, {"type": "switch", "species": "Tornadus"})
    assert [out.action[f"slot_{i}"]["type"] for i in (0, 1)].count("switch") == 1
    assert any("double switch" in v for v in s.vetoes)

    weak = [summary("Incineroar", ["fire", "dark"], INC["base_stats"], hp=0.03),
            summary("Rillaboom", ["grass"], RILLA["base_stats"], hp=0.03)]
    s = strat()
    out = decide(s, doubles_raw(inc_options(), rilla, ours=tuple(weak), turn=2), inc_sw, {"type": "switch", "species": "Tornadus"})
    assert out.action["slot_0"] == inc_sw and out.action["slot_1"] == {"type": "switch", "species": "Tornadus"}


def test_switching_ranks_below_protect_when_threatened():
    weak = summary("Rillaboom", ["grass"], RILLA["base_stats"], hp=0.05)
    rows = _slot1(doubles_raw(inc_options(), rilla_options(), ours=(INC, weak), turn=2))
    protect = next(r for r in rows if r.move_id == "protect")
    assert all(protect.score > r.score for r in rows if r.kind == "switch")


# -- 7. draft -------------------------------------------------------------------------------


def mon(card_id):
    return make_mon(None, BY_ID[card_id])


def test_draft_roles_come_from_the_cards_moves_and_ability():
    assert {"TAILWIND", "PRIORITY_TAILWIND"} <= card_roles(mon("vgc-tornadus"))
    assert {"FAKE_OUT", "INTIMIDATE"} <= card_roles(mon("vgc-incineroar"))
    assert {"SPORE", "REDIRECTION"} <= card_roles(mon("vgc-amoonguss"))
    assert "SPREAD" in card_roles(mon("vgc-garchomp")) and "STRONG_ABILITY" in card_roles(mon("vgc-urshifu-rapid-strike"))


def test_role_bonus_is_big_for_prankster_tailwind_and_drops_once_filled():
    torn, inc, rilla = mon("vgc-tornadus"), mon("vgc-incineroar"), mon("vgc-rillaboom")
    assert role_bonus(torn, [])[0] >= 0.30
    assert role_bonus(torn, [torn])[0] < 0.1
    assert role_bonus(rilla, [])[0] > role_bonus(rilla, [inc])[0]  # Fake Out already covered


def test_dondozo_without_tatsugiri_and_trick_room_cards_are_penalized():
    dozo = make_mon(None, card("x-dozo", "Dondozo", "Leftovers", "Unaware", "Impish", {}, ["Wave Crash", "Protect"]))
    tatsu = make_mon(None, card("x-tatsu", "Tatsugiri", "Choice Scarf", "Commander", "Timid", {}, ["Draco Meteor"]))
    assert role_bonus(dozo, [])[0] < 0 and role_bonus(dozo, [tatsu])[0] >= 0
    tr = make_mon(None, card("x-tr", "Hatterene", "Life Orb", "Magic Bounce", "Quiet", {}, ["Trick Room", "Psychic"]))
    assert role_bonus(tr, [])[0] < 0


def test_draft_ranking_takes_the_tailwind_setter_and_still_denies():
    pool = [c for k, c in BY_ID.items() if k != "vgc-incineroar"]
    top = score_cards(pool, [BY_ID["vgc-incineroar"]], [BY_ID["vgc-rillaboom"]])[0]
    assert top.card_id == "vgc-tornadus" and "Tailwind" in top.reason
    pool = [BY_ID[c] for c in ("vgc-tornadus", "vgc-flutter-mane", "vgc-gholdengo")]
    # our Tailwind is covered and the opponent lacks one: denial still favours taking Tornadus
    ours = [BY_ID["vgc-incineroar"], {**BY_ID["vgc-tornadus"], "card_id": "our-torn"}]
    scored = {c.card_id: c for c in score_cards(pool, ours, [BY_ID["vgc-urshifu-rapid-strike"]])}
    assert scored["vgc-tornadus"].parts["denial"] == 1.0


# -- 8. Team Preview ------------------------------------------------------------------------


SIX = ["vgc-incineroar", "vgc-tornadus", "vgc-urshifu-rapid-strike", "vgc-flutter-mane", "vgc-gholdengo", "vgc-garchomp"]
THEIRS = ["vgc-rillaboom", "vgc-amoonguss", "vgc-landorus-therian"]


def test_preview_brings_and_leads_tailwind_setter_with_fake_out_user():
    ours, theirs = [mon(c) for c in SIX], [mon(c) for c in THEIRS]
    setter, fake_out = key_roles(ours)
    assert (setter.species, fake_out.species) == ("tornadus", "incineroar")
    for option in bring_options(ours, theirs):
        assert {"tornadus", "incineroar"} <= set(option["bring"])
        assert set(option["leads"]) == {"tornadus", "incineroar"}


def test_preview_without_a_setter_leads_fake_out_with_the_spread_attacker():
    ours = [mon(c) for c in SIX if c != "vgc-tornadus"] + [mon("vgc-amoonguss")]
    best = bring_options(ours, [mon(c) for c in THEIRS])[0]
    assert best["leads"][0] == "incineroar"
    assert best["leads"][1] in {"garchomp", "gholdengo", "fluttermane"}  # spread attackers


def _preview_raw():
    roster = [BY_ID[c]["species"] for c in SIX]
    return {
        "session_id": "pk", "game_type": "pokemon_vgc_doubles_draft", "status": "in_progress", "phase": "team_preview",
        "state_version": 9, "is_terminal": False, "is_current_actor": True,
        "observation": {"phase": "team_preview", "your_roster": [{"species": n} for n in roster],
                        "opponent_roster": [{"species": BY_ID[c]["species"]} for c in THEIRS]},
        "legal_actions": {"session_id": "pk", "state_version": 9, "actions": [
            {"action_id": "select_lineup", "label": "select_lineup", "input": {"action_id": "select_lineup",
             "action": {"type": "select_lineup", "roster": roster, "bring_count": 4}}}]},
    }


def test_a_lineup_without_our_setter_is_replaced_and_logged():
    s = strat()
    s.observe(state(draft_raw()), CTX)
    st = state(_preview_raw())
    s.observe(st, CTX)
    lineup = {"type": "select_lineup", "bring": ["Incineroar", "Urshifu-Rapid-Strike", "Flutter Mane", "Garchomp"],
              "leads": ["Urshifu-Rapid-Strike", "Flutter Mane"]}
    out = s.review_action(WithReasoning(lineup, "Model choice."), st, CTX)
    assert {"Tornadus", "Incineroar"} <= set(out.action["bring"]) and set(out.action["leads"]) == {"Tornadus", "Incineroar"}
    assert any(e.startswith("LINEUP_ROLES: Tailwind setter tornadus not brought") for e in events(s))
    good = {"type": "select_lineup", "bring": ["Incineroar", "Tornadus", "Flutter Mane", "Garchomp"],
            "leads": ["Tornadus", "Incineroar"]}
    assert s.review_action(WithReasoning(good, "Model choice."), st, CTX).action == good


# -- 9. prompt, speed, never raising ---------------------------------------------------------


def test_system_prompt_is_the_short_game_plan():
    for line in ("Turn 1: Fake Out the biggest threat and set Tailwind.", "Then focus both attacks on one foe.",
                 "Protect a slot that is about to be KO'd.", "Don't repeat self-weakening moves."):
        assert line in SYSTEM_PROMPT
    assert len(SYSTEM_PROMPT.split()) < 120


def test_review_is_fast_and_force_tactics_never_raises():
    s = strat()
    raw = doubles_raw(inc_options(), rilla_options())
    start = time.perf_counter()
    for _ in range(5):
        decide(s, raw, KNOCK, WOOD)
    assert (time.perf_counter() - start) / 5 < 0.2
    payload = {"type": "doubles_turn", "slot_0": KNOCK, "slot_1": WOOD}
    assert s._force_tactics(payload, None, None) == payload  # garbage in: payload back, no raise
