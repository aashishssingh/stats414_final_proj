"""Juan's PRs #1/#2, reworked: the single-legal-target fix lives in agent/ (examples/ untouched)
and is logged; the villager day-1 line asks ONE quiet player and keeps the "quiet alone" guard."""

from __future__ import annotations

import json
import time

import httpx

from agent.decision_log import DecisionLog
from agent.llm_config import TeamConfig
from agent.openai_client import RobustOpenAIProvider
from agent.pokemon.targets import fix_single_targets
from agent.team_agent import TeamAgent
from agent.werewolf import prompts
from altruagent import DecisionContext
from altruagent.models import GameState

POKEMON = DecisionContext(session_id="pk-t", tournament_id="t1", game_type="pokemon_vgc_doubles_draft",
                          agent_id="a", seat_position=0)


def _move(move_id, targets):
    return {"type": "move", "move_id": move_id, "base_power": 75, "category": "physical", "move_type": "rock",
            "current_pp": 10, "accuracy": 90, "targets": targets}


OPTIONS = [[_move("rockslide", [0]), _move("flareblitz", [1, 2])], [{"type": "pass"}]]


def _state():
    slots = [
        {"slot": 0, "board_position": -1, "active": {"species": "Tyranitar"}, "force_switch": False, "options": OPTIONS[0]},
        {"slot": 1, "board_position": -2, "active": {"species": "Rillaboom"}, "force_switch": False, "options": OPTIONS[1]},
    ]
    template = {"type": "doubles_turn", "slots": slots, "target_legend": {"1": "opp A"}, "instructions": "One per slot."}
    return GameState.from_mcp_state({
        "session_id": "pk-t", "game_type": "pokemon_vgc_doubles_draft", "status": "in_progress", "phase": "moving",
        "is_current_actor": True, "is_terminal": False, "state_version": 3, "observation": {"is_doubles": True},
        "legal_actions": {"session_id": "pk-t", "state_version": 3, "actions": [
            {"action_id": "doubles_turn", "label": "doubles_turn", "input": {"action_id": "doubles_turn", "action": template}}
        ]},
    })


def _reply(slot_0):
    content = {"slot_0": slot_0, "slot_1": {"option": 0, "target": None}, "reasoning_summary": "ok"}
    return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(content)}}],
                                     "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}})


def _run(tmp_path, *replies):
    requests, queue, lines = [], list(replies), []

    def handler(request):
        requests.append(request)
        return queue.pop(0)

    provider = RobustOpenAIProvider("sk-test-fake", "gpt-test", base_url="https://openai.example.test/v1",
                                    transport=httpx.MockTransport(handler))
    agent = TeamAgent(provider, config=TeamConfig(), decision_log=DecisionLog(tmp_path, log=lines.append),
                      strategies={}, log=lines.append, sleep=lambda s: None)
    decision = agent.choose_action(_state(), POKEMON)
    records = [json.loads(x) for x in (tmp_path / "pk-t.jsonl").read_text().splitlines()]
    return decision, requests, records, lines


def test_wrong_target_on_single_target_move_is_fixed_without_a_retry_and_logged(tmp_path):
    decision, requests, records, lines = _run(tmp_path, _reply({"option": 0, "target": 2}))
    assert decision.action["slot_0"] == {"type": "move", "move_id": "rockslide", "target": 0}
    assert len(requests) == 1
    assert any(e.startswith("TARGET_FIXED: slot_0 rockslide target 2 -> 0") for e in records[-1]["events"])
    assert any("TARGET_FIXED" in line for line in lines)


def test_correct_target_is_untouched_and_not_logged(tmp_path):
    decision, requests, records, _ = _run(tmp_path, _reply({"option": 0, "target": 0}))
    assert decision.action["slot_0"]["target"] == 0 and len(requests) == 1
    assert not any("TARGET_FIXED" in e for e in records[-1]["events"])


def test_multi_target_move_still_needs_the_model_to_pick_a_legal_target(tmp_path):
    decision, requests, records, _ = _run(tmp_path, _reply({"option": 1, "target": 0}), _reply({"option": 1, "target": 2}))
    assert decision.action["slot_0"] == {"type": "move", "move_id": "flareblitz", "target": 2}
    assert len(requests) == 2  # the model, not code, chooses among several targets
    assert not any("TARGET_FIXED" in e for e in records[-1]["events"])


def test_fix_never_raises_and_is_fast_on_junk():
    start = time.perf_counter()
    for junk in (None, "x", {"slot_0": "x"}, {"slot_0": {"option": True}}, {"slot_0": {"option": 99}}):
        assert fix_single_targets(junk, OPTIONS)[1] == []
    assert fix_single_targets({"slot_0": {"option": 0, "target": 1}}, [[{"type": "move"}]])[1] == []
    assert fix_single_targets({"slot_0": {"option": 0}}, None) == ({"slot_0": {"option": 0}}, [])
    assert time.perf_counter() - start < 0.2


def test_villager_day1_line_asks_one_quiet_player_and_keeps_the_quiet_guard():
    text = " ".join(prompts.VILLAGER.split())
    assert "ask one quiet player a question" in text
    assert "quiet alone is no reason to vote" in text
    assert "When evidence is weak, vote" in text
