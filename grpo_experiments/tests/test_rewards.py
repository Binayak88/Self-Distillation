"""Reward functions reuse the repo evaluators; checked on known examples."""
import rl_rewards as R

GOLD = [{"Action": "sendHttpRequest", "Action_Input": '{"method": "POST", "url": "u"}'}]


def test_tooluse_correct_and_key_order_insensitive():
    out = 'I will call it.\nAction: sendHttpRequest\nAction Input: {"url": "u", "method": "POST"}'
    assert R.tooluse_reward(out, GOLD) == 1.0


def test_tooluse_wrong_action_or_args():
    assert R.tooluse_reward('Action: other\nAction Input: {"method": "POST", "url": "u"}', GOLD) == 0.0
    assert R.tooluse_reward('Action: sendHttpRequest\nAction Input: {"method": "GET", "url": "u"}', GOLD) == 0.0
    assert R.tooluse_reward("no tool call at all", GOLD) == 0.0


def test_tooluse_multi_action_order_insensitive():
    gold = [{"Action": "a", "Action_Input": '{"x": 1}'}, {"Action": "b", "Action_Input": '{"y": 2}'}]
    out = 'Action: b\nAction Input: {"y": 2}\nAction: a\nAction Input: {"x": 1}'
    assert R.tooluse_reward(out, gold) == 1.0


def test_science_xml_and_fallback():
    assert R.science_reward("<reasoning>x</reasoning>\n<answer>\nB\n</answer>", "B") == 1.0
    assert R.science_reward("<answer>C</answer>", "B") == 0.0
    assert R.science_reward("so the result is D", "D") == 1.0     # repo fallback: last capital A-D
    assert R.science_reward("", "A") == 0.0


def test_gold_from_demo_and_dispatch():
    assert R.science_gold_from_demo("<reasoning>..</reasoning>\n<answer>\nA\n</answer>") == "A"
    assert R.reward_for("science", "<answer>A</answer>", "A") == 1.0
    assert R.reward_for("tool-use", 'Action: a\nAction Input: {"x": 1}', [{"Action": "a", "Action_Input": '{"x": 1}'}]) == 1.0
