"""Data split, teacher prompt, retention loading, contamination filter, compare script."""
import json

import numpy as np

import check_contamination as cc
import compare_e2_e4 as cmp
import rl_data as D


class FakeTok:
    """Whitespace tokenizer, enough for length statistics."""
    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": list(range(len(text.split())))}


def test_split_is_seeded_disjoint_and_complete():
    tr, va = D.split_indices(100, 10, 42)
    assert len(va) == 10 and len(tr) == 90 and not set(tr) & set(va) and sorted(tr + va) == list(range(100))
    assert D.split_indices(100, 10, 42) == (tr, va) and D.split_indices(100, 10, 7)[1] != va


def test_teacher_prompt_template_matches_main_py():
    s = D.TEACHER_TEMPLATE.substitute(orig_content="Q?", output_text="DEMO")
    assert s == "\nQ?\n\nThis is an example for a response to the question:\nDEMO\n\nNow answer with a response of your own, including the thinking process.\n"


def test_build_items_tooluse_and_science():
    t = D._build_item("tool-use", 3, {"prompt": "P", "golden_response": ["a", "b"], "golden_answer": [{"Action": "x", "Action_Input": "{}"}]})
    assert t.demo_text == "a\nb" and t.prompt_msgs == [{"role": "user", "content": "P"}] and "a\nb" in t.teacher_msgs[0]["content"]
    msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]
    s = D._build_item("science", 0, {"messages": msgs, "output_text": "<reasoning>r</reasoning>\n<answer>\nC\n</answer>"})
    assert s.gold == "C" and s.teacher_msgs[0] == msgs[0] and "U" in s.teacher_msgs[1]["content"] and "<answer>" in s.teacher_msgs[1]["content"]


def test_max_new_tokens_is_1p5_times_p95():
    demos = [" ".join(["w"] * n) for n in range(1, 101)]   # lengths 1..100, p95 ~ 95
    assert D.max_new_tokens_from_demos(FakeTok(), demos, 1.5, 95.0, lo=1, hi=10_000) == round(1.5 * 95)
    assert D.max_new_tokens_from_demos(FakeTok(), demos, 1.5, 95.0, lo=1, hi=50) == 50


def test_retention_loader_warns_without_meta(tmp_path, capsys):
    p = tmp_path / "r.jsonl"
    p.write_text(json.dumps({"prompt": "a"}) + "\n" + json.dumps({"prompt": "b"}) + "\n")
    assert D.load_retention_prompts(str(p)) == ["a", "b"]
    assert "contamination check not recorded" in capsys.readouterr().out


def test_ngram_overlap_and_filter():
    bench = "the quick brown fox jumps over the lazy dog near the old river bank today"
    idx = {"mmlu": cc.build_index([{"q": bench}], 8)}
    contaminated = "Please note the quick brown fox jumps over the lazy dog near the old river bank today ok"
    clean = "Write a short poem about autumn leaves falling slowly in a quiet town square"
    assert cc.overlap_fraction(contaminated, idx["mmlu"]) > 0.3 and cc.overlap_fraction(clean, idx["mmlu"]) == 0.0
    kept, removed = cc.filter_prompts([contaminated, clean, "short"], idx)
    assert kept == [clean, "short"] and removed == {"mmlu": 1}


def test_compare_bootstrap_and_report(tmp_path):
    a = np.array([1] * 60 + [0] * 40, dtype=float)
    b = np.array([1] * 40 + [0] * 60, dtype=float)
    m, lo, hi = cmp.paired_bootstrap_diff(a, b)
    assert abs(m - 0.2) < 1e-9 and lo < m < hi
    lo1, hi1 = cmp.bootstrap_ci(a)
    assert lo1 < 0.6 < hi1

    def forget_dir(name, vals):
        d = tmp_path / name / ".hidden"
        d.mkdir(parents=True)
        res = {"results": {"hellaswag": {"acc_norm,none": vals[0]}, "humaneval": {"pass@1,create_test": vals[1]},
                           "ifeval": {"prompt_level_strict_acc,none": vals[2]}, "mmlu": {"acc,none": vals[3]},
                           "truthfulqa_mc2": {"acc,none": vals[4]}, "winogrande": {"acc,none": vals[5]}}}
        (d / "results_x.json").write_text(json.dumps(res))
        return str(tmp_path / name)

    def dom(name, s):
        p = tmp_path / f"{name}.json"
        p.write_text(json.dumps({"accuracy": float(np.mean(s)), "num_correct": int(sum(s)), "num_total": len(s), "per_sample_scores": list(map(int, s))}))
        return str(p)

    e = [("base", forget_dir("b", [.7, .5, .5, .6, .5, .6]), dom("b", b)),
         ("SDFT", forget_dir("s", [.6, .5, .3, .6, .5, .6]), dom("s", a))]
    text = cmp.build_report(e, "science", "base")
    assert "avg prior capability" in text and "-20.00" in text            # ifeval 0.5 -> 0.3
    assert "+20.00 pp" in text                                             # paired domain gain vs base
    assert cmp.average_prior(cmp.forgetting_scores(cmp.newest_results(e[0][1]))) == np.mean([.7, .5, .5, .6, .5, .6])
