"""Unit tests for evaluate.py's pure helpers (aggregation, Q-table loading)."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import evaluate as ev


def test_q_table_delta_from_blank():
    after = [[1.0, 2.0], [3.0, 4.0]]
    assert ev.q_table_delta(None, after) == pytest.approx(10.0)


def test_q_table_delta_between_tables():
    before = [[1.0, 1.0], [0.0, 2.0]]
    after = [[2.0, 3.0], [0.0, 2.0]]
    assert ev.q_table_delta(before, after) == pytest.approx(3.0)


def test_q_table_delta_missing_after_is_zero():
    assert ev.q_table_delta([[1.0, 1.0]], None) == 0.0


def test_rolling_success_window():
    assert ev.rolling_success([1, 0, 1, 1], window=2) == \
        pytest.approx([100.0, 50.0, 50.0, 100.0])


def test_rolling_success_short_series_is_cumulative():
    assert ev.rolling_success([1, 0], window=10) == \
        pytest.approx([100.0, 50.0])


# ---- load_q_source: what `--ab --q-from` evaluates ----

ROOT = Path(__file__).resolve().parents[1]


def write_json(path, data):
    path.write_text(json.dumps(data))
    return path


# The committed record of the current policy -- what `--ab --q-from`
# points at on a fresh clone.
TRAINED_RECORD = ROOT / "evaluation" / "eval_results_terminal-reward.json"


def test_load_q_source_reads_q_table_file(tmp_path):
    table = [[1.0, 2.0]] + [[0, 3]] * (ev.N_STATES - 1)
    f = write_json(tmp_path / "q.json", {"q_table": table, "epsilon": 0.05})
    assert ev.load_q_source(f) == table


def test_load_q_source_reads_committed_eval_record():
    """The committed trained-policy record is what `--ab --q-from` points
    at on a fresh clone, so it must stay loadable."""
    table = ev.load_q_source(TRAINED_RECORD)
    assert len(table) == ev.N_STATES
    assert all(len(row) == 2 for row in table)


def test_load_q_source_rejects_an_older_state_layout():
    """The pre-split 10-state record (7-9m as one bucket) can't drive
    the 12-state sim -- its indices mean different gaps now."""
    with pytest.raises(ValueError, match="older state layout"):
        ev.load_q_source(
            ROOT / "evaluation" / "eval_results_trained-policy.json")


@pytest.mark.parametrize("data", [
    {"episodes": []},                       # no table at all
    {"q_table": []},                        # empty
    {"q_table": [[1.0, 2.0, 3.0]]},         # wrong action count
    {"q_table": [["a", "b"]]},              # not numbers
    {"q_table": [[0.0, 0.0], [0.0, 0.0]]},  # untrained
    [[1.0, 2.0]],                           # bare list, no wrapper
])
def test_load_q_source_rejects_unusable_tables(tmp_path, data):
    f = write_json(tmp_path / "bad.json", data)
    with pytest.raises(ValueError):
        ev.load_q_source(f)


def test_load_q_source_rejects_missing_file(tmp_path):
    with pytest.raises(ValueError):
        ev.load_q_source(tmp_path / "nope.json")


# ---- --explore: which actions are still untried ----

def test_untried_pairs_finds_zero_actions():
    table = [[0.0, 3.0], [2.0, -1.0], [1.0, 0.0], [0.0, 0.0],
             [0.0, 0.0], [0.0, 0.0]]
    assert ev.untried_pairs(table) == [(0, 0), (2, 1), (3, 0), (3, 1)]


def test_untried_pairs_skips_the_never_consulted_9m_states():
    """The last two states (9m+) are never consulted, so their zeros
    aren't gaps exploration can fill."""
    table = [[1.0, 2.0]] * 10 + [[0.0, 0.0], [0.0, 0.0]]
    assert ev.untried_pairs(table) == []


def test_untried_pairs_on_committed_trained_table():
    table = ev.load_q_source(TRAINED_RECORD)
    for s, a in ev.untried_pairs(table):
        assert table[s][a] == 0.0 and s < ev.N_STATES - 2


def test_greedy_policy_breaks_ties_toward_go():
    assert ev.greedy_policy([[1.0, 2.0], [3.0, 1.0], [0.0, 0.0]]) == \
        ["GO", "WAIT", "GO"]


def test_state_name_matches_sim_labels():
    assert ev.state_name(0) == "0-3m rcdg"
    assert ev.state_name(7) == "7-8m appr"
    assert ev.state_name(9) == "8-9m appr"
    assert ev.state_name(11) == "9m+ appr"
