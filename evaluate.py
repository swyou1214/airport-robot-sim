#!/usr/bin/env python3
"""Evaluation harness for the ARGO airport-robot simulation.

Runs N headless episodes of robot_sim.py (each as a fresh subprocess,
so PyBullet state can't leak between runs), parses each episode's
RESULT line, snapshots the persisted Q-table after every episode, and
reports:

  - success rate, and mean/median navigation time over successes
  - collision / near-miss / GO-WAIT decision totals
  - a learning-curve figure        -> evaluation/learning_curve.png
  - raw per-episode records        -> evaluation/eval_results.json

The Q-table (q_table.json) persists across episodes -- that's the
point: the harness measures how the agent improves as it accumulates
crossing experience.

Usage:
  python evaluate.py                  # 20 episodes, keep learning
  python evaluate.py -n 50            # more episodes
  python evaluate.py --fresh          # wipe q_table.json first
  python evaluate.py --seed-start 1   # reproducible seeds 1..N
  python evaluate.py --time-limit 180 # per-episode sim-time cap (s)
  python evaluate.py --ab 40          # paired A/B vs the rule baseline
  python evaluate.py --ab 40 --q-from evaluation/eval_results_terminal-reward.json
                                      # A/B on the committed trained table
  python evaluate.py --explore 30     # fill never-tried Q-state actions
"""
import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile

BASE = os.path.dirname(os.path.abspath(__file__))
SIM_FILE = os.path.join(BASE, "robot_sim.py")
Q_FILE = os.path.join(BASE, "q_table.json")
# Evaluation artefacts (records + learning curves) live together.
EVAL_DIR = os.path.join(BASE, "evaluation")
RESULTS_JSON = os.path.join(EVAL_DIR, "eval_results.json")
CURVE_PNG = os.path.join(EVAL_DIR, "learning_curve.png")
# A/B artefacts live together in their own folder.
AB_DIR = os.path.join(BASE, "ab_comparison")
AB_JSON = os.path.join(AB_DIR, "ab_comparison.json")
AB_PNG = os.path.join(AB_DIR, "ab_comparison.png")

# Palette (validated defaults): ink/chrome + one categorical hue for
# data series, status-critical for failure marks. Single-hue on
# purpose -- each panel shows one measure, so identity never rides on
# color alone.
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRIDLINE = "#e1e0d9"
BASELINE = "#c3c2b7"
SURFACE = "#fcfcfb"
SERIES = "#2a78d6"     # blue, categorical slot 1
SERIES_2 = "#1baf7a"   # aqua, categorical slot 2 (A/B second arm)
FAILURE = "#d03b3b"    # status: critical


def run_episode(time_limit, seed=None, env_extra=None):
    """Run one headless episode of robot_sim.py; return its parsed
    RESULT record (or a failure record if the sim crashed)."""
    env = os.environ.copy()
    env["SIM_HEADLESS"] = "1"
    env["SIM_TIME_LIMIT"] = str(time_limit)
    if seed is not None:
        env["SIM_SEED"] = str(seed)
    else:
        env.pop("SIM_SEED", None)
    if env_extra:
        env.update(env_extra)

    proc = subprocess.run([sys.executable, SIM_FILE],
                          capture_output=True, text=True,
                          env=env, timeout=1800)
    match = re.search(r"^RESULT (.+)$", proc.stdout, re.MULTILINE)
    if not match:
        tail = (proc.stdout + proc.stderr).strip()[-400:]
        return {"success": 0, "sim_time": 0.0, "collisions": 0,
                "near_misses": 0, "go": 0, "wait": 0, "hold": 0.0,
                "epsilon": 0.0, "run": 0, "crashed": True, "error": tail}

    record = {}
    for pair in match.group(1).split():
        key, value = pair.split("=")
        try:
            record[key] = float(value) if "." in value else int(value)
        except ValueError:
            record[key] = value      # e.g. crossing=q|rule
    record["crashed"] = False
    return record


def load_q_snapshot():
    """Current persisted Q-table, or None if it doesn't exist yet."""
    try:
        with open(Q_FILE) as f:
            return json.load(f)["q_table"]
    except (OSError, json.JSONDecodeError, KeyError):
        return None


def load_q_source(path):
    """Read a Q-table from either a q_table.json-style file
    ({"q_table": ...}) or an evaluation record ({"final_q_table": ...},
    e.g. the committed evaluation/eval_results_terminal-reward.json).
    Raises ValueError if neither holds a table of [WAIT, GO] pairs --
    the A/B must never fall back to an untrained policy unnoticed."""
    try:
        with open(path) as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        raise ValueError(f"can't read {path}: {e}") from e
    table = None
    if isinstance(data, dict):
        table = data.get("q_table", data.get("final_q_table"))
    if (not isinstance(table, list) or not table
            or not all(isinstance(row, list) and len(row) == 2
                       and all(isinstance(v, (int, float)) for v in row)
                       for row in table)):
        raise ValueError(f"{path} has no 'q_table' or 'final_q_table' "
                         f"of [WAIT, GO] value pairs")
    if not any(any(row) for row in table):
        raise ValueError(f"{path} holds an all-zero (untrained) Q-table")
    if len(table) != N_STATES:
        raise ValueError(f"{path} has {len(table)} states, but the sim now "
                         f"uses {N_STATES} -- it was learned with an older "
                         f"state layout")
    return table


def q_table_delta(before, after):
    """Total absolute Q-value change between two table snapshots --
    the per-episode convergence signal (it shrinks as learning
    settles). A missing 'before' means the table was fresh zeros."""
    if after is None:
        return 0.0
    if before is None:
        before = [[0.0] * len(row) for row in after]
    return sum(abs(a - b)
               for row_a, row_b in zip(after, before)
               for a, b in zip(row_a, row_b))


def rolling_success(successes, window=10):
    """Success rate (%) over a trailing window, per episode."""
    rates = []
    for i in range(len(successes)):
        lo = max(0, i - window + 1)
        chunk = successes[lo:i + 1]
        rates.append(100.0 * sum(chunk) / len(chunk))
    return rates


GAP_LABELS = ["0-3m", "3-5m", "5-7m", "7-8m", "8-9m", "9m+"]
# Mirror of robot_sim's layout: one state per gap bucket x car direction.
N_STATES = len(GAP_LABELS) * 2


def state_name(s):
    """Mirror of robot_sim.state_label (that module runs a whole
    episode at import, so it can't be imported here)."""
    return f"{GAP_LABELS[s // 2]} {'appr' if s % 2 else 'rcdg'}"


def untried_pairs(table):
    """(state, action) pairs the agent has never tried: Q exactly 0.0.
    The 9m+ states (the table's last two) are left out -- the sim never
    consults the agent when the nearest car is that far away, so they
    stay 0 by design. action is 0 for WAIT, 1 for GO."""
    return [(s, a) for s, row in enumerate(table[:-2])
            for a, value in enumerate(row) if value == 0.0]


def greedy_policy(table):
    """The frozen policy's choice per state: GO unless WAIT is strictly
    higher (robot_sim.choose_action breaks ties toward GO)."""
    return ["GO" if row[1] >= row[0] else "WAIT" for row in table]


def run_explore(max_episodes, time_limit, seed_start=None):
    """Directed exploration: run learning episodes with SIM_EXPLORE=1
    (the sim takes a state's never-tried action whenever it reaches
    one) until every consulted state has tried both actions, or
    max_episodes have run. Updates q_table.json, like a training run.
    Returns (pairs still untried, states whose greedy choice changed)."""
    before = load_q_snapshot()
    if before is None:
        raise SystemExit("No q_table.json to explore -- train one first "
                         "(`python evaluate.py -n 100`).")
    with open(Q_FILE) as f:
        if json.load(f).get("update_rule") != "terminal":
            # The sim would set this table aside on its first episode
            # (see robot_sim.Q_UPDATE_RULE), so there'd be nothing of
            # it left to explore.
            raise SystemExit("q_table.json was learned with the old "
                             "bootstrapped update -- retrain first "
                             "(`python evaluate.py --fresh -n 100`).")
    todo = untried_pairs(before)
    action_name = ("WAIT", "GO")
    if not todo:
        print("Every consulted state has tried both actions -- nothing "
              "to explore.")
        return [], []
    print(f"{len(todo)} never-tried action(s): "
          + ", ".join(f"{state_name(s)} {action_name[a]}" for s, a in todo))
    print(f"Exploring for up to {max_episodes} episodes "
          f"(time limit {time_limit:.0f}s each)...\n")

    for i in range(max_episodes):
        seed = None if seed_start is None else seed_start + i
        record = run_episode(time_limit, seed, {"SIM_EXPLORE": "1"})
        table = load_q_snapshot()
        filled = [p for p in todo if p not in untried_pairs(table)]
        todo = [p for p in todo if p not in filled]
        status = ("CRASH" if record["crashed"]
                  else "ok  " if record["success"] else "FAIL")
        print(f"ep {i + 1:>3}  {status}  "
              + (", ".join(f"tried {state_name(s)} {action_name[a]}"
                           for s, a in filled) or "-")
              + f"  ({len(todo)} left)")
        if record["crashed"]:
            print(f"      {record['error'][:200]}")
        if not todo:
            break

    after = load_q_snapshot()
    before_policy, after_policy = greedy_policy(before), greedy_policy(after)
    changed = [s for s in range(len(after))
               if before_policy[s] != after_policy[s]]
    print("\n==== Exploration summary ====")
    print(f"{'state':>10}  {'WAIT':>8}  {'GO':>8}  policy")
    for s, row in enumerate(after):
        note = (f"{before_policy[s]} -> {after_policy[s]}"
                if s in changed else after_policy[s])
        print(f"{state_name(s):>10}  {row[0]:+8.2f}  {row[1]:+8.2f}  {note}")
    if todo:
        print("Still untried (that state never came up): "
              + ", ".join(f"{state_name(s)} {action_name[a]}"
                          for s, a in todo)
              + " -- run --explore again with more episodes.")
    if changed:
        print(f"The greedy policy changed in {len(changed)} state(s). "
              f"Re-measure it frozen with `python evaluate.py --ab 40`.")
    else:
        print("The greedy policy is unchanged.")
    return todo, changed


def style_axis(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRIDLINE, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(BASELINE)
    ax.tick_params(colors=INK_MUTED, labelsize=8)
    ax.title.set_color(INK)
    ax.xaxis.label.set_color(INK_SECONDARY)
    ax.yaxis.label.set_color(INK_SECONDARY)


def plot_curves(records, deltas, out_path, note=None):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available -- skipping learning_curve.png")
        return False

    episodes = list(range(1, len(records) + 1))
    successes = [r["success"] for r in records]

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    fig.patch.set_facecolor(SURFACE)
    (ax_time, ax_rate), (ax_delta, ax_eps) = axes

    # Panel 1: navigation time per episode; failures marked separately.
    ok_eps = [e for e, r in zip(episodes, records) if r["success"]]
    ok_times = [r["sim_time"] for r in records if r["success"]]
    bad_eps = [e for e, r in zip(episodes, records) if not r["success"]]
    bad_times = [r["sim_time"] for r in records if not r["success"]]
    ax_time.plot(ok_eps, ok_times, color=SERIES, linewidth=2,
                 marker="o", markersize=4, label="success")
    if bad_eps:
        ax_time.scatter(bad_eps, bad_times, color=FAILURE, marker="x",
                        s=45, linewidths=2, label="failure", zorder=3)
        ax_time.legend(frameon=False, fontsize=8, labelcolor=INK_SECONDARY)
    ax_time.set_title("Navigation time per episode", fontsize=10)
    ax_time.set_ylabel("sim seconds")

    # Panel 2: trailing success rate.
    rates = rolling_success(successes)
    ax_rate.plot(episodes, rates, color=SERIES, linewidth=2)
    ax_rate.set_ylim(-4, 104)
    ax_rate.set_title("Success rate (trailing 10 episodes)", fontsize=10)
    ax_rate.set_ylabel("%")
    ax_rate.annotate(f"{rates[-1]:.0f}%", (episodes[-1], rates[-1]),
                     textcoords="offset points", xytext=(4, 4),
                     fontsize=8, color=INK_SECONDARY)

    # Panel 3: Q-table convergence (total |change| per episode).
    ax_delta.plot(episodes, deltas, color=SERIES, linewidth=2,
                  marker="o", markersize=3)
    ax_delta.set_title("Q-table change per episode (convergence)", fontsize=10)
    ax_delta.set_ylabel("sum |dQ|")
    ax_delta.set_xlabel("episode")

    # Panel 4: exploration rate.
    ax_eps.plot(episodes, [r["epsilon"] for r in records],
                color=SERIES, linewidth=2)
    ax_eps.set_title("Exploration rate (epsilon)", fontsize=10)
    ax_eps.set_xlabel("episode")

    for ax in (ax_time, ax_rate, ax_delta, ax_eps):
        style_axis(ax)

    n_ok = sum(successes)
    title = "ARGO evaluation -- Q-learning gap acceptance"
    if note:
        title += f" ({note})"
    fig.suptitle(title, fontsize=13, color=INK, y=0.99)
    fig.text(0.5, 0.945,
             f"{len(records)} episodes | {n_ok}/{len(records)} successful"
             + (f" | mean navigation {statistics.mean(ok_times):.1f}s"
                if ok_times else ""),
             ha="center", fontsize=9, color=INK_SECONDARY)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out_path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return True


def summarise_arm(records):
    ok = [r for r in records if r["success"]]
    times = [r["sim_time"] for r in ok]
    return {
        "episodes": len(records),
        "successes": len(ok),
        "success_rate": len(ok) / len(records) if records else 0.0,
        "mean_time": statistics.mean(times) if times else None,
        "mean_hold": statistics.mean([r["hold"] for r in records]),
        "collisions": sum(r["collisions"] for r in records),
        "near_misses": sum(r["near_misses"] for r in records),
    }


def plot_ab(seeds, q_records, rule_records, out_path):
    """Grouped summary bars plus a paired slope chart -- the slope
    chart is the honest view of paired data: one line per seed, so a
    difference in means can't hide a mix of wins and losses."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available -- skipping ab_comparison.png")
        return False

    q_sum, r_sum = summarise_arm(q_records), summarise_arm(rule_records)
    fig, (ax_hold, ax_time, ax_slope) = plt.subplots(
        1, 3, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1, 1, 1.5]})
    fig.patch.set_facecolor(SURFACE)

    # Crossing hold and navigation time get their own axes: ~0.5s next
    # to ~26s on one scale renders the headline metric as a sliver.
    for ax, title, q_val, r_val in (
            (ax_hold, "Mean crossing hold (s)",
             q_sum["mean_hold"], r_sum["mean_hold"]),
            (ax_time, "Mean navigation time (s)",
             q_sum["mean_time"] or 0.0, r_sum["mean_time"] or 0.0)):
        ax.bar([0], [q_val], 0.55, color=SERIES, label="Q-learning", zorder=2)
        ax.bar([1], [r_val], 0.55, color=SERIES_2, label="rule baseline",
               zorder=2)
        for x, val in ((0, q_val), (1, r_val)):
            ax.annotate(f"{val:.2f}", (x, val), ha="center", va="bottom",
                        fontsize=9, color=INK_SECONDARY)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Q-learning", "rule"], fontsize=9)
        ax.set_title(f"{title} — lower is better", fontsize=10)
        ax.set_ylim(0, max(q_val, r_val) * 1.22)
    ax_hold.legend(frameon=False, fontsize=8, labelcolor=INK_SECONDARY)

    # Right: paired hold time, one line per seed.
    for i, (qr, rr) in enumerate(zip(q_records, rule_records)):
        ax_slope.plot([0, 1], [qr["hold"], rr["hold"]],
                      color=INK_MUTED, linewidth=0.8, alpha=0.6, zorder=1)
    ax_slope.scatter([0] * len(q_records), [r["hold"] for r in q_records],
                     color=SERIES, s=26, zorder=3, label="Q-learning")
    ax_slope.scatter([1] * len(rule_records),
                     [r["hold"] for r in rule_records],
                     color=SERIES_2, s=26, zorder=3, label="rule baseline")
    ax_slope.set_xlim(-0.35, 1.35)
    ax_slope.set_xticks([0, 1])
    ax_slope.set_xticklabels(["Q-learning", "rule baseline"], fontsize=9)
    ax_slope.set_ylabel("crossing hold (s)")
    ax_slope.set_title(f"Same traffic, both policies ({len(seeds)} paired seeds)",
                       fontsize=10)

    for ax in (ax_hold, ax_time, ax_slope):
        style_axis(ax)

    fig.suptitle("ARGO -- learned crossing policy vs rule-based baseline",
                 fontsize=13, color=INK, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return True


def run_ab(n, time_limit, seed_start, q_from=None):
    """Paired A/B: every seed is run under both crossing controllers,
    so both policies face identical traffic. The Q arm runs frozen
    (greedy, no updates) so the comparison measures the learned policy
    rather than exploration noise.

    q_from: evaluate the Q-table stored in that file (see load_q_source)
    instead of q_table.json. It is copied to a temporary file handed to
    the sim via SIM_Q_FILE, so q_table.json is never read or touched."""
    if q_from is None:
        if not os.path.exists(Q_FILE):
            print("WARNING: no q_table.json -- the Q arm will be an "
                  "untrained policy. Train one first "
                  "(`python evaluate.py -n 100`) or evaluate the committed "
                  "table with `--q-from "
                  "evaluation/eval_results_terminal-reward.json`.\n")
        _run_ab(n, time_limit, seed_start, {}, "q_table.json")
        return

    table = load_q_source(q_from)
    with tempfile.TemporaryDirectory() as tmp:
        q_path = os.path.join(tmp, "q_table.json")
        with open(q_path, "w") as f:
            json.dump({"q_table": table, "epsilon": 0.0, "run_count": 0,
                       "total_crossings": 0}, f)
        print(f"Q arm policy: {q_from}\n")
        _run_ab(n, time_limit, seed_start, {"SIM_Q_FILE": q_path},
                os.path.relpath(os.path.abspath(q_from), BASE))


def _run_ab(n, time_limit, seed_start, q_env, q_source):
    seeds = [seed_start + i for i in range(n)]
    q_records, rule_records = [], []
    print(f"Paired A/B over {n} seeds (identical traffic per pair)\n")
    print(f"{'seed':>5}  {'Q hold':>7} {'Q time':>7}  "
          f"{'rule hold':>9} {'rule time':>9}   winner")
    for seed in seeds:
        q = run_episode(time_limit, seed,
                        {"SIM_CROSSING": "q", "SIM_FREEZE_Q": "1", **q_env})
        r = run_episode(time_limit, seed,
                        {"SIM_CROSSING": "rule", "SIM_FREEZE_Q": "1",
                         **q_env})
        q_records.append(q)
        rule_records.append(r)
        margin = r["hold"] - q["hold"]
        winner = ("Q" if margin > 0.05 else
                  "rule" if margin < -0.05 else "tie")
        print(f"{seed:>5}  {q['hold']:>7.2f} {q['sim_time']:>7.2f}  "
              f"{r['hold']:>9.2f} {r['sim_time']:>9.2f}   {winner}"
              f"{'  (Q FAILED)' if not q['success'] else ''}"
              f"{'  (rule FAILED)' if not r['success'] else ''}")

    q_sum, r_sum = summarise_arm(q_records), summarise_arm(rule_records)
    deltas = [r["hold"] - q["hold"]
              for q, r in zip(q_records, rule_records)]
    wins = sum(1 for d in deltas if d > 0.05)
    losses = sum(1 for d in deltas if d < -0.05)

    print("\n==== A/B summary (paired, frozen greedy Q vs rule) ====")
    print(f"{'':22}{'Q-learning':>12}{'rule':>12}")
    print(f"{'success rate':22}{q_sum['successes']:>7}/{n:<4}"
          f"{r_sum['successes']:>7}/{n:<4}")
    print(f"{'mean crossing hold':22}{q_sum['mean_hold']:>11.2f}s"
          f"{r_sum['mean_hold']:>11.2f}s")
    if q_sum["mean_time"] and r_sum["mean_time"]:
        print(f"{'mean navigation time':22}{q_sum['mean_time']:>11.2f}s"
              f"{r_sum['mean_time']:>11.2f}s")
    print(f"{'collisions':22}{q_sum['collisions']:>12}{r_sum['collisions']:>12}")
    print(f"{'near misses':22}{q_sum['near_misses']:>12}"
          f"{r_sum['near_misses']:>12}")
    print(f"\nPaired hold-time difference (rule - Q): "
          f"mean {statistics.mean(deltas):+.2f}s, "
          f"median {statistics.median(deltas):+.2f}s")
    print(f"Per-seed outcome: Q faster in {wins}, rule faster in {losses}, "
          f"tied in {n - wins - losses}")

    # Most seeds put no car near the crossing when the robot arrives, so
    # both policies sail through and tie at zero. Those pairs dilute the
    # means without saying anything about either policy -- the contested
    # subset is where the comparison actually lives.
    contested = [(q, r) for q, r in zip(q_records, rule_records)
                 if q["hold"] > 0.05 or r["hold"] > 0.05]
    print(f"\nContested crossings (a car actually in the way): "
          f"{len(contested)}/{n} seeds")
    if contested:
        cq = statistics.mean(q["hold"] for q, _ in contested)
        cr = statistics.mean(r["hold"] for _, r in contested)
        print(f"  mean hold on those seeds: Q {cq:.2f}s vs rule {cr:.2f}s"
              f"  ({cr - cq:+.2f}s)")
        print(f"  collisions there:         Q "
              f"{sum(q['collisions'] for q, _ in contested)} vs rule "
              f"{sum(r['collisions'] for _, r in contested)}")
        print(f"  near misses there:        Q "
              f"{sum(q['near_misses'] for q, _ in contested)} vs rule "
              f"{sum(r['near_misses'] for _, r in contested)}")

    payload = {"seeds": seeds, "time_limit": time_limit,
               "q_source": q_source,
               "q": {"summary": q_sum, "episodes": q_records},
               "rule": {"summary": r_sum, "episodes": rule_records},
               "hold_deltas": deltas}
    with open(AB_JSON, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nRaw records    -> {os.path.basename(AB_JSON)}")
    if plot_ab(seeds, q_records, rule_records, AB_PNG):
        print(f"Comparison     -> {os.path.basename(AB_PNG)}")


def main():
    parser = argparse.ArgumentParser(
        description="Run N headless evaluation episodes of robot_sim.py")
    parser.add_argument("-n", "--episodes", type=int, default=20)
    parser.add_argument("--fresh", action="store_true",
                        help="delete q_table.json first (start learning "
                             "from scratch)")
    parser.add_argument("--seed-start", type=int, default=None,
                        help="seed episodes with SEED_START..SEED_START+N-1 "
                             "for reproducible traffic (default: unseeded)")
    parser.add_argument("--time-limit", type=float, default=240.0,
                        help="per-episode simulated-time cap in seconds "
                             "(default 240)")
    parser.add_argument("--ab", type=int, metavar="N", default=None,
                        help="paired A/B: run N seeds under BOTH the "
                             "Q-learning crossing policy and the "
                             "rule-based baseline, then report the "
                             "comparison (implies frozen greedy Q)")
    parser.add_argument("--q-from", metavar="FILE", default=None,
                        help="with --ab: evaluate the Q-table in FILE "
                             "(a q_table.json, or an eval_results_*.json "
                             "with a final_q_table) instead of "
                             "q_table.json, which is left untouched")
    parser.add_argument("--explore", type=int, metavar="N", default=None,
                        help="directed exploration: run up to N learning "
                             "episodes in which the agent takes any "
                             "never-tried action first, stopping once "
                             "every consulted state has tried both; "
                             "updates q_table.json")
    parser.add_argument("--tag", default=None,
                        help="label this run: outputs become "
                             "eval_results_<tag>.json / "
                             "learning_curve_<tag>.png and the tag "
                             "appears in the figure title")
    args = parser.parse_args()
    if args.explore is not None:
        if args.ab or args.q_from or args.fresh or args.tag:
            parser.error("--explore can't be combined with --ab, --q-from, "
                         "--fresh or --tag")
        if args.explore < 1:
            parser.error("--explore needs at least 1 episode")
    if args.q_from and not args.ab:
        parser.error("--q-from only applies to --ab")
    if args.q_from:
        try:
            load_q_source(args.q_from)   # fail before any episode runs
        except ValueError as e:
            parser.error(str(e))

    results_json = RESULTS_JSON
    curve_png = CURVE_PNG
    if args.tag:
        safe_tag = re.sub(r"[^A-Za-z0-9_-]+", "-", args.tag)
        results_json = os.path.join(EVAL_DIR, f"eval_results_{safe_tag}.json")
        curve_png = os.path.join(EVAL_DIR, f"learning_curve_{safe_tag}.png")

    os.makedirs(EVAL_DIR, exist_ok=True)
    if args.ab:
        os.makedirs(AB_DIR, exist_ok=True)
        run_ab(args.ab, args.time_limit,
               args.seed_start if args.seed_start is not None else 1,
               q_from=args.q_from)
        return

    if args.explore is not None:
        run_explore(args.explore, args.time_limit, args.seed_start)
        return

    if args.fresh and os.path.exists(Q_FILE):
        os.remove(Q_FILE)
        print("Removed q_table.json -- starting from a blank Q-table.")

    records, deltas = [], []
    q_before = load_q_snapshot()

    print(f"Running {args.episodes} headless episodes "
          f"(time limit {args.time_limit:.0f}s each)...\n")
    for i in range(args.episodes):
        seed = None if args.seed_start is None else args.seed_start + i
        record = run_episode(args.time_limit, seed)
        q_after = load_q_snapshot()
        delta = q_table_delta(q_before, q_after)
        q_before = q_after

        records.append(record)
        deltas.append(delta)

        if record["crashed"]:
            print(f"ep {i + 1:>3}  CRASH  {record['error'][:120]}")
            continue
        status = "ok  " if record["success"] else "FAIL"
        seed_txt = f"seed={seed}" if seed is not None else "unseeded"
        print(f"ep {i + 1:>3}  {status}  t={record['sim_time']:6.1f}s  "
              f"collisions={record['collisions']}  "
              f"near_misses={record['near_misses']}  "
              f"go={record['go']} wait={record['wait']}  "
              f"eps={record['epsilon']:.2f}  dQ={delta:5.1f}  ({seed_txt})")

    # ---- Aggregate summary ----
    n = len(records)
    ok = [r for r in records if r["success"]]
    ok_times = [r["sim_time"] for r in ok]
    print("\n==== Evaluation summary ====")
    print(f"Episodes:        {n}")
    print(f"Success rate:    {len(ok)}/{n} ({100.0 * len(ok) / n:.1f}%)")
    if ok_times:
        print(f"Navigation time: mean {statistics.mean(ok_times):.1f}s  "
              f"median {statistics.median(ok_times):.1f}s  "
              f"min {min(ok_times):.1f}s  max {max(ok_times):.1f}s")
    print(f"Collisions:      {sum(r['collisions'] for r in records)} total "
          f"({sum(r['collisions'] for r in records) / n:.2f}/episode)")
    print(f"Near misses:     {sum(r['near_misses'] for r in records)}")
    print(f"Q decisions:     {sum(r['go'] for r in records)} GO / "
          f"{sum(r['wait'] for r in records)} WAIT")

    summary = {
        "episodes": n,
        "successes": len(ok),
        "success_rate": len(ok) / n,
        "mean_time_success": statistics.mean(ok_times) if ok_times else None,
        "median_time_success": (statistics.median(ok_times)
                                if ok_times else None),
        "total_collisions": sum(r["collisions"] for r in records),
        "total_near_misses": sum(r["near_misses"] for r in records),
        "seed_start": args.seed_start,
        "time_limit": args.time_limit,
        "tag": args.tag,
    }
    with open(results_json, "w") as f:
        json.dump({"summary": summary, "episodes": records,
                   "q_deltas": deltas, "final_q_table": q_before}, f,
                  indent=2)
    print(f"\nRaw records    -> {os.path.basename(results_json)}")

    if plot_curves(records, deltas, curve_png, note=args.tag):
        print(f"Learning curve -> {os.path.basename(curve_png)}")


if __name__ == "__main__":
    main()
