"""Render the offline example or a verified local rookie eligibility report."""
import argparse
import json
from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch

from execution.consumer import audit
from execution.rookie import outcomes


def example():
    player = pd.DataFrame([dict(player_id=9001, draft_year=2024, combine_position="TE",
                                position_mismatch_flag=False)])
    plays = pd.DataFrame({
        "game_id": [1, 2, 2, 2, 2, 2, 3],
        "season": [2024]*6 + [2025],
        "season_type": ["PRE"] + ["REG"]*6,
        "play_nullified_by_penalty": ["N", "N", "N", "N", "Y", "?", "N"],
        "target": [True, True, False, False, False, False, False],
        "rec_yards": [99, 12, None, None, 99, 99, 99],
        "separation_at_pass_forward": [None, 2, None, None, None, None, None],
    }).assign(nfl_id=9001, draft_year=2024, combine_position="TE", team_abbr="A",
              possession_team="A", route_ran="IN", pass_result="C")
    audit(plays)
    result = outcomes(player, plays).set_index("endpoint_id")
    return plays, result


def real_report(directory):
    report = json.loads((directory / "joint_eligibility.json").read_text())
    audit_data = json.loads((directory / "outcome_column_audit.json").read_text())
    verification = json.loads((directory / "consumer_verification.json").read_text())
    for source in (verification, report, audit_data):
        if source["run_type"] != "real" or source["status"] != "verified":
            raise ValueError("Run real input verification and joint eligibility first")
        if any(source.get(k) != v for k, v in verification.items()):
            raise ValueError("Inconsistent reports. Recompute joint eligibility.")
    data = pd.DataFrame(report["rows"])
    target = data[(data.endpoint_id == "targets_per_route") & data.available]
    pooled = target[target.draft_year == "ALL"]
    forty = target[(target.drill == "FORTY_YARD_DASH") & (target.baseline == "core")
                   & (target.threshold == 50) & (target.combine_position == "WR")]
    wr = forty[forty.draft_year == "ALL"].iloc[0]
    annual = forty[forty.draft_year != "ALL"].sort_values("draft_year")
    if annual.sensor.sum() != wr.sensor:
        raise ValueError("Annual counts disagree with pooled cohort")
    ink, teal, gray = "#102942", "#006D68", "#405B72"
    fig = Figure(figsize=(12, 6), facecolor="#F4F7FA")
    fig.text(.05, .91, "Rookie targets per route", color=ink, weight="bold", fontsize=23)
    fig.text(.05, .84, "Regular season  /  " + "–".join([annual.draft_year.min(),
             annual.draft_year.max()]) + "  /  Distinct players meeting all requirements",
             fontsize=13, color=gray)
    left = fig.add_axes([.19, .21, .27, .49], facecolor="none")
    right = fig.add_axes([.57, .21, .38, .49], facecolor="none")
    for ax in (left, right):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=ink, labelsize=11)
    fig.text(.05, .745, "WR  /  Core tests, forty, ≥50 routes", color=ink, weight="bold", fontsize=14)
    fig.text(.57, .745, "Eligible players by route minimum", color=ink, weight="bold", fontsize=14)
    values = [wr[k] for k in ("prospects","linked","exposed","measurable","complete","sensor")]
    bars = left.barh(["Prospects","Rookie REG","≥50 routes","Known rate","Core tests","Valid forty"],
                     values, color=[ink]*5+[teal], height=.67)
    left.invert_yaxis()
    left.set_xticks([])
    left.bar_label(bars, padding=5, fontsize=12, color=ink)
    for i, (pos, baseline, drill, label) in enumerate([
            ("WR","core","FORTY_YARD_DASH","WR · core · forty"),
            ("WR","extended","FORTY_YARD_DASH","WR · extended · forty"),
            ("WR","core","SHORT_SHUTTLE","WR · core · shuttle"),
            ("TE","core","FORTY_YARD_DASH","TE · core · forty")]):
        rows = pooled[(pooled.combine_position == pos) & (pooled.baseline == baseline)
                      & (pooled.drill == drill)].set_index("threshold")
        right.text(0, 3-i, label, color=ink, va="center", fontsize=12)
        for j, cutoff in enumerate([20,50,100]):
            if not i:
                right.text(2.55+j, 3.75, str(cutoff), ha="center", fontsize=12, color=gray)
            right.text(2.55+j, 3-i, str(rows.loc[cutoff,"sensor"]), ha="center", va="center",
                       fontsize=14, weight="bold", color="white" if not i else ink,
                       bbox=dict(boxstyle="round,pad=.5", fc=teal if not i else "#DFE8EF", ec="none"))
    right.set(xlim=(0,5), ylim=(-.55,4.05))
    right.axis("off")
    years = "     /     ".join(f"{r.draft_year}   {r.sensor}" for r in annual.itertuples())
    fig.text(.05, .09, "WR core forty cohort at 50 routes     •     "+years, fontsize=13, color=teal, weight="bold")
    path = Path(__file__).resolve().parents[1] / "docs" / "rookie_eligibility.png"
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=130)
    print(pd.DataFrame(audit_data["receiver_totals"]).to_string(index=False))
    print(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", action="store_true", help="Plot verified real summaries")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/summaries"))
    args = parser.parse_args()
    if args.real:
        return real_report(args.output_dir)
    plays, result = example()
    print(result[["n_opportunities", "n_observed", "outcome_value"]].head(3).to_string())
    yards, targets, separation = [result.loc[k] for k in
                                 ("yards_per_route", "targets_per_route", "separation_at_throw")]
    n = int(yards.n_opportunities)
    assert n == 3 and yards.outcome_value == 4 and targets.outcome_value == 1/3
    assert separation.n_observed == 1 and separation.outcome_value == 2
    ink, teal, muted = "#102942", "#006D68", "#405B72"
    fig = Figure(figsize=(11, 5.1), facecolor="#F4F7FA")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 11), ylim=(0, 5.1))
    ax.axis("off")

    def label(x, y, s, size=12, color=ink, weight="normal", align="left"):
        ax.text(x, y, s, fontsize=size, color=color, weight=weight, va="center", ha=align)

    label(.45, 4.72, "SYNTHETIC EXAMPLE    /    ONE ROOKIE TIGHT END", 10, teal, "bold")
    label(.45, 4.23, "Which plays count toward receiving efficiency?", 21, ink, "bold")
    stages = [(len(plays), "Player plays"), (plays.reg.sum(), "Regular season"),
              (plays.rookie.sum(), "Rookie year"), (n, "Clean routes")]
    for i, (count, name) in enumerate(stages):
        x = .45 + 2.65*i
        ax.add_patch(FancyBboxPatch((x, 2.97), 2.13, .76, boxstyle="round,pad=.02,rounding_size=.09",
                                    fc=teal if i == 3 else ink, ec="none"))
        label(x+1.065, 3.35, f"{count}  {name}", 12, "white", "bold", "center")
        if i:
            label(x-.26, 3.35, "→", 20, muted, align="center")
    label(.45, 2.62, "Excluded  •  1 preseason play, 1 later-season play, 1 penalty and 1 unknown penalty flag.", 11, muted)
    metrics = [(f"{yards.outcome_value:.1f}", "Yards per route", f"{yards.numerator_value:g} yards / {n} routes"),
               (f"{targets.outcome_value:.1%}", "Target rate", f"{targets.numerator_value:g} target / {n} routes"),
               (f"{separation.outcome_value:g} yd", "Separation at throw", "Observed on the target only")]
    for i, (value, title, note) in enumerate(metrics):
        x = .45 + 3.45*i
        label(x, 2.02, title, 13, ink, "bold")
        label(x, 1.48, value, 25, teal, "bold")
        label(x, 1.02, note, 11, muted)
    ax.plot([.45, 10.55], [.71, .71], color="#CBD7E0")
    label(.45, .37, f"Below minimum exposure    •    {n} routes fall short of the first comparison threshold of 20.", 12, ink, "bold")
    path = Path(__file__).resolve().parents[1] / "docs" / "rookie_example.png"
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=150)
    print(path)


if __name__ == "__main__":
    main()
