"""Player summaries and cumulative intersections."""
import pandas as pd
from execution.consumer import DRILLS, SPEED, number, unique


def outcomes(spine, plays):
    rows = []
    groups = dict(tuple(plays.groupby("nfl_id")))
    for player in spine.itertuples():
        g = groups.get(player.player_id, plays.iloc[:0])
        pos = player.combine_position
        rookie = g[g.rookie]
        base = dict(player_id=player.player_id, combine_position=pos, season=player.draft_year,
                    window_id="REG_ROOKIE_SEASON", outcome_contract_version="0.2.0-draft",
                    position_mismatch_flag=player.position_mismatch_flag,
                    n_reg_games=rookie.game_id.nunique(), n_reg_clean_plays=int(g.clean.sum()),
                    n_excluded_non_reg_plays=int((~g.reg).sum()),
                    n_excluded_penalty_plays=int(rookie.play_nullified_by_penalty.eq("Y").sum()))

        def emit(name, values, unit, method="complete"):
            n, obs = len(values), int(values.count())
            denom = obs if method in ("mean","median") else n
            total = values.sum() if obs and method != "median" and (
                method == "mean" or obs == n) else None
            value = None
            if obs and (obs == n or method in ("mean","median")):
                value = values.median() if method == "median" else total / denom
            reason = ("UNSUPPORTED" if method == "unsupported" else
                      "NO_REG_GAMES" if rookie.empty else "ZERO_OPPORTUNITIES" if not n else
                      "MISSING_OUTCOME_ATTRIBUTION" if value is None else "ELIGIBLE")
            rows.append(dict(base, endpoint_id=name, n_opportunities=n, n_observed=obs,
                             n_excluded_missing_attribution=n-obs, numerator_value=total,
                             denominator_value=denom, outcome_value=value, outcome_unit=unit,
                             min_exposure_threshold=1, endpoint_eligible=reason == "ELIGIBLE",
                             eligibility_reason_code=reason))

        if pos in ("TE","WR"):
            r = g[g.route]
            yards = number(r.rec_yards)
            # Explicitly untargeted routes contribute no receiving production.
            yards = yards.mask(r.t.eq(0) & yards.isna(), 0)
            emit("yards_per_route", yards, "yd/route")
            emit("targets_per_route", r.t, "targets/route")
            emit("separation_at_throw", number(r.separation_at_pass_forward), "yd", "mean")
            c = g[g.caught]
            emit("yac_above_expected", number(c.yards_after_catch) -
                 number(c.expected_yards_after_catch), "yd/reception", "mean")
        elif pos == "DL":
            emit("get_off", number(g.loc[g.rush,"player_get_off"]), "s", "median")
        else:
            n = int(g.coverage.sum()) if pos == "DB" else 0
            emit("coverage_exposure" if pos == "DB" else "unsupported",
                 pd.Series(index=range(n), dtype=float), "opportunities", "unsupported")
    df = pd.DataFrame(rows)
    unique(df, ["player_id","endpoint_id","window_id"])
    return df


def joint(spine, feat, out, unavailable=()):
    pieces, summary = [], []
    for drill in DRILLS:
        f = feat[feat.canonical_drill_name.eq(drill)]
        good = f.quality_flag.isin(["PASS","PARTIAL_REJECTED"]) & f.n_valid_attempts.ge(1) & (
            number(f[SPEED]) > 0)
        sensors = set(f.loc[good,"player_id"])
        for (pos, endpoint), block in out.groupby(["combine_position","endpoint_id"], dropna=False):
            b = block.merge(spine[["player_id","core","extended"]], validate="1:1", on="player_id")
            available = endpoint not in unavailable and endpoint not in ("coverage_exposure","unsupported")
            for baseline in ["core","extended"]:
                for threshold in [20,50,100]:
                    labels = dict(endpoint_id=endpoint, combine_position=pos, drill=drill,
                                  baseline=baseline, threshold=threshold, available=available)
                    masks = dict(linked=b.n_reg_games.gt(0), exposed=b.n_opportunities.ge(threshold),
                                 measurable=b.outcome_value.notna() & available,
                                 complete=b[baseline], sensor=b.player_id.isin(sensors))
                    detail = b[["player_id","season","n_opportunities","n_observed"]].assign(**labels)
                    detail["reason"] = "ELIGIBLE"
                    for stage, mask in reversed(list(masks.items())):
                        detail.loc[~mask,"reason"] = {"linked":"NO_REG_GAMES","exposed":"BELOW_MIN_EXPOSURE",
                            "measurable":"UNKNOWN_OUTCOME","complete":"INCOMPLETE_BASELINE",
                            "sensor":"INVALID_SENSOR"}[stage]
                    detail.loc[b.n_opportunities.eq(0) & masks["linked"],"reason"] = "ZERO_OPPORTUNITIES"
                    if not available:
                        detail["reason"] = "UNAVAILABLE"
                    detail["eligible"] = detail.reason.eq("ELIGIBLE")
                    pieces.append(detail)
                    for year in ["ALL", *sorted(b.season.unique())]:
                        keep = b.season.notna() if year == "ALL" else b.season.eq(year)
                        ids = set(b.loc[keep,"player_id"])
                        row = dict(labels, draft_year=str(year), prospects=len(ids))
                        for stage, mask in masks.items():
                            before = int(keep.sum())
                            keep = keep & mask
                            row[stage] = int(keep.sum())
                            row["lost_"+stage] = before - row[stage]
                            assert row[stage] <= before
                            ids &= set(b.loc[mask,"player_id"])
                        selected = detail.eligible
                        if year != "ALL":
                            selected = selected & detail.season.eq(year)
                        assert ids == set(detail.loc[selected,"player_id"]) and len(ids) == row["sensor"]
                        row["observations_exposed"] = int(b.loc[
                            masks["exposed"] & (b.season.eq(year) if year != "ALL" else True),
                            "n_observed"].sum())
                        summary.append(row)
    detail = pd.concat(pieces, ignore_index=True)
    unique(detail, ["player_id","endpoint_id","drill","baseline","threshold"])
    return detail, pd.DataFrame(summary)
