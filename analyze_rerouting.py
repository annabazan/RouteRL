"""Summarize a rerouting run from the episode CSVs.

Usage:
    python analyze_rerouting.py [records_folder] [--test-days N]

Phases are inferred from the files: days without AVs are human learning, the last
N days with AVs are the test (default 20, as in main_rerouting.py), the rest is training.
"""

import argparse
import glob
import os
import re

import pandas as pd


def load(records_folder):
    files = glob.glob(os.path.join(records_folder, "episodes", "ep*.csv"))
    if not files:
        raise SystemExit(f"No episode files in {records_folder}/episodes")
    frames = []
    for f in files:
        ep = int(re.search(r"ep(\d+)\.csv$", f).group(1))
        frames.append(pd.read_csv(f).assign(ep=ep))
    return pd.concat(frames, ignore_index=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("records_folder", nargs="?", default="training_records")
    parser.add_argument("--test-days", type=int, default=20)
    args = parser.parse_args()

    df = load(args.records_folder)
    av_eps = sorted(df.loc[df.kind == "AV", "ep"].unique())
    if not av_eps:
        raise SystemExit("No AV days found (run stopped before mutation?)")
    first_av, last_ep = av_eps[0], max(av_eps)
    test_start = max(first_av, last_ep - args.test_days + 1)
    av_ids = set(df.loc[df.kind == "AV", "id"].unique())

    def phase(ep):
        if ep < first_av:
            return "1 human learning"
        return "3 test" if ep >= test_start else "2 training"

    df["phase"] = df.ep.map(phase)
    df["group"] = df.id.map(lambda i: "AV (same agents)" if i in av_ids else "humans")
    # before mutation compare with the last days of human learning only
    baseline = df[(df.ep < first_av) & (df.ep >= first_av - args.test_days)]
    after = df[df.ep >= first_av]

    print(f"Days: human learning 1-{first_av - 1}, training {first_av}-{test_start - 1}, "
          f"test {test_start}-{last_ep} | AVs: {len(av_ids)}, humans: {df[df.ep == last_ep].kind.eq('Human').sum()}\n")

    print("Mean travel time [min] (before mutation = last", args.test_days, "human-learning days):")
    tt = pd.concat([baseline.assign(phase="0 before mutation"), after])
    print(tt.pivot_table(index="phase", columns="group", values="travel_time", aggfunc="mean").round(3).to_string(), "\n")

    if "decisions" in df:
        av = after[after.kind == "AV"]
        aggs = dict(decisions=("decisions", "sum"), reroutes=("reroutes", "sum"))
        if "non_fastest" in df:  # options mode: decisions where a slower-than-fastest exit was picked
            aggs["non_fastest"] = ("non_fastest", "sum")
        per_day = av.groupby(["phase", "ep"]).agg(**aggs)
        summary = per_day.groupby("phase").mean()
        summary["reroute share"] = summary.reroutes / summary.decisions
        if "non_fastest" in summary:
            summary["non-fastest share"] = summary.non_fastest / summary.decisions
        summary["decisions per AV"] = summary.decisions / len(av_ids)
        print("AV decisions per day:")
        print(summary.round(2).to_string(), "\n")

        test = av[av.phase == "3 test"]
        before = baseline[baseline.id.isin(av_ids)].groupby("id").travel_time.mean().rename("tt before (human)")
        per_av = test.groupby("id").agg(tt_test=("travel_time", "mean"), tt_test_sd=("travel_time", "std"),
                                        decisions=("decisions", "mean"), reroutes=("reroutes", "mean"),
                                        **({"non_fastest": ("non_fastest", "mean")} if "non_fastest" in test else {}))
        per_av = per_av.join(before)
        per_av["tt change"] = per_av.tt_test - per_av["tt before (human)"]
        print("Per AV in the test phase (means per day):")
        print(per_av.round(2).to_string())
    else:
        print("No 'decisions'/'reroutes' columns (run made before they were added).")


if __name__ == "__main__":
    main()
