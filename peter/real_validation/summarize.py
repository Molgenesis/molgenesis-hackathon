"""Turn the score_frames.py CSVs into the four validation results and one figure.

    python summarize.py --toat results/toat_frames.csv --known results/known_maps.csv
"""
import argparse

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

MARGIN = 0.05  # r gap below which no decision is reported; chosen after seeing these frames


def pick(df, frame, cands):
    sub = df[(df.frame == frame) & df.candidate.isin(cands)]
    return sub.sort_values("chi2_red").iloc[0].candidate


def r_of(df, frame, cand):
    return df[(df.frame == frame) & (df.candidate == cand)].r.iloc[0]


def toat(df):
    out = []
    for f in sorted(df.frame.unique()):
        truth = "TOAT" if "COR-TOAT" in f else "TOAT_Cl_2Br"
        other = "TOAT_Cl_2Br" if truth == "TOAT" else "TOAT"
        ether = "TOAT_ether" if truth == "TOAT" else "TOAT_Cl_2Br_ether"
        row = dict(frame=f, truth=truth,
                   r_true_co=r_of(df, f, truth + "_co"), r_other_co=r_of(df, f, other + "_co"),
                   r_true_ether=r_of(df, f, ether),
                   h_true=df[(df.frame == f) & (df.candidate == truth + "_co")].height_index.iloc[0])
        row["halogen_correct"] = pick(df, f, [truth + "_co", other + "_co"]) == truth + "_co"
        row["margin"] = row["r_true_co"] - row["r_other_co"]
        row["decided"] = abs(row["margin"]) >= MARGIN
        row["carbonyl_beats_ether"] = pick(df, f, [truth + "_co", ether]) == truth + "_co"
        if truth == "TOAT_Cl_2Br":
            row["r_tilted"] = r_of(df, f, "TOAT_Cl_2Br_ether_tilt")
            row["r_flat"] = r_of(df, f, "TOAT_Cl_2Br_ether")
        out.append(row)
    return pd.DataFrame(out)


def known(df):
    out = []
    for f in sorted(df.frame.unique()):
        truth = "H2Pc" if f.startswith("H2Pc") else "PTCDA"
        ranked = df[df.frame == f].sort_values("chi2_red").reset_index(drop=True)
        rank = ranked.index[ranked.candidate == truth][0] + 1
        out.append(dict(frame=f, truth=truth, rank=rank, n=len(ranked), top=ranked.candidate[0],
                        r_top=ranked.r[0], r_truth=ranked.r[rank - 1],
                        r_second=ranked.r[1], decided=ranked.r[0] - ranked.r[1] >= MARGIN))
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--toat", default="results/toat_frames.csv")
    ap.add_argument("--known", default="results/known_maps.csv")
    args = ap.parse_args()

    t = toat(pd.read_csv(args.toat))
    t.round(3).to_csv("results/toat_summary.csv", index=False)
    cl = t[t.truth == "TOAT_Cl_2Br"]
    print(f"1. Pose (20 Cl-2Br frames): median r tilted {cl.r_tilted.median():.2f}, flat {cl.r_flat.median():.2f}")
    print(f"2. Halogen, carbonyl TOAT vs carbonyl Cl-2Br: {t.halogen_correct.sum()}/{len(t)} correct")
    d = t[t.decided]
    print(f"   with margin >= {MARGIN}: {len(d)} decided, {d.halogen_correct.sum()} correct, {len(t) - len(d)} no decision")
    print(f"3. Bridge, carbonyl vs ether for the true molecule: {t.carbonyl_beats_ether.sum()}/{len(t)}; "
          f"median |r diff| {(t.r_true_co - t.r_true_ether).abs().median():.3f}")

    k = known(pd.read_csv(args.known))
    k.round(3).to_csv("results/known_summary.csv", index=False)
    print("4. Known molecules on ResolveFusion maps:")
    print(k[["frame", "rank", "n", "top", "r_top", "r_truth", "decided"]].round(2).to_string(index=False))

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    ax[0].plot(cl.frame.str[-3:], cl.r_tilted, "o-", label="tilted 2.5° (batch 001)")
    ax[0].plot(cl.frame.str[-3:], cl.r_flat, "o-", label="flat, same backbone height")
    ax[0].set(title="Pose: Cl-2Br simulation vs real Cl-2Br frames", ylabel="best r", xlabel="scan")
    ax[1].plot(t.frame.str[-3:], t.margin, "o")
    ax[1].axhspan(-MARGIN, MARGIN, color="0.85", label="no decision")
    ax[1].axhline(0, color="k", lw=0.8)
    ax[1].set(title="Halogen: r(true) − r(other), carbonyl structures", xlabel="scan")
    ax[2].plot(t.frame.str[-3:], t.r_true_co - t.r_true_ether, "o")
    ax[2].axhline(0, color="k", lw=0.8)
    ax[2].set(title="Bridge: r(C=O) − r(O) for the true molecule", xlabel="scan")
    for a in ax:
        a.tick_params(axis="x", labelrotation=90, labelsize=7)
        a.legend(fontsize=8) if a.get_legend_handles_labels()[0] else None
    plt.tight_layout()
    plt.savefig("results/real_validation.png", dpi=150)
    print("saved results/real_validation.png")


if __name__ == "__main__":
    main()
