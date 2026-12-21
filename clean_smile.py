import glob

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from smile import EXPIRY, R, add_iv, load_nifty_options


def otm_only(chain):
    """Keep one option per strike: the out-of-the-money one.

    Below the forward that is the put, above it the call. These are the
    actively traded contracts, so their closing prices are reliable.
    """
    F = chain["forward"].iloc[0]
    is_otm = ((chain["kind"] == "put") & (chain["strike"] < F)) | \
             ((chain["kind"] == "call") & (chain["strike"] >= F))
    return chain[is_otm].sort_values("strike").reset_index(drop=True)


if __name__ == "__main__":
    path = glob.glob("data/BhavCopy_NSE_FO*.csv")[0]
    options = load_nifty_options(path)
    chain = add_iv(options[options["expiry"] == pd.Timestamp(EXPIRY)], R)

    F = chain["forward"].iloc[0]
    days = round(chain["T"].iloc[0] * 365)
    near = chain[(chain["strike"] > 0.94 * F) & (chain["strike"] < 1.06 * F)]
    clean = otm_only(near)
    print(f"All options near the forward: {len(near)}")
    print(f"Kept (out-of-the-money only): {len(clean)}")

    # Roughness: average jump in IV from one strike to the next, in percentage points
    for name, part in [("calls only", near[near["kind"] == "call"]),
                       ("puts only", near[near["kind"] == "put"]),
                       ("clean smile", clean)]:
        jumps = part.sort_values("strike")["iv"].diff().abs().mean() * 100
        print(f"Average strike-to-strike jump, {name:11s}: {jumps:.3f}")

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(near["strike"], near["iv"] * 100, "o", color="#b8b8b8", markersize=4,
            label="All quotes (calls and puts)")
    ax.plot(clean["strike"], clean["iv"] * 100, "o-", color="#257de0", linewidth=2,
            markersize=4.5, markeredgecolor="white", markeredgewidth=0.8,
            label="Clean smile (out-of-the-money only)")
    ax.axvline(F, color="#666666", linestyle="--", linewidth=1)
    lo, hi = near["iv"].min() * 100, near["iv"].max() * 100
    ax.set_ylim(lo - 0.12 * (hi - lo), hi + 0.10 * (hi - lo))
    ax.annotate(f"forward {F:,.0f}", xy=(F, 0), xycoords=("data", "axes fraction"),
                xytext=(6, 6), textcoords="offset points", color="#666666", fontsize=9)
    ax.annotate("\u2190 puts used", xy=(F, 1), xycoords=("data", "axes fraction"),
                xytext=(-8, -14), textcoords="offset points", ha="right", color="#666666", fontsize=9)
    ax.annotate("calls used \u2192", xy=(F, 1), xycoords=("data", "axes fraction"),
                xytext=(8, -14), textcoords="offset points", ha="left", color="#666666", fontsize=9)
    ax.set_xlabel("Strike")
    ax.set_ylabel("Implied volatility (%)")
    ax.set_title(f"NIFTY clean volatility smile, expiry {EXPIRY} ({days} days)", loc="left", pad=30)
    ax.grid(color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, borderaxespad=0.2)
    fig.tight_layout()
    fig.savefig("clean_smile.png", dpi=160)
    print("\nSaved clean_smile.png")