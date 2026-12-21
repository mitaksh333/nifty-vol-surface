import glob

import matplotlib
matplotlib.use("Agg")  # draw to a file instead of opening a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from implied_vol import implied_vol

R = 0.06               # assumed risk-free interest rate (6% a year)
EXPIRY = "2026-12-29"  # which expiry date to plot


def load_nifty_options(path):
    """Read the bhavcopy and keep only NIFTY index options that traded today."""
    df = pd.read_csv(path)
    df = df[(df["TckrSymb"] == "NIFTY") & (df["FinInstrmTp"] == "IDO")]
    df = df[(df["TtlTradgVol"] > 0) & (df["ClsPric"] > 0)]

    out = pd.DataFrame({
        "expiry": pd.to_datetime(df["XpryDt"]),
        "strike": df["StrkPric"].astype(float),
        "kind": df["OptnTp"].str.strip().map({"CE": "call", "PE": "put"}),
        "price": df["ClsPric"].astype(float),
        "volume": df["TtlTradgVol"],
    })
    trade_date = pd.to_datetime(df["TradDt"].iloc[0])
    out["T"] = (out["expiry"] - trade_date).dt.days / 365  # time to expiry in years
    return out[out["T"] > 0].reset_index(drop=True)


def implied_forward(chain, r):
    """The index level the market expects at expiry, read off put-call parity.

    At the strike where the call and put cost almost the same, parity gives
    forward = strike + (call - put) * exp(r * T).
    """
    calls = chain[chain["kind"] == "call"].set_index("strike")["price"]
    puts = chain[chain["kind"] == "put"].set_index("strike")["price"]
    both = pd.concat([calls, puts], axis=1, keys=["call", "put"]).dropna()
    k = (both["call"] - both["put"]).abs().idxmin()
    T = chain["T"].iloc[0]
    return k + (both.loc[k, "call"] - both.loc[k, "put"]) * np.exp(r * T)


def add_iv(chain, r):
    """Work out implied volatility for every option of one expiry."""
    chain = chain.copy()
    T = chain["T"].iloc[0]
    F = implied_forward(chain, r)
    S_eff = F * np.exp(-r * T)  # the spot level consistent with that forward
    chain["forward"] = F
    chain["iv"] = [
        implied_vol(p, S_eff, k, T, r, kind)
        for p, k, kind in zip(chain["price"], chain["strike"], chain["kind"])
    ]
    return chain.dropna(subset=["iv"])


if __name__ == "__main__":
    path = glob.glob("data/BhavCopy_NSE_FO*.csv")[0]
    options = load_nifty_options(path)
    chain = add_iv(options[options["expiry"] == pd.Timestamp(EXPIRY)], R)

    F = chain["forward"].iloc[0]
    days = round(chain["T"].iloc[0] * 365)
    near = chain[(chain["strike"] > 0.94 * F) & (chain["strike"] < 1.06 * F)]
    print(f"Expiry {EXPIRY}: {days} days away, implied forward {F:.2f}")
    print(f"Options with a valid IV: {len(chain)} (plotting {len(near)} within 6% of the forward)")

    # Calls and puts side by side at the five strikes nearest the forward
    table = near.pivot(index="strike", columns="kind", values="iv")
    nearest = (table.index.to_series() - F).abs().nsmallest(5).index
    print("\nIV at the strikes nearest the forward:")
    print((table.loc[sorted(nearest)] * 100).round(2).to_string())

    fig, ax = plt.subplots(figsize=(9, 5.5))
    for kind, label, color in [("call", "Calls (CE)", "#257de0"), ("put", "Puts (PE)", "#f47230")]:
        part = near[near["kind"] == kind].sort_values("strike")
        ax.plot(part["strike"], part["iv"] * 100, "o-", color=color, label=label,
                linewidth=2, markersize=4.5, markeredgecolor="white", markeredgewidth=0.8)
    ax.axvline(F, color="#666666", linestyle="--", linewidth=1)
    ax.annotate(f"forward {F:,.0f}", xy=(F, 1), xycoords=("data", "axes fraction"),
                xytext=(6, -14), textcoords="offset points", color="#666666", fontsize=9)
    ax.set_xlabel("Strike")
    ax.set_ylabel("Implied volatility (%)")
    ax.set_title(f"NIFTY volatility smile, expiry {EXPIRY} ({days} days)", loc="left")
    ax.grid(color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig("smile.png", dpi=160)
    print("\nSaved smile.png")