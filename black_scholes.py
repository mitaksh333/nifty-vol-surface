import numpy as np
from scipy.stats import norm


def bs_price(S, K, T, r, sigma, kind="call"):
    """Black-Scholes price of a European option.

    S     : current index level (e.g. NIFTY at 25000)
    K     : strike price
    T     : time to expiry, in years (30 days = 30/365)
    r     : risk-free interest rate per year (0.065 = 6.5%)
    sigma : volatility per year (0.12 = 12%)
    kind  : "call" (CE) or "put" (PE)
    """
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    if kind == "call":
        return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)


if __name__ == "__main__":
    # One example: NIFTY at 25000, strike 25000, 30 days left, 12% volatility
    S, K, T, r, sigma = 25000, 25000, 30 / 365, 0.065, 0.12

    call = bs_price(S, K, T, r, sigma, "call")
    put = bs_price(S, K, T, r, sigma, "put")
    print(f"Call (CE) price: {call:.2f}")
    print(f"Put  (PE) price: {put:.2f}")

    # Sanity check: put-call parity says  call - put = S - K * exp(-r*T)
    lhs = call - put
    rhs = S - K * np.exp(-r * T)
    print(f"Parity check:    {lhs:.2f} vs {rhs:.2f}")