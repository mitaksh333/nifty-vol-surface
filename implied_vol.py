from black_scholes import bs_price


def implied_vol(price, S, K, T, r, kind="call", lo=1e-4, hi=5.0, tol=1e-8):
    """Find the volatility that makes the Black-Scholes price match a market price.

    Method: bisection. Keep a low guess and a high guess for volatility,
    try the midpoint, and throw away the half that cannot contain the answer.
    Returns nan if no volatility between lo and hi can produce this price.
    """
    if bs_price(S, K, T, r, lo, kind) > price or bs_price(S, K, T, r, hi, kind) < price:
        return float("nan")

    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if bs_price(S, K, T, r, mid, kind) > price:
            hi = mid   # midpoint prices too high, so the answer is below it
        else:
            lo = mid   # midpoint prices too low, so the answer is above it
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)


if __name__ == "__main__":
    S, T, r = 25000, 30 / 365, 0.065

    # Round-trip test: pick a volatility, compute the price, then recover the volatility
    tests = [
        (25000, "call", 0.12),
        (24000, "put", 0.18),
        (26000, "call", 0.10),
        (25500, "put", 0.15),
    ]
    print("strike  kind  true vol   price    recovered vol")
    for K, kind, sigma in tests:
        price = bs_price(S, K, T, r, sigma, kind)
        iv = implied_vol(price, S, K, T, r, kind)
        print(f"{K:6d}  {kind:4s}  {sigma:8.4f}  {price:7.2f}  {iv:13.4f}")