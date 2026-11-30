    max_weight: float = 0.30,
    risk_free_rate: float = 0.04,
    target_exposures: dict[str, float] | None = None,
    tolerance: float = 0.15,
    objective: str = "Minimum volatility",
) -> tuple[pd.Series, pd.Series, dict]:
    """Optimise long-only portfolio weights subject to factor exposure bands.

    neutral: Market beta target 1.0; all style factor targets 0.0.
    smart_beta: Market beta target 1.0; style targets are user-configurable.
    Each exposure must lie within target +/- tolerance.
    """
    if mode not in {"neutral", "smart_beta"}:
        raise ValueError("mode must be 'neutral' or 'smart_beta'.")
    if objective not in {"Minimum volatility", "Maximum Sharpe"}:
        raise ValueError("Unsupported optimisation objective.")
    if not 0 < max_weight <= 1:
        raise ValueError("max_weight must be greater than 0 and no more than 1.")
    if tolerance < 0:
        raise ValueError("tolerance cannot be negative.")

    tickers = list(asset_returns.columns)
    if len(tickers) < 2:
        raise ValueError("At least two assets are required.")
    if max_weight * len(tickers) < 1 - 1e-9:
        raise ValueError(
            f"Maximum weight must be at least {1 / len(tickers):.1%} "
            f"for a {len(tickers)}-stock portfolio."
        )

    common = asset_returns.index.intersection(factor_returns.index)
    aligned_returns = asset_returns.loc[common, tickers].dropna(how="any")
    if len(aligned_returns) < 60:
        raise ValueError("At least 60 overlapping daily return observations are required for optimisation.")

    mu = aligned_returns.mean().to_numpy() * TRADING_DAYS
    cov = aligned_returns.cov().to_numpy() * TRADING_DAYS
    cov = cov + np.eye(len(tickers)) * 1e-8

    betas_aligned = betas.reindex(tickers)
    if betas_aligned.isna().any().any():
        raise ValueError("Factor beta estimates are missing for one or more selected stocks.")
    B = betas_aligned.to_numpy(dtype=float)
    factor_names = list(betas_aligned.columns)

    defaults = {
        "Market": 1.0,
        "Size": 0.15,
        "Value": 0.15,
        "Momentum": 0.20,
        "Quality": 0.20,
        "Low Volatility": 0.15,
    }
    if mode == "neutral":
        targets = {name: 0.0 for name in STYLE_FACTORS}
        targets["Market"] = 1.0
    else:
        targets = {**defaults, **(target_exposures or {})}

    target_vec = np.array([targets.get(name, 0.0) for name in factor_names], dtype=float)
    tolerance_vec = np.full(len(factor_names), float(tolerance))
    if "Market" in factor_names:
        tolerance_vec[factor_names.index("Market")] = max(float(tolerance), 0.10)

    def variance(weights: np.ndarray) -> float:
        return float(weights @ cov @ weights)

    def negative_sharpe(weights: np.ndarray) -> float:
        volatility = np.sqrt(max(variance(weights), 1e-16))
        return -float((weights @ mu - risk_free_rate) / volatility)

    objective_fn = variance if objective == "Minimum volatility" else negative_sharpe
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    for j in range(B.shape[1]):
        constraints.append({
            "type": "ineq",
            "fun": lambda w, j=j: (B.T @ w)[j] - (target_vec[j] - tolerance_vec[j]),
        })
        constraints.append({
            "type": "ineq",
            "fun": lambda w, j=j: (target_vec[j] + tolerance_vec[j]) - (B.T @ w)[j],
        })

    initial = np.repeat(1.0 / len(tickers), len(tickers))
    result = minimize(
        objective_fn,
        initial,
        method="SLSQP",
        bounds=[(0.0, max_weight)] * len(tickers),
        constraints=constraints,
        options={"maxiter": 2500, "ftol": 1e-10},
    )
    if not result.success:
        raise RuntimeError(
            "Factor-constrained optimisation failed: " + result.message
            + ". Try increasing exposure tolerance, raising the maximum stock weight, "
            "or using a broader stock universe."
        )

    weights = pd.Series(result.x, index=tickers, name="Factor portfolio weight")
    exposures = portfolio_factor_exposure(weights, betas_aligned)
    portfolio_return = float(weights.to_numpy() @ mu)
    portfolio_volatility = float(np.sqrt(variance(weights.to_numpy())))
    stats = {
        "Expected return": portfolio_return,
        "Volatility": portfolio_volatility,
        "Sharpe": (portfolio_return - risk_free_rate) / max(portfolio_volatility, 1e-12),
        "Mode": mode,
        "Objective": objective,
        "Targets": targets,
        "Tolerance": tolerance,
        "Optimiser message": str(result.message),
    }
    return weights, exposures, stats
