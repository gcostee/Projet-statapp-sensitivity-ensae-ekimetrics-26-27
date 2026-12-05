"""MCMC convergence diagnostics."""

from __future__ import annotations

__all__ = ["convergence_report"]


def convergence_report(idata, var_names, rhat_max=1.01, ess_min=400):
    """R-hat, bulk ESS and divergences in one table, with a verdict."""
    import arviz as az

    summ = az.summary(idata, var_names=var_names, kind="diagnostics")
    n_div = int(idata.sample_stats["diverging"].sum())
    ok = bool((summ["r_hat"] <= rhat_max).all() and (summ["ess_bulk"] >= ess_min).all()
              and n_div == 0)
    print(f"R-hat max {summ['r_hat'].max():.3f} | bulk ESS min {summ['ess_bulk'].min():.0f} "
          f"| divergences {n_div} -> {'OK' if ok else 'INSPECT'}")
    return ok, summ
