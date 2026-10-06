"""Bertram threshold rules: point estimate, and the uncertainty-aware version.

`BertramPointRule` is the cost-aware but uncertainty-blind rule -- it takes the
posterior mean, computes m*, and trades it. This is Bertram (2010) as written.

`BertramPosteriorRule` is the proposal's contribution. It differs in two ways:

1. It enters on a LOWER QUANTILE of p(m* | D) rather than the mean. Entering at
   the mean threshold when the threshold is uncertain is not neutral -- the
   payoff is asymmetric around the optimum, so a conservative quantile is the
   natural hedge against having underestimated s.

2. It refuses to trade when the Noise-to-Signal Ratio Std(m*)/Mean(m*) exceeds
   a cap: if the data cannot pin down where to enter, do not enter.

Essential control (do not skip): a rule that trades less will usually show a
better Sharpe and smaller drawdown for reasons that have nothing to do with
uncertainty. Compare against a volatility filter matched to the same trade
count before claiming the NSR gate did anything. See mission/PLAN.md.
"""
from __future__ import annotations

import numpy as np

from ..core.bertram import m_star
from ..models.base import Posterior
from .base import Decision, Rule


class BertramPointRule(Rule):
    """Cost-aware thresholds from a single (kappa, s). Uncertainty-blind."""

    name = "bertram_point"

    def __init__(self, exit_frac: float = 0.0) -> None:
        #: exit band as a fraction of the entry band; 0 reproduces Bertram's
        #: symmetric long-at--m / reverse-at-+m band switching.
        self.exit_frac = exit_frac

    def _band(self, post: Posterior, c: float) -> float:
        return float(m_star(float(np.mean(post.s)), c))

    def decide(self, x: float, post: Posterior, c: float, position: int) -> Decision:
        enter = self._band(post, c)
        leave = self.exit_frac * enter

        if position != 0:
            if (position > 0 and x >= -leave) or (position < 0 and x <= leave):
                return Decision(0, enter, "exit")
            return Decision(position, enter, "hold")

        if x <= -enter:
            return Decision(+1, enter, "entry")
        if x >= enter:
            return Decision(-1, enter, "entry")
        return Decision(0, enter, "inside_band")


class BertramPosteriorRule(BertramPointRule):
    """Quantile entry on p(m* | D) with an NSR gate.

    Parameters
    ----------
    quantile : which quantile of p(m* | D) to enter at. 0.5 is the median, which
        is nearly the point rule; lower values are MORE aggressive (a smaller
        band), higher values more conservative. Pick on validation only.
    nsr_cap : refuse to trade when Std(m*)/Mean(m*) exceeds this. None disables
        the gate, which is useful for isolating the quantile effect from the
        gate effect -- report both separately.
    """

    name = "bertram_posterior"

    def __init__(self, quantile: float = 0.75, nsr_cap: float | None = 0.35,
                 exit_frac: float = 0.0) -> None:
        super().__init__(exit_frac=exit_frac)
        if not 0.0 < quantile < 1.0:
            raise ValueError("quantile must be in (0, 1)")
        self.quantile = quantile
        self.nsr_cap = nsr_cap

    def decide(self, x: float, post: Posterior, c: float, position: int) -> Decision:
        draws = post.m_star_draws(c)
        enter = float(np.quantile(draws, self.quantile))
        leave = self.exit_frac * enter
        nsr = post.nsr(c)

        if position != 0:
            # The gate blocks new risk; it never traps an existing position,
            # which would conflate entry quality with exit timing.
            if (position > 0 and x >= -leave) or (position < 0 and x <= leave):
                return Decision(0, enter, "exit", {"nsr": nsr})
            return Decision(position, enter, "hold", {"nsr": nsr})

        if self.nsr_cap is not None and nsr > self.nsr_cap:
            return Decision(0, enter, "nsr_gate", {"nsr": nsr})

        if x <= -enter:
            return Decision(+1, enter, "entry", {"nsr": nsr})
        if x >= enter:
            return Decision(-1, enter, "entry", {"nsr": nsr})
        return Decision(0, enter, "inside_band", {"nsr": nsr})


class VolatilityFilterRule(BertramPointRule):
    """CONTROL: point-estimate bands, but skip trades when s is in its top decile.

    This exists so that "the uncertainty gate helped" cannot be confused with
    "trading less helped". Calibrate `s_cap` so this rule takes about the same
    number of trades as the posterior rule, then compare. If the two perform
    alike, the NSR gate is a volatility filter in disguise.
    """

    name = "vol_filter"

    def __init__(self, s_cap: float, exit_frac: float = 0.0) -> None:
        super().__init__(exit_frac=exit_frac)
        self.s_cap = s_cap

    def decide(self, x: float, post: Posterior, c: float, position: int) -> Decision:
        s = float(np.mean(post.s))
        if position == 0 and s > self.s_cap:
            return Decision(0, self._band(post, c), "vol_gate", {"s": s})
        return super().decide(x, post, c, position)
