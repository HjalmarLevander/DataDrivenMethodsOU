"""Entry signals."""

from .models import m_star


def posterior_gate(price, centre_draws, s_draws, c, side, p0, u0):
    """Proposal eq. (4): enter only if a share p0 of posterior draws puts the price beyond the boundary
    on the trade's side, and the threshold noise U = sd(m*) / mean(m*) is at most u0."""
    m = m_star(s_draws, c)
    beyond = price <= centre_draws - m if side > 0 else price >= centre_draws + m
    return beyond.mean() >= p0 and m.std() / m.mean() <= u0
