"""Compatibility imports; proposal inference lives in project.models."""

from project.models import (
    JointMH,
    JointMLE,
    LOGH,
    joint_mle,
    log_prior,
    log_post,
    log_init,
    _profile,
)
from ..registry import register

register("mcmc", JointMH)
register("mle_joint", JointMLE)
