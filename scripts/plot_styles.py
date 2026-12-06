"""Shared optimizer encoding for scientific report figures."""
PRETRAIN_COLORS = {"adamw": "#0072B2", "muon": "#D55E00"}


def pair_style(pair):
    pre, ft = pair
    return {"color": PRETRAIN_COLORS[pre], "ls": "-" if pre == ft else "--"}
