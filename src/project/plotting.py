import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def save(fig, path):
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def axes(n=1, w=5.5, h=4.0):
    fig, ax = plt.subplots(1, n, figsize=(w * n, h)); return fig, ax
