# Figures 1-2 of the Methods section: PRABE pipeline and network architecture.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from prabe_common import FIG_PATH

plt.rcParams.update({"font.family": "serif", "font.size": 9, "savefig.dpi": 300, "savefig.bbox": "tight"})
BLUE, LIGHT, GRAY, TEXT = "#257de0", "#e3eefb", "#f0efec", "#191919"


def box(ax, x, y, w, h, title, body="", fc=GRAY, ec="#8a8a8a", bold=True):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                fc=fc, ec=ec, lw=1.0))
    ax.text(x + w / 2, y + h - 0.2, title, ha="center", va="top", fontsize=8.0,
            fontweight="bold" if bold else "normal", color=TEXT)
    if body:
        ax.text(x + w / 2, y + h - 0.72, body, ha="center", va="top", fontsize=7.0, color=TEXT,
                linespacing=1.35)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color="#555555", lw=1.1, shrinkA=0, shrinkB=0))


# ---------------- Figure 1: pipeline ------------------------------------------
fig, ax = plt.subplots(figsize=(7.4, 5.0))
ax.set_xlim(0, 15)
ax.set_ylim(0, 10)
ax.axis("off")
W, H = 4.5, 2.7
xs = (0.1, 5.25, 10.4)
box(ax, xs[0], 7.1, W, H, "1. Sensing in the home",
    "Wearable (heart rate,\naccelerometer, steps)\nAmbient (motion, doors, plug)\nRoom (temperature, light, RH)")
box(ax, xs[1], 7.1, W, H, "2. 15-minute fusion",
    "Window statistics (mean, SD,\nmin, max, sum): 17 features\n+ sin/cos time of day\n= 19 features per window")
box(ax, xs[2], 7.1, W, H, "3. Per-resident scaling",
    "Min-max scaling fitted on the\nresident's training days only\n2-hour sequences (L = 8),\nstride 15 minutes")
box(ax, xs[2], 3.75, W, H, "4. PRABE autoencoder",
    "LSTM encoder-decoder trained\non the resident's normal days\nScore = mean squared\nreconstruction error", fc=LIGHT, ec=BLUE)
box(ax, xs[1], 3.75, W, H, "5. Personal threshold",
    "Conformal 99th percentile\nof the scores on 7 held-out\ncalibration days", fc=LIGHT, ec=BLUE)
box(ax, xs[0], 3.75, W, H, "6. Alert",
    "Score above threshold \u2192 alert\nAlert episode = run of\nconsecutive flagged sequences")
box(ax, 0.1, 0.15, 14.8, 2.85, "7. Evaluation",
    "Sequence level: PR-AUC, ROC-AUC, precision, recall, F1, specificity\n"
    "Event level: event recall, false alarms per resident per day, detection delay\n"
    "Five one-class baselines on identical splits; paired day-block bootstrap (95% CI, p-values)\n"
    "Real-world check on the TIHM dataset (day-level agitation labels)")
arrow(ax, xs[0] + W, 8.45, xs[1], 8.45)
arrow(ax, xs[1] + W, 8.45, xs[2], 8.45)
arrow(ax, xs[2] + W / 2, 7.1, xs[2] + W / 2, 6.45)
arrow(ax, xs[2], 5.1, xs[1] + W, 5.1)
arrow(ax, xs[1], 5.1, xs[0] + W, 5.1)
arrow(ax, xs[0] + W / 2, 3.75, xs[0] + W / 2, 3.0)
for ext in ("png", "pdf"):
    fig.savefig(FIG_PATH / f"Fig1_pipeline.{ext}")
plt.close(fig)

# ---------------- Figure 2: architecture (U-shaped layout) ----------------------
fig, ax = plt.subplots(figsize=(7.4, 4.0))
ax.set_xlim(0, 15)
ax.set_ylim(0, 8.2)
ax.axis("off")
W, H = 3.2, 2.2
top = [("Input", "8 windows \u00d7\n19 features", GRAY, "#8a8a8a"),
       ("LSTM, 64 units", "returns all 8 steps\nDropout 0.2", LIGHT, BLUE),
       ("LSTM, 32 units", "returns last state:\n32-value latent code", LIGHT, BLUE),
       ("RepeatVector", "latent code copied\nto 8 steps", GRAY, "#8a8a8a")]
bot = [("Dense, per step", "19 linear outputs:\nreconstruction 8 \u00d7 19", GRAY, "#8a8a8a"),
       ("LSTM, 64 units", "returns all 8 steps", LIGHT, BLUE),
       ("LSTM, 32 units", "returns all 8 steps\nDropout 0.2", LIGHT, BLUE)]
xt = [0.1 + i * 3.75 for i in range(4)]
for x, (t, b, fc, ec) in zip(xt, top):
    box(ax, x, 5.0, W, H, t, b, fc=fc, ec=ec)
for i in range(3):
    arrow(ax, xt[i] + W, 6.1, xt[i + 1], 6.1)
xb = [xt[1], xt[2], xt[3]]
for x, (t, b, fc, ec) in zip(xb, bot):
    box(ax, x, 1.6, W, H, t, b, fc=fc, ec=ec)
arrow(ax, xt[3] + W / 2, 5.0, xt[3] + W / 2, 3.8)
arrow(ax, xb[2], 2.7, xb[1] + W, 2.7)
arrow(ax, xb[1], 2.7, xb[0] + W, 2.7)
ax.text(xt[1] + W + 0.27, 7.55, "Encoder", ha="center", fontsize=9, color=BLUE, fontweight="bold")
ax.text(xb[1] + W + 0.27, 0.95, "Decoder", ha="center", fontsize=9, color=BLUE, fontweight="bold")
box(ax, 0.1, 1.6, W, H, "Anomaly score", "mean squared error\nbetween input and\nreconstruction",
    fc="white", ec="#8a8a8a")
arrow(ax, xb[0], 2.7, 0.1 + W, 2.7)
for ext in ("png", "pdf"):
    fig.savefig(FIG_PATH / f"Fig2_architecture.{ext}")
plt.close(fig)
print("saved")
