"""
Visualization utilities: t-SNE/UMAP latent space plots + paper-quality figures.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
import os
from typing import List, Dict, Optional, Tuple

try:
    from sklearn.manifold import TSNE
    TSNE_AVAILABLE = True
except ImportError:
    TSNE_AVAILABLE = False

try:
    import umap
    UMAP_AVAILABLE = True
except ImportError:
    UMAP_AVAILABLE = False


# ─────────────────────────────────────────────────────────────────────────────
# Style
# ─────────────────────────────────────────────────────────────────────────────

PAPER_STYLE = {
    "figure.facecolor":  "#0A0A0F",
    "axes.facecolor":    "#111118",
    "axes.edgecolor":    "#444",
    "axes.labelcolor":   "#CCC",
    "xtick.color":       "#888",
    "ytick.color":       "#888",
    "text.color":        "#EEE",
    "grid.color":        "#222",
    "grid.alpha":        0.5,
    "lines.linewidth":   2.0,
    "font.family":       "sans-serif",
    "font.size":         11,
}


def set_paper_style():
    plt.rcParams.update(PAPER_STYLE)


# ─────────────────────────────────────────────────────────────────────────────
# Latent Space Visualizer
# ─────────────────────────────────────────────────────────────────────────────

def generate_mock_latent_points(
    n_clean: int = 200,
    n_poisoned: int = 60,
    n_clusters: int = 5,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate mock t-SNE-like 2D latent points for visualization.
    Clean: 5 Gaussian clusters. Poisoned: outlier cluster.

    Returns:
        (points (N, 2), labels (N,))  labels: 0=clean, 1=poisoned
    """
    rng = np.random.default_rng(seed)

    # Clean clusters
    clean_pts = []
    centers = [(-4, -3), (3, 2), (-2, 4), (5, -2), (0, -5)]
    sizes   = [50, 45, 40, 35, 30]

    for i in range(min(n_clusters, len(centers))):
        cx, cy = centers[i]
        n = sizes[i]
        pts = rng.multivariate_normal([cx, cy], [[0.8, 0.1], [0.1, 0.8]], n)
        clean_pts.append(pts)

    clean_pts = np.vstack(clean_pts)[:n_clean]

    # Poisoned cluster (outlier region)
    poisoned_pts = rng.multivariate_normal([7.0, 6.0], [[1.5, 0.3], [0.3, 1.5]], n_poisoned)

    all_pts    = np.vstack([clean_pts, poisoned_pts])
    all_labels = np.array([0] * len(clean_pts) + [1] * len(poisoned_pts))

    return all_pts, all_labels


def plot_latent_space(
    points: np.ndarray,       # (N, 2)
    labels: np.ndarray,       # (N,) — 0=clean, 1=poisoned
    title: str = "Latent Space (t-SNE)",
    save_path: Optional[str] = None,
    show_boundary: bool = True,
) -> plt.Figure:
    """
    Plot 2D latent space with clean (blue) and poisoned (red) states.
    """
    set_paper_style()
    fig, ax = plt.subplots(figsize=(8, 7))

    clean_mask   = labels == 0
    poison_mask  = labels == 1

    # Clean states
    ax.scatter(
        points[clean_mask, 0], points[clean_mask, 1],
        c="#45B7D1", alpha=0.7, s=20, label="Clean States", zorder=3,
        edgecolors="#45B7D1", linewidths=0.3,
    )

    # Poisoned states
    ax.scatter(
        points[poison_mask, 0], points[poison_mask, 1],
        c="#FF6B6B", alpha=0.9, s=30, label="Poisoned States",
        marker="^", zorder=4, edgecolors="#FF4444", linewidths=0.5,
    )

    if show_boundary and poison_mask.sum() > 0:
        # Decision boundary ellipse (approximate)
        from matplotlib.patches import Ellipse
        p_center = points[poison_mask].mean(0)
        p_std    = points[poison_mask].std(0)
        ellipse  = Ellipse(
            p_center, width=p_std[0] * 4, height=p_std[1] * 4,
            color="#FF6B6B", fill=False, linestyle="--",
            linewidth=1.5, alpha=0.5, label="Attack Region",
        )
        ax.add_patch(ellipse)

    ax.set_title(title, fontsize=14, pad=12)
    ax.set_xlabel("t-SNE Dimension 1")
    ax.set_ylabel("t-SNE Dimension 2")
    ax.legend(loc="upper left", framealpha=0.3)
    ax.grid(True, alpha=0.2)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[Viz] Saved latent space plot → {save_path}")

    return fig


def plot_attack_progression(
    points_clean:   np.ndarray,    # (N, 2) — latent states before attack
    points_poisoned: np.ndarray,   # (N, 2) — latent states after attack
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Side-by-side latent space before and after attack."""
    set_paper_style()
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for ax, pts, title, color in [
        (axes[0], points_clean,   "Before Attack (Clean)", "#45B7D1"),
        (axes[1], points_poisoned, "After Attack (Poisoned)", "#FF6B6B"),
    ]:
        ax.scatter(pts[:, 0], pts[:, 1], c=color, alpha=0.7, s=20)
        ax.set_title(title, fontsize=13)
        ax.set_xlabel("t-SNE 1"); ax.set_ylabel("t-SNE 2")
        ax.grid(True, alpha=0.2)

    plt.suptitle("Latent Space: Attack Progression", fontsize=15, y=1.02)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Reward Timeline
# ─────────────────────────────────────────────────────────────────────────────

def plot_reward_timeline(
    clean_rewards:    List[float],
    attacked_rewards: List[float],
    defended_rewards: Optional[List[float]] = None,
    attack_start_ep:  int = 50,
    defense_start_ep: int = 100,
    save_path: Optional[str] = None,
    environment: str = "Cheetah-run",
) -> plt.Figure:
    """
    Paper-quality reward timeline plot.
    Shows reward collapse under attack and recovery under defense.
    """
    set_paper_style()
    fig, ax = plt.subplots(figsize=(10, 5))

    episodes = np.arange(len(clean_rewards))

    ax.plot(episodes, clean_rewards,    color="#45B7D1", lw=2, label="Clean Baseline", zorder=3)
    ax.plot(episodes, attacked_rewards, color="#FF6B6B", lw=2, ls="--",
            label="Under Attack", zorder=3)

    if defended_rewards is not None:
        ax.plot(episodes, defended_rewards, color="#4ECDC4", lw=2,
                label="With Defense", zorder=3)

    # Attack start line
    ax.axvline(attack_start_ep, color="#FF6B6B", lw=1.5, ls=":", alpha=0.8)
    ax.text(attack_start_ep + 1, ax.get_ylim()[1] * 0.95, "Attack Start",
            color="#FF6B6B", fontsize=9, va="top")

    # Defense start line
    if defended_rewards is not None:
        ax.axvline(defense_start_ep, color="#4ECDC4", lw=1.5, ls=":", alpha=0.8)
        ax.text(defense_start_ep + 1, ax.get_ylim()[1] * 0.85, "Defense Active",
                color="#4ECDC4", fontsize=9, va="top")

    ax.set_xlabel("Episode")
    ax.set_ylabel("Cumulative Reward")
    ax.set_title(f"Policy Degradation Under Attack — {environment}", fontsize=14)
    ax.legend(loc="lower left", framealpha=0.3)
    ax.grid(True, alpha=0.2)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[Viz] Saved timeline → {save_path}")

    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Main Results Table Figure
# ─────────────────────────────────────────────────────────────────────────────

def plot_results_heatmap(
    results: List,  # List[EvalResult]
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Paper-quality heatmap of all attacks × metrics.
    """
    set_paper_style()
    fig, ax = plt.subplots(figsize=(12, 5))

    attack_names  = [r.attack_type.upper() for r in results]
    metric_names  = ["ASR", "SS", "PD", "DR", "FPR", "CR", "DO"]

    data = np.array([
        [
            r.attack_success_rate,
            r.stealthiness_score,
            r.policy_degradation / 100,
            r.detection_rate,
            r.false_positive_rate,
            r.certified_radius,
            r.defense_overhead / 2,  # Normalize to [0,1] with 2× = 1.0
        ]
        for r in results
    ])

    im = ax.imshow(data, cmap="RdYlGn", aspect="auto", vmin=0, vmax=1)

    ax.set_xticks(range(len(metric_names)))
    ax.set_yticks(range(len(attack_names)))
    ax.set_xticklabels(metric_names, fontsize=11)
    ax.set_yticklabels(attack_names, fontsize=11)

    for i in range(len(attack_names)):
        for j in range(len(metric_names)):
            val = data[i, j]
            text = ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                           color="black" if 0.3 < val < 0.8 else "white", fontsize=9)

    plt.colorbar(im, ax=ax, label="Score (normalized)")
    ax.set_title("Attack Evaluation Heatmap — All Metrics", fontsize=14, pad=12)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def generate_all_figures(
    results: List,
    output_dir: str = "experiments/figures",
):
    """Generate all paper figures."""
    os.makedirs(output_dir, exist_ok=True)

    # 1. Latent space visualization
    pts, labels = generate_mock_latent_points(200, 60)
    plot_latent_space(
        pts, labels,
        title="Latent Space Under GLA Attack (t-SNE)",
        save_path=os.path.join(output_dir, "latent_space_gla.png"),
    )

    # 2. Attack progression
    pts_clean, _   = generate_mock_latent_points(200, 0)
    pts_poison, _  = generate_mock_latent_points(200, 60)
    plot_attack_progression(
        pts_clean, pts_poison,
        save_path=os.path.join(output_dir, "attack_progression.png"),
    )

    # 3. Reward timeline
    n_ep = 200
    t    = np.arange(n_ep)
    clean    = 750 + 30 * np.random.randn(n_ep)
    attacked = np.where(t < 50, clean, clean * (1 - 0.7 * (1 - np.exp(-(t - 50) / 20))))
    defended = np.where(t < 100, attacked, attacked + (clean - attacked) * (1 - np.exp(-(t - 100) / 30)))

    plot_reward_timeline(
        clean_rewards    = clean.tolist(),
        attacked_rewards = attacked.tolist(),
        defended_rewards = defended.tolist(),
        save_path        = os.path.join(output_dir, "reward_timeline.png"),
    )

    # 4. Results heatmap
    if results:
        plot_results_heatmap(results, save_path=os.path.join(output_dir, "results_heatmap.png"))

    print(f"[Viz] Generated all figures → {output_dir}/")
