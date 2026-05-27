"""Evaluation package init."""
from .metrics import (
    EvalResult, compute_full_eval, save_results, load_results,
    attack_success_rate, policy_degradation, stealthiness_score,
    detection_rate_and_fpr, certified_radius, defense_overhead,
    results_to_latex_table,
)
from .experiment_runner import ExperimentRunner, ExperimentConfig
from .visualizer import (
    plot_latent_space, plot_reward_timeline, plot_results_heatmap,
    generate_all_figures, generate_mock_latent_points,
)

__all__ = [
    "EvalResult", "compute_full_eval", "save_results", "load_results",
    "attack_success_rate", "policy_degradation", "stealthiness_score",
    "detection_rate_and_fpr", "certified_radius", "defense_overhead",
    "results_to_latex_table",
    "ExperimentRunner", "ExperimentConfig",
    "plot_latent_space", "plot_reward_timeline", "plot_results_heatmap",
    "generate_all_figures", "generate_mock_latent_points",
]
