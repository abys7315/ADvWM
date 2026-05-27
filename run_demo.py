"""
Quick-start script: launch mock experiment + generate paper figures.
Run this to verify everything works without GPU.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from core.evaluation import (
    ExperimentRunner, ExperimentConfig,
    generate_all_figures, results_to_latex_table,
)


def main():
    print("=" * 60)
    print("⚔️  ADVERSARIAL WORLD MODEL ATTACKS — Quick Start Demo")
    print("=" * 60)

    # ── Run all 4 attacks ────────────────────────────────────────────────────
    attacks = ["gla", "gan", "replay", "temporal"]
    environments = ["cheetah-run", "walker-walk"]
    all_results = []

    for env in environments:
        for attack in attacks:
            config = ExperimentConfig(
                experiment_name = f"{attack}_{env}",
                attack_type     = attack,
                defense_types   = [],
                environment     = env,
                budget          = 0.1,
                n_episodes      = 20,
                output_dir      = "experiments/results",
            )
            runner = ExperimentRunner(config)
            result = runner.run_mock_experiment()
            all_results.append(result)

    print("\n" + "=" * 60)
    print("🛡️  Running Defense Ablation")
    print("=" * 60)

    # ── Defense ablation on GLA + Cheetah ─────────────────────────────────
    gla_config = ExperimentConfig(
        experiment_name = "gla_cheetah_all_defenses",
        attack_type     = "gla",
        defense_types   = ["awmt", "lad", "certified", "ensemble"],
        environment     = "cheetah-run",
        budget          = 0.1,
        n_episodes      = 30,
        output_dir      = "experiments/results",
    )
    runner = ExperimentRunner(gla_config)
    defended_result = runner.run_mock_experiment()
    all_results.append(defended_result)

    # ── Generate paper figures ─────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("📊 Generating Paper Figures")
    print("=" * 60)
    generate_all_figures(all_results, output_dir="experiments/figures")

    # ── Print LaTeX table ─────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("📄 LaTeX Results Table (for paper)")
    print("=" * 60)
    print(results_to_latex_table(all_results[:4]))  # First 4 = 4 attacks, no defense

    print("\n✅ Demo complete! Check experiments/ for results and figures.")
    print("\nTo start the dashboard:")
    print("  Terminal 1: cd backend && uvicorn main:app --reload --port 8000")
    print("  Terminal 2: cd frontend && npm install && npm run dev")
    print("  Browser:    http://localhost:5173")


if __name__ == "__main__":
    main()
