# Test-Time Evasion Attacks (MNIST)

This project implements an end-to-end adversarial robustness workflow:

- Baseline CNN on MNIST
- FGSM attack
- PGD attack
- Adversarial training defense (FGSM-based)
- Plots and tables saved for report-ready usage

## Files

- `src/experiment.py` — full training/attack/defense pipeline
- `run_experiments.sh` — reproducible execution script that installs deps and runs everything
- `adversarial_attacks_mnist.ipynb` — runnable notebook entrypoint
- `outputs/` — generated models, metrics, plots, and logs

## Run

```bash
chmod +x run_experiments.sh
./run_experiments.sh
```

## Generated artifacts

After a successful run:

- `outputs/plots/original_vs_fgsm_vs_pgd.png`
- `outputs/plots/accuracy_vs_epsilon.png`
- `outputs/plots/robustness_bar.png`
- `outputs/plots/per_class_accuracy.png`
- `outputs/plots/confidence_analysis.png`
- `outputs/metrics/accuracy_vs_epsilon.csv`
- `outputs/metrics/robustness_table.csv`
- `outputs/metrics/per_class_accuracy.csv`
- `outputs/metrics/training_logs.csv`
- `outputs/logs/terminal_output.log`

## Core settings

- Baseline training: 5 epochs
- Adversarial training: 3 epochs, FGSM epsilon `0.2`
- Epsilon sweep: `[0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3]`
- PGD settings: `alpha=0.01`, `steps=20`
