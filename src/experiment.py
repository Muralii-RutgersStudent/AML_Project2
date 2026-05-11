import argparse
import csv
import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


class SimpleCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def fgsm_attack(
    model: nn.Module,
    criterion: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    epsilon: float,
) -> torch.Tensor:
    images_adv = images.clone().detach().requires_grad_(True)
    outputs = model(images_adv)
    loss = criterion(outputs, labels)
    model.zero_grad(set_to_none=True)
    loss.backward()
    perturbed = images_adv + epsilon * images_adv.grad.sign()
    return torch.clamp(perturbed.detach(), 0.0, 1.0)


def pgd_attack(
    model: nn.Module,
    criterion: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    epsilon: float,
    alpha: float,
    steps: int,
) -> torch.Tensor:
    original = images.clone().detach()
    perturbed = original.clone().detach()
    for _ in range(steps):
        perturbed.requires_grad_(True)
        outputs = model(perturbed)
        loss = criterion(outputs, labels)
        model.zero_grad(set_to_none=True)
        loss.backward()
        adv_step = perturbed + alpha * perturbed.grad.sign()
        delta = torch.clamp(adv_step - original, min=-epsilon, max=epsilon)
        perturbed = torch.clamp(original + delta, 0.0, 1.0).detach()
    return perturbed


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    epochs: int,
    adv_training: bool = False,
    adv_epsilon: float = 0.2,
) -> list[dict]:
    epoch_logs: list[dict] = []
    model.train()
    for epoch in range(1, epochs + 1):
        running_loss = 0.0
        running_correct = 0
        running_total = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            if adv_training:
                adv_images = fgsm_attack(model, criterion, images, labels, adv_epsilon)
                model.train()
                inputs = adv_images
            else:
                inputs = images

            optimizer.zero_grad(set_to_none=True)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * labels.size(0)
            preds = outputs.argmax(dim=1)
            running_correct += (preds == labels).sum().item()
            running_total += labels.size(0)

        epoch_log = {
            "epoch": epoch,
            "loss": running_loss / running_total,
            "accuracy": running_correct / running_total,
            "training_mode": "adversarial" if adv_training else "standard",
        }
        epoch_logs.append(epoch_log)
        print(
            f"[train:{epoch_log['training_mode']}] epoch={epoch} "
            f"loss={epoch_log['loss']:.4f} acc={epoch_log['accuracy']:.4f}"
        )
    return epoch_logs


@torch.no_grad()
def evaluate_clean(
    model: nn.Module, data_loader: DataLoader, device: torch.device
) -> float:
    model.eval()
    correct = 0
    total = 0
    for images, labels in data_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return correct / total


def evaluate_attack(
    model: nn.Module,
    criterion: nn.Module,
    data_loader: DataLoader,
    device: torch.device,
    attack: str,
    epsilon: float,
    alpha: float = 0.01,
    steps: int = 40,
) -> float:
    model.eval()
    correct = 0
    total = 0
    for images, labels in data_loader:
        images, labels = images.to(device), labels.to(device)
        if attack == "fgsm":
            adv_images = fgsm_attack(model, criterion, images, labels, epsilon)
        elif attack == "pgd":
            adv_images = pgd_attack(model, criterion, images, labels, epsilon, alpha, steps)
        else:
            raise ValueError(f"Unsupported attack: {attack}")
        outputs = model(adv_images)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return correct / total


def gather_visual_samples(
    model: nn.Module,
    criterion: nn.Module,
    data_loader: DataLoader,
    device: torch.device,
    epsilon: float,
    alpha: float,
    steps: int,
    n_samples: int = 10,
) -> dict[str, list]:
    model.eval()
    images, labels = next(iter(data_loader))
    images = images[:n_samples].to(device)
    labels = labels[:n_samples].to(device)
    adv_fgsm = fgsm_attack(model, criterion, images, labels, epsilon)
    adv_pgd = pgd_attack(model, criterion, images, labels, epsilon, alpha, steps)

    with torch.no_grad():
        pred_clean = model(images).argmax(dim=1).cpu().numpy()
        pred_fgsm = model(adv_fgsm).argmax(dim=1).cpu().numpy()
        pred_pgd = model(adv_pgd).argmax(dim=1).cpu().numpy()

    return {
        "clean": images.cpu().numpy(),
        "fgsm": adv_fgsm.cpu().numpy(),
        "pgd": adv_pgd.cpu().numpy(),
        "labels": labels.cpu().numpy(),
        "pred_clean": pred_clean,
        "pred_fgsm": pred_fgsm,
        "pred_pgd": pred_pgd,
    }


def plot_attack_grid(samples: dict[str, list], output_path: Path) -> None:
    n = len(samples["labels"])
    fig, axes = plt.subplots(nrows=3, ncols=n, figsize=(1.6 * n, 5.0), constrained_layout=True)
    row_titles = ["Clean", "FGSM", "PGD"]
    keys = ["clean", "fgsm", "pgd"]
    pred_keys = ["pred_clean", "pred_fgsm", "pred_pgd"]

    for row in range(3):
        for col in range(n):
            ax = axes[row, col]
            ax.imshow(samples[keys[row]][col][0], cmap="gray")
            label = int(samples["labels"][col])
            pred = int(samples[pred_keys[row]][col])
            ax.set_title(f"y={label}, p={pred}", fontsize=8)
            ax.axis("off")
            if col == 0:
                ax.set_ylabel(row_titles[row], fontsize=11)
    fig.suptitle("Original vs FGSM vs PGD (MNIST)", fontsize=13)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def plot_accuracy_vs_epsilon(results: list[dict], output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    groups: dict[tuple[str, str], list[dict]] = {}
    for row in results:
        key = (row["model"], row["attack"])
        groups.setdefault(key, []).append(row)

    styles = {
        ("standard", "fgsm"): ("o-", "Standard + FGSM"),
        ("standard", "pgd"): ("s-", "Standard + PGD"),
        ("adversarial", "fgsm"): ("o--", "Adversarial + FGSM"),
        ("adversarial", "pgd"): ("s--", "Adversarial + PGD"),
    }
    for key, rows in groups.items():
        rows_sorted = sorted(rows, key=lambda x: x["epsilon"])
        x = [r["epsilon"] for r in rows_sorted]
        y = [r["accuracy"] for r in rows_sorted]
        line_style, label = styles[key]
        ax.plot(x, y, line_style, label=label)

    ax.set_xlabel("Epsilon")
    ax.set_ylabel("Accuracy")
    ax.set_title("Accuracy vs Epsilon under FGSM and PGD")
    ax.set_ylim(0.0, 1.05)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_robustness_bar(table_rows: list[dict], output_path: Path) -> None:
    metrics = ["clean_acc", "fgsm_acc_eps_0_2", "pgd_acc_eps_0_2"]
    labels = ["Clean", "FGSM (eps=0.2)", "PGD (eps=0.2)"]
    standard = [table_rows[0][m] for m in metrics]
    adversarial = [table_rows[1][m] for m in metrics]

    x = np.arange(len(metrics))
    width = 0.36
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - width / 2, standard, width, label="Standard CNN")
    ax.bar(x + width / 2, adversarial, width, label="Adversarially Trained CNN")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Accuracy")
    ax.set_title("Robustness Comparison")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def per_class_accuracy(
    model: nn.Module,
    criterion: nn.Module,
    data_loader: DataLoader,
    device: torch.device,
    attack: str,
    epsilon: float,
    alpha: float = 0.01,
    steps: int = 20,
) -> dict[int, float]:
    model.eval()
    correct_per_class = {i: 0 for i in range(10)}
    total_per_class = {i: 0 for i in range(10)}

    for images, labels in data_loader:
        images, labels = images.to(device), labels.to(device)

        if attack == "clean":
            with torch.no_grad():
                preds = model(images).argmax(dim=1)
        elif attack == "fgsm":
            adv = fgsm_attack(model, criterion, images, labels, epsilon)
            with torch.no_grad():
                preds = model(adv).argmax(dim=1)
        elif attack == "pgd":
            adv = pgd_attack(model, criterion, images, labels, epsilon, alpha, steps)
            with torch.no_grad():
                preds = model(adv).argmax(dim=1)
        else:
            raise ValueError(f"Unsupported attack: {attack}")

        for label, pred in zip(labels.cpu(), preds.cpu()):
            class_id = label.item()
            total_per_class[class_id] += 1
            correct_per_class[class_id] += int(pred == label)

    return {c: correct_per_class[c] / total_per_class[c] for c in range(10)}


def plot_per_class(results_dict: dict[str, dict[int, float]], output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(10)
    width = 0.25
    colors = ["steelblue", "darkorange", "green"]

    for i, (label, accs) in enumerate(results_dict.items()):
        vals = [accs[c] for c in range(10)]
        ax.bar(x + i * width, vals, width, label=label, color=colors[i])

    ax.set_xticks(x + width)
    ax.set_xticklabels([str(i) for i in range(10)])
    ax.set_xlabel("Digit Class (0 to 9)", fontsize=12)
    ax.set_ylabel("Accuracy", fontsize=12)
    ax.set_title("Per-Class Accuracy: Clean vs FGSM vs PGD (Standard CNN, eps=0.2)", fontsize=13)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def confidence_analysis(
    model: nn.Module,
    criterion: nn.Module,
    data_loader: DataLoader,
    device: torch.device,
    attack: str,
    epsilon: float,
    alpha: float = 0.01,
    steps: int = 20,
    n_batches: int = 5,
) -> tuple[float, float]:
    import torch.nn.functional as F

    model.eval()
    conf_correct: list[float] = []
    conf_wrong: list[float] = []

    for i, (images, labels) in enumerate(data_loader):
        if i >= n_batches:
            break
        images, labels = images.to(device), labels.to(device)

        if attack == "clean":
            with torch.no_grad():
                logits = model(images)
        elif attack == "fgsm":
            adv = fgsm_attack(model, criterion, images, labels, epsilon)
            with torch.no_grad():
                logits = model(adv)
        elif attack == "pgd":
            adv = pgd_attack(model, criterion, images, labels, epsilon, alpha, steps)
            with torch.no_grad():
                logits = model(adv)
        else:
            raise ValueError(f"Unsupported attack: {attack}")

        probs = F.softmax(logits, dim=1)
        max_conf, preds = probs.max(dim=1)

        for conf, pred, label in zip(max_conf.cpu(), preds.cpu(), labels.cpu()):
            if pred == label:
                conf_correct.append(conf.item())
            else:
                conf_wrong.append(conf.item())

    avg_correct = sum(conf_correct) / len(conf_correct) if conf_correct else 0.0
    avg_wrong = sum(conf_wrong) / len(conf_wrong) if conf_wrong else 0.0
    return avg_correct, avg_wrong


def plot_confidence(conf_data: dict[str, tuple[float, float]], output_path: Path) -> None:
    attacks = list(conf_data.keys())
    correct_bars = [conf_data[a][0] for a in attacks]
    wrong_bars = [conf_data[a][1] for a in attacks]

    x = np.arange(len(attacks))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - width / 2, correct_bars, width, label="Correct Predictions", color="steelblue")
    ax.bar(x + width / 2, wrong_bars, width, label="Wrong Predictions", color="crimson")
    ax.set_xticks(x)
    ax.set_xticklabels(attacks, fontsize=12)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Average Max Softmax Confidence", fontsize=11)
    ax.set_title(
        "Model Confidence on Correct vs Wrong Predictions Under Attack",
        fontsize=12,
    )
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def save_csv(rows: list[dict], path: Path, fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(description="MNIST adversarial attack experiment")
    parser.add_argument("--output-dir", type=str, default="outputs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--adv-epochs", type=int, default=3)
    parser.add_argument("--adv-epsilon", type=float, default=0.2)
    parser.add_argument("--pgd-alpha", type=float, default=0.01)
    parser.add_argument("--pgd-steps", type=int, default=20)
    args = parser.parse_args()

    set_seed(args.seed)
    output_dir = Path(args.output_dir)
    plots_dir = output_dir / "plots"
    metrics_dir = output_dir / "metrics"
    models_dir = output_dir / "models"
    logs_dir = output_dir / "logs"
    for p in [plots_dir, metrics_dir, models_dir, logs_dir]:
        p.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    transform = transforms.Compose([transforms.ToTensor()])
    train_dataset = datasets.MNIST(root="data", train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(root="data", train=False, download=True, transform=transform)

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=False
    )
    test_loader = DataLoader(
        test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=False
    )

    criterion = nn.CrossEntropyLoss()

    # Standard model training
    standard_model = SimpleCNN().to(device)
    optimizer_std = optim.Adam(standard_model.parameters(), lr=1e-3)
    std_epoch_logs = train_model(
        standard_model, train_loader, optimizer_std, criterion, device, epochs=args.epochs
    )
    std_clean_acc = evaluate_clean(standard_model, test_loader, device)
    print(f"[standard] clean_test_acc={std_clean_acc:.4f}")
    torch.save(standard_model.state_dict(), models_dir / "standard_cnn_mnist.pt")

    # Adversarially trained model
    adv_model = SimpleCNN().to(device)
    optimizer_adv = optim.Adam(adv_model.parameters(), lr=1e-3)
    adv_epoch_logs = train_model(
        adv_model,
        train_loader,
        optimizer_adv,
        criterion,
        device,
        epochs=args.adv_epochs,
        adv_training=True,
        adv_epsilon=args.adv_epsilon,
    )
    adv_clean_acc = evaluate_clean(adv_model, test_loader, device)
    print(f"[adversarial] clean_test_acc={adv_clean_acc:.4f}")
    torch.save(adv_model.state_dict(), models_dir / "adversarially_trained_cnn_mnist.pt")

    epsilon_values = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3]
    attack_results: list[dict] = []

    for model_name, model in [("standard", standard_model), ("adversarial", adv_model)]:
        for attack in ["fgsm", "pgd"]:
            for eps in epsilon_values:
                if eps == 0.0:
                    acc = evaluate_clean(model, test_loader, device)
                else:
                    if attack == "fgsm":
                        acc = evaluate_attack(
                            model=model,
                            criterion=criterion,
                            data_loader=test_loader,
                            device=device,
                            attack="fgsm",
                            epsilon=eps,
                        )
                    else:
                        alpha = max(0.005, eps / 10.0)
                        acc = evaluate_attack(
                            model=model,
                            criterion=criterion,
                            data_loader=test_loader,
                            device=device,
                            attack="pgd",
                            epsilon=eps,
                            alpha=alpha,
                            steps=args.pgd_steps,
                        )
                row = {"model": model_name, "attack": attack, "epsilon": eps, "accuracy": acc}
                attack_results.append(row)
                print(
                    f"[{model_name}] attack={attack} eps={eps:.2f} "
                    f"acc={acc:.4f}"
                )

    # Per-class breakdown (standard model, eps=0.2)
    print("Running per-class analysis...")
    pc_results = {
        "Clean": per_class_accuracy(
            standard_model, criterion, test_loader, device, "clean", epsilon=0.0
        ),
        "FGSM": per_class_accuracy(
            standard_model, criterion, test_loader, device, "fgsm", epsilon=0.2
        ),
        "PGD": per_class_accuracy(
            standard_model,
            criterion,
            test_loader,
            device,
            "pgd",
            epsilon=0.2,
            alpha=args.pgd_alpha,
            steps=args.pgd_steps,
        ),
    }
    plot_per_class(pc_results, plots_dir / "per_class_accuracy.png")
    with (metrics_dir / "per_class_accuracy.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["attack"] + [str(i) for i in range(10)])
        for attack_name, accs in pc_results.items():
            writer.writerow([attack_name] + [f"{accs[i]:.4f}" for i in range(10)])
    print("Per-class analysis done.")

    # Confidence analysis (standard model, eps=0.2)
    print("Running confidence analysis...")
    conf_data = {
        "Clean": confidence_analysis(
            standard_model, criterion, test_loader, device, "clean", epsilon=0.0
        ),
        "FGSM": confidence_analysis(
            standard_model, criterion, test_loader, device, "fgsm", epsilon=0.2
        ),
        "PGD": confidence_analysis(
            standard_model,
            criterion,
            test_loader,
            device,
            "pgd",
            epsilon=0.2,
            alpha=args.pgd_alpha,
            steps=args.pgd_steps,
        ),
    }
    plot_confidence(conf_data, plots_dir / "confidence_analysis.png")
    print("\nConfidence Summary (Standard CNN, eps=0.2):")
    print(f"{'Attack':<8} {'Correct Pred Conf':>18} {'Wrong Pred Conf':>16}")
    for attack_name, (c, w) in conf_data.items():
        print(f"{attack_name:<8} {c:>18.4f} {w:>16.4f}")

    table_rows = [
        {
            "model": "standard",
            "clean_acc": std_clean_acc,
            "fgsm_acc_eps_0_2": evaluate_attack(
                standard_model, criterion, test_loader, device, "fgsm", epsilon=0.2
            ),
            "pgd_acc_eps_0_2": evaluate_attack(
                standard_model,
                criterion,
                test_loader,
                device,
                "pgd",
                epsilon=0.2,
                alpha=args.pgd_alpha,
                steps=args.pgd_steps,
            ),
        },
        {
            "model": "adversarial",
            "clean_acc": adv_clean_acc,
            "fgsm_acc_eps_0_2": evaluate_attack(
                adv_model, criterion, test_loader, device, "fgsm", epsilon=0.2
            ),
            "pgd_acc_eps_0_2": evaluate_attack(
                adv_model,
                criterion,
                test_loader,
                device,
                "pgd",
                epsilon=0.2,
                alpha=args.pgd_alpha,
                steps=args.pgd_steps,
            ),
        },
    ]

    samples = gather_visual_samples(
        model=standard_model,
        criterion=criterion,
        data_loader=test_loader,
        device=device,
        epsilon=0.2,
        alpha=args.pgd_alpha,
        steps=args.pgd_steps,
        n_samples=10,
    )
    plot_attack_grid(samples, plots_dir / "original_vs_fgsm_vs_pgd.png")
    plot_accuracy_vs_epsilon(attack_results, plots_dir / "accuracy_vs_epsilon.png")
    plot_robustness_bar(table_rows, plots_dir / "robustness_bar.png")

    save_csv(
        attack_results,
        metrics_dir / "accuracy_vs_epsilon.csv",
        fieldnames=["model", "attack", "epsilon", "accuracy"],
    )
    save_csv(
        table_rows,
        metrics_dir / "robustness_table.csv",
        fieldnames=["model", "clean_acc", "fgsm_acc_eps_0_2", "pgd_acc_eps_0_2"],
    )
    save_csv(
        std_epoch_logs + adv_epoch_logs,
        metrics_dir / "training_logs.csv",
        fieldnames=["epoch", "loss", "accuracy", "training_mode"],
    )

    with (metrics_dir / "run_config.json").open("w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2)

    print("Saved artifacts:")
    print(f"- Plots: {plots_dir}")
    print(f"- Metrics: {metrics_dir}")
    print(f"- Models: {models_dir}")


if __name__ == "__main__":
    main()
