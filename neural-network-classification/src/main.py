from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from copy import deepcopy

import json

import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

SEED = 42
RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


def main():
    # Load all 30 features and keep the original row indices.
    X, original_target = load_breast_cancer(return_X_y=True, as_frame=True)

    # Flip the original labels so malignant is 1 and benign is 0.
    y = 1 - original_target

    RESULTS_DIR.mkdir(exist_ok=True)
    indices_path = RESULTS_DIR / "partition_indices.csv"

    # Use the same saved partitions every time the program runs.
    if indices_path.exists():
        partitions = pd.read_csv(indices_path)
    else:
        # First split: 80% development, 20% test.
        dev_idx, test_idx = train_test_split(
            X.index.to_numpy(),
            test_size=0.20,
            stratify=y,
            random_state=SEED,
        )

        # Second split: 75% of development for training, 25% for validation.
        train_idx, val_idx = train_test_split(
            dev_idx,
            test_size=0.25,
            stratify=y.loc[dev_idx],
            random_state=SEED,
        )

        partitions = pd.DataFrame({
            "row_index": np.concatenate([train_idx, val_idx, test_idx]),
            "partition": (
                ["train"] * len(train_idx)
                + ["validation"] * len(val_idx)
                + ["test"] * len(test_idx)
            ),
        })
        partitions.to_csv(indices_path, index=False)

    # Look up each row's label and count the classes in each partition.
    labels = partitions["row_index"].map(y)
    counts = pd.crosstab(partitions["partition"], labels)
    counts = counts.reindex(
        index=["train", "validation", "test"],
        columns=[0, 1],
        fill_value=0,
    )
    counts.columns = ["benign", "malignant"]
    counts["total"] = counts["benign"] + counts["malignant"]

    counts.to_csv(RESULTS_DIR / "class_counts.csv")
    print(counts.to_string())

#Part B
    # Select the training rows using the saved original row indices.
    train_idx = partitions.loc[
        partitions["partition"] == "train", "row_index"
    ].to_numpy()

    X_train = X.loc[train_idx]
    y_train = y.loc[train_idx]

    # Fit the tree using information gain and a maximum depth of 3.
    tree = DecisionTreeClassifier(
        criterion="entropy",
        splitter="best",
        max_depth=3,
        random_state=SEED,
    )
    tree.fit(X_train, y_train)

    print("\nDecision tree settings:")
    print(tree.get_params())
    print("Fitted tree depth:", tree.get_depth())

#part C
    # Use the saved validation rows. Fit the scaler on training rows only.
    val_idx = partitions.loc[
        partitions["partition"] == "validation", "row_index"
    ].to_numpy()

    y_val = y.loc[val_idx].to_numpy()
    y_train_array = y_train.to_numpy()

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X.loc[val_idx])

    loss_history = []
    best_models = {}
    best_epochs = {}
    best_val_losses = {}

    for width in (8, 32):
        model = MLPClassifier(
            hidden_layer_sizes=(width,),
            activation="relu",
            solver="adam",
            learning_rate_init=0.001,
            batch_size=32,
            early_stopping=False,
            shuffle=False,
            random_state=SEED,
        )

        # Shuffle the training rows in a new order each epoch.
        rng = np.random.default_rng(SEED)
        best_val_losses[width] = float("inf")

        for epoch in range(1, 51):
            order = rng.permutation(len(y_train_array))
            model.partial_fit(
                X_train_scaled[order],
                y_train_array[order],
                classes=np.array([0, 1]),
            )

            # Measure mean cross-entropy after this epoch.
            train_loss = log_loss(
                y_train_array, model.predict_proba(X_train_scaled)
            )
            val_loss = log_loss(y_val, model.predict_proba(X_val_scaled))

            loss_history.append({
                "width": width,
                "epoch": epoch,
                "train_loss": train_loss,
                "validation_loss": val_loss,
            })

            # Save a copy so later epochs cannot change the best model.
            if val_loss < best_val_losses[width]:
                best_val_losses[width] = val_loss
                best_epochs[width] = epoch
                best_models[width] = deepcopy(model)

        print(
            f"H={width}: best epoch {best_epochs[width]}, "
            f"validation loss {best_val_losses[width]:.6f}"
        )

    pd.DataFrame(loss_history).to_csv(
        RESULTS_DIR / "mlp_loss_history.csv", index=False
    )

    selected_width = min(best_val_losses, key=best_val_losses.get)
    selected_epoch = best_epochs[selected_width]
    selected_mlp = best_models[selected_width]

    print(f"Selected MLP: H={selected_width}, epoch {selected_epoch}")

    #Part D
        # Get the same saved test rows for both models.
    test_idx = partitions.loc[
        partitions["partition"] == "test", "row_index"
    ].to_numpy()
    X_test = X.loc[test_idx]
    y_test = y.loc[test_idx]

    # Score each final model once. Column 1 is the malignant probability.
    scores_by_model = {
        "Decision tree": tree.predict_proba(X_test)[:, 1],
        f"MLP (H={selected_width})": selected_mlp.predict_proba(
            scaler.transform(X_test)
        )[:, 1],
        "Always benign": np.zeros(len(y_test)),
    }

    # Use the same scores for the confusion matrix and all metrics.
    results = []
    for model_name, scores in scores_by_model.items():
        predictions = (scores >= 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(
            y_test, predictions, labels=[0, 1]
        ).ravel()

        results.append({
            "model": model_name,
            "accuracy": accuracy_score(y_test, predictions),
            "precision": precision_score(y_test, predictions, zero_division=0),
            "recall": recall_score(y_test, predictions, zero_division=0),
            "f1": f1_score(y_test, predictions, zero_division=0),
            "roc_auc": roc_auc_score(y_test, scores),
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp,
        })

    results_table = pd.DataFrame(results)
    results_table.to_csv(RESULTS_DIR / "test_metrics.csv", index=False)
    print("\nTest results:")
    print(results_table.round(4).to_string(index=False))

    # Plot all four loss curves and mark each best validation epoch.
    history = pd.DataFrame(loss_history)
    fig, ax = plt.subplots(figsize=(9, 5))
    for width, color in [(8, "tab:blue"), (32, "tab:orange")]:
        rows = history.loc[history["width"] == width]
        ax.plot(
            rows["epoch"], rows["train_loss"],
            color=color, linestyle="--", label=f"H={width} training",
        )
        ax.plot(
            rows["epoch"], rows["validation_loss"],
            color=color, label=f"H={width} validation",
        )
        ax.scatter(
            best_epochs[width], best_val_losses[width],
            color=color, marker="o", zorder=3,
            label=f"H={width} best epoch ({best_epochs[width]})",
        )

    ax.set(xlabel="Epoch", ylabel="Mean cross-entropy", title="MLP loss by epoch")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "mlp_loss.png", dpi=200)
    plt.close(fig)

    # Save the selected configuration and the fitted MLP with its scaler.
    selection = {
        "selected_width": selected_width,
        "selected_epoch": selected_epoch,
        "best_epoch_by_width": best_epochs,
        "best_validation_loss_by_width": best_val_losses,
    }
    (RESULTS_DIR / "mlp_selection.json").write_text(
        json.dumps(selection, indent=2), encoding="utf-8"
    )
    joblib.dump(
        {"model": selected_mlp, "scaler": scaler},
        RESULTS_DIR / "selected_mlp.joblib",
    )

    #Part E
        # Save the labels actually used by the experiment.
    y.rename("label").to_csv(
        RESULTS_DIR / "experiment_labels.csv", index_label="row_index"
    )

    # Keep both best checkpoints so the tests can verify each width.
    joblib.dump(best_models, RESULTS_DIR / "mlp_checkpoints.joblib")
    
if __name__ == "__main__":
        main()