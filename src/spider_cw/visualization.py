import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

import spider_cw.genetic_algo as GA
from spider_cw.kinematics import foot_positions

LEG_NAMES = ["L1", "L2", "L3", "L4", "R4", "R3", "R2", "R1"]
LEG_ORDER = [0, 6, 2, 4, 7, 1, 5, 3]


def plot_fitness(history, file_name="fitness.png"):
    """
    Best/Mean fitness over generations, plus each score of the best chromosome
    """
    save_path = os.path.join("visualisations", file_name)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(history["best"], label="best")
    ax1.plot(history["mean"], label="population mean")
    ax1.set(title="Fitness over generations", xlabel="generation", ylabel="fitness")
    ax1.legend()
    for k in GA.WEIGHTS:
        ax2.plot([b[k] for b in history["breakdown"]], label=k)
    ax2.set(
        title="Best chromosome's scores",
        xlabel="generation",
        ylabel="score (0-1)",
        ylim=(0, 1.05),
    )
    ax2.legend()
    fig.tight_layout()
    fig.savefig(save_path, dpi=120)


def plot_gait(gait, file_name="gait.png"):
    """
    Coxa and Femur angles of every leg over the gait.
    """
    save_path = os.path.join("visualisations", file_name)

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 6), sharex=True)
    for leg in range(GA.N_LEGS):
        style = "-" if leg % 2 == 0 else "--"
        ax1.plot(gait[:, 3 * leg], style, label=LEG_NAMES[leg])
        ax2.plot(gait[:, 3 * leg + 1], style, label=LEG_NAMES[leg])
        ax3.plot(gait[:, 3 * leg + 2], style, label=LEG_NAMES[leg])
    ax1.set(title="Coxa angles (forward/back swing)", ylabel="radians")
    ax2.set(title="Femur angles (lift)", xlabel="frame", ylabel="radians")
    ax3.set(title="Tibia angles", xlabel="frame", ylabel="radians")
    ax1.legend(ncols=8, fontsize=8)
    fig.tight_layout()
    fig.savefig(save_path, dpi=120)


def plot_footfall(gait, file_name="footfall.png"):
    """
    Stance (pushing back) vs swing for each leg over the gait.
    Stance = coxa moving backwards, matching lift_fitness.
    """
    save_path = os.path.join("visualisations", file_name)

    coxa = gait[:, 0::3] * GA.COXA_FORWARD_SIGN
    velocity = np.roll(coxa, -1, axis=0) - coxa
    stance = (velocity < 0)[:, LEG_ORDER]

    fig, ax = plt.subplots(figsize=(12, 3))
    ax.imshow(stance.T, aspect="auto", cmap="Greys", interpolation="nearest")
    ax.axhline(3.5, color="tab:red", lw=1)
    ax.set(
        yticks=range(GA.N_LEGS),
        yticklabels=[LEG_NAMES[i] for i in LEG_ORDER],
        xlabel="frame",
        title="Footfall pattern (black = stance / pushing back)",
    )
    fig.tight_layout()
    fig.savefig(save_path, dpi=120)


def plot_foot_paths(gait, file_name="foot_paths.png"):
    """
    Foot tip paths through one gait cycle, from above and from the side.
    """
    save_path = os.path.join("visualisations", file_name)

    feet = foot_positions(gait)

    fig, (top, side) = plt.subplots(1, 2, figsize=(12, 5))
    for leg in range(GA.N_LEGS):
        style = "-" if leg % 2 == 0 else "--"
        top.plot(feet[:, leg, 0], feet[:, leg, 1], style, label=LEG_NAMES[leg])
        side.plot(feet[:, leg, 0], feet[:, leg, 2], style, label=LEG_NAMES[leg])
        top.plot(*feet[0, leg, :2], "k.")

    top.set(title="Foot paths (top)", xlabel="x (forward)", ylabel="y", aspect="equal")
    side.set(title="Foot paths (side)", xlabel="x (forward)", ylabel="z (height)")
    side.legend(ncols=4, fontsize=8)
    fig.tight_layout()
    fig.savefig(save_path, dpi=120)


def plot_diversity(history, file_name="diversity.png"):
    save_path = os.path.join("visualisations", file_name)

    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(history["diversity"])
    ax.set(
        title="Population diversity",
        xlabel="generation",
        ylabel="mean gene std / joint range",
    )
    fig.tight_layout()
    fig.savefig(save_path, dpi=120)


def plot_leg_spline(chromosome, leg=0, file_name="leg_spline.png"):
    """
    One leg's three joints: B-spline curve, keyframe control points, joint limits
    """
    save_path = os.path.join("visualisations", file_name.split(".")[0] + f"_{LEG_NAMES[leg]}.png")

    gait = GA.decode(chromosome)
    key_frames = np.arange(GA.N_KEYFRAMES) * GA.N_FRAMES / GA.N_KEYFRAMES

    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    for j, (ax, name) in enumerate(zip(axes, ["coxa", "femur", "tibia"])):
        col = 3 * leg + j
        ax.plot(gait[:, col], label="B-spline")
        ax.plot(key_frames, chromosome[:, col], "o", label="keyframes")
        ax.axhline(GA.JOINT_MIN[col], color="grey", ls=":")
        ax.axhline(GA.JOINT_MAX[col], color="grey", ls=":")
        ax.set(ylabel=f"{name} (rad)")

    axes[0].set_title(f"{LEG_NAMES[leg]} joints")
    axes[0].legend()
    axes[-1].set(xlabel="frame")
    fig.tight_layout()
    fig.savefig(save_path, dpi=120)

def plot_joint_trajectories(ga_gait, nn_gait, file_name="nn_joint_trajectories.png"):
    save_path = os.path.join("visualisations", file_name)

    frames = np.arange(GA.N_FRAMES)
    joint_names = ["Coxa (Swing)", "Femur (Lift)", "Tibia (Extension)"]

    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    fig.suptitle("Leg 1 Joint Trajectories: GA vs. Neural Network", fontsize=13)

    for j in range(3):
        axes[j].plot(frames, ga_gait[:, j], "--", label="GA", alpha=0.8)
        axes[j].plot(frames, nn_gait[:, j], "-", label="Neural Network", linewidth=2)
        axes[j].set_ylabel(f"{joint_names[j]}\n(rad)")
        axes[j].grid(True, alpha=0.3)
        if j == 0:
            axes[j].legend(loc="upper right")

    axes[-1].set_xlabel("Frame (0 - 299)")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)


def plot_loss(train_loss, test_loss, file_name="loss.png"):
    save_path = os.path.join("visualisations", file_name)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(train_loss, "-", label="Train")
    ax.plot(test_loss, "--", label="Test")
    ax.set_title("Loss over Epochs")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_yscale("log")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.savefig(save_path, dpi=300)

def plot_learning_rate_benchmark(losses, file_name="learning_losses.png"):
    save_path = os.path.join("visualisations", file_name)

    fig, ax = plt.subplots(figsize=(10, 6))
    for i, r in enumerate(losses):
        c = f"C{i}"
        ax.plot(r["train_loss"], color=c, label=f"LR={r['lr']}")
        ax.plot(r["test_loss"], color=c, linestyle="--")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_yscale("log")
    ax.legend()
    fig.savefig(save_path, dpi=120)
    plt.close(fig)

def plot_batch_size_benchmark(losses, file_name="batch_size.png"):
    save_path = os.path.join("visualisations", file_name)

    fig, ax = plt.subplots(figsize=(10, 6))
    for i, r in enumerate(losses):
        c = f"C{i}"
        ax.plot(r["train_loss"], color=c, label=f"Batch size={r['batch_size']}")
        ax.plot(r["test_loss"], color=c, linestyle="--")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_yscale("log")
    ax.legend()
    fig.savefig(save_path, dpi=120)
    plt.close(fig)

def plot_architecture_benchmark(results, sizes, file_name="architecture_benchmark.png"):
    save_path = os.path.join("visualisations", file_name)

    final = {tuple(r["hidden_layer"]): np.mean(r["test_loss"][-50:]) for r in results}
    times = {tuple(r["hidden_layer"]): r["training_time"] for r in results}

    one = [final[(s,)] for s in sizes]
    two = np.array([[final[(a, b)] for b in sizes] for a in sizes])
    vmin, vmax = min(min(one), two.min()), max(max(one), two.max())

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17, 5))
    fig.suptitle("Architecture benchmark (3000 epochs, lr = 0.05, batch = 32)", fontsize=13)

    # 1 hidden layer
    ax1.plot([str(s) for s in sizes], one, "o-")
    ax1.set_yscale("log")
    ax1.set_ylim(vmin * 0.7, vmax * 1.5)  # same range as the heatmap so they compare directly
    ax1.set_title("1 hidden layer")
    ax1.set_xlabel("Hidden neurons")
    ax1.set_ylabel("Final test MSE (log)")
    ax1.grid(True, alpha=0.3)

    # 2 hidden layers
    im = ax2.imshow(two, cmap="viridis_r", norm=LogNorm(vmin=vmin, vmax=vmax))
    ax2.set_xticks(range(len(sizes)), sizes)
    ax2.set_yticks(range(len(sizes)), sizes)
    ax2.set_xlabel("2nd hidden layer neurons")
    ax2.set_ylabel("1st hidden layer neurons")
    ax2.set_title("2 hidden layers")
    for i in range(len(sizes)):
        for j in range(len(sizes)):
            ax2.text(j, i, f"{two[i, j]:.1e}", ha="center", va="center", fontsize=8,
                        color="white" if two[i, j] > np.sqrt(vmin * vmax) else "black")
    fig.colorbar(im, ax=ax2, label="Final test MSE (lower = better)")

    # Accuracy vs cost
    for depth, colour in [(1, "tab:blue"), (2, "tab:orange")]:
        keys = [k for k in final if len(k) == depth]
        ax3.scatter([times[k] for k in keys], [final[k] for k in keys], color=colour,
                    label=f"{depth} hidden layer{'s' if depth > 1 else ''}")
        for k in keys:
            ax3.annotate("-".join(map(str, k)), (times[k], final[k]), fontsize=7,
                            xytext=(3, 3), textcoords="offset points")
    ax3.set_yscale("log")
    ax3.set_xlabel("Training time (s)")
    ax3.set_ylabel("Final test MSE (log)")
    ax3.set_title("Accuracy vs cost")
    ax3.grid(True, alpha=0.3)
    ax3.legend()

    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)

def plot_all_benchmarks(lr_results, architecture_results, activation_results, file_name="benchmarks.png"):
    save_path = os.path.join("visualisations", file_name)

    fig, axes = plt.subplots(1, 3, figsize=(20, 6))

    # 1. Learning rate comparison
    ax = axes[0]

    learning_rates = [r["lr"] for r in lr_results]
    train_losses = [r["train_loss"][-1] for r in lr_results]
    test_losses = [r["test_loss"][-1] for r in lr_results]

    x = np.arange(len(learning_rates))
    width = 0.35

    ax.bar(x - width / 2, train_losses, width, label="Training loss")
    ax.bar(x + width / 2, test_losses, width, label="Test loss")

    ax.set_xticks(x)
    ax.set_xticklabels(learning_rates)
    ax.set_xlabel("Learning rate")
    ax.set_ylabel("Final loss")
    ax.set_title("Learning Rate Comparison")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    # 2. Architecture comparison
    ax = axes[1]

    architectures = [
        " → ".join(map(str, r["hidden_layer"]))
        for r in architecture_results
    ]
    train_losses = [r["train_loss"][-1] for r in architecture_results]
    test_losses = [r["test_loss"][-1] for r in architecture_results]

    x = np.arange(len(architectures))

    ax.plot(x, train_losses, marker="o", label="Training loss")
    ax.plot(x, test_losses, marker="s", label="Test loss")

    ax.set_xticks(x)
    ax.set_xticklabels(architectures, rotation=60, ha="right")
    ax.set_xlabel("Hidden layer architecture")
    ax.set_ylabel("Final loss")
    ax.set_title("Architecture Comparison")
    ax.legend()
    ax.grid(alpha=0.3)

    # 3. Activation function comparison
    ax = axes[2]

    activations = [r["activation"] for r in activation_results]
    train_losses = [r["train_loss"][-1] for r in activation_results]
    test_losses = [r["test_loss"][-1] for r in activation_results]

    x = np.arange(len(activations))

    ax.bar(x - width / 2, train_losses, width, label="Training loss")
    ax.bar(x + width / 2, test_losses, width, label="Test loss")

    ax.set_xticks(x)
    ax.set_xticklabels(activations)
    ax.set_xlabel("Activation function")
    ax.set_ylabel("Final loss")
    ax.set_title("Activation Function Comparison")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    fig.suptitle(
        "SimpleGaitNetwork – Benchmark Comparison",
        fontsize=16,
        fontweight="bold"
    )

    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)


def plot_activation_benchmark(results, target_gait, file_name="activation_benchmark.png"):
    save_path = os.path.join("visualisations", file_name)

    names = [r["activation"] for r in results]
    colours = {name: f"C{i}" for i, name in enumerate(names)}
    # Average the last 50 epochs so a single noisy epoch doesn't decide the ranking
    final_test = [np.mean(r["test_loss"][-50:]) for r in results]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5.5))
    fig.suptitle("Activation function benchmark ([2, 48, 48, 24], 3000 epochs, lr = 0.05)", fontsize=13)

    # 1. Loss curves
    for r in results:
        c = colours[r["activation"]]
        ax1.plot(r["train_loss"], color=c, label=r["activation"])
        ax1.plot(r["test_loss"], color=c, linestyle="--")
    ax1.set_yscale("log")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("MSE (log)")
    ax1.set_title("Loss over epochs (solid = train, dashed = test)")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    # 2. Final test loss, best at the top
    order = np.argsort(final_test)[::-1]
    y = np.arange(len(names))
    ax2.barh(y, [final_test[i] for i in order], color=[colours[names[i]] for i in order])
    ax2.set_yticks(y, [names[i] for i in order])
    ax2.set_xscale("log")
    ax2.set_xlabel("Final test MSE (log, lower = better)")
    ax2.set_title("Final test loss")
    ax2.grid(True, axis="x", alpha=0.3)
    for row, i in enumerate(order):
        label = f" {final_test[i]:.1e}"
        if "training_time" in results[i]:
            label += f"  ({results[i]['training_time']:.1f}s)"
        ax2.text(final_test[i], row, label, va="center", fontsize=9)
    ax2.set_xlim(right=max(final_test) * 20)  # room for the labels

    # 3. Error across the gait cycle
    frames = np.arange(len(target_gait))
    for r in results:
        if "prediction" not in r:
            continue
        frame_error = np.abs(r["prediction"] - target_gait).mean(axis=1)
        ax3.plot(frames, frame_error, color=colours[r["activation"]],
                 label=f"{r['activation']} (mean {frame_error.mean():.1e} rad)")
    ax3.set_yscale("log")
    ax3.set_xlabel(f"Frame (0 - {len(target_gait) - 1})")
    ax3.set_ylabel("Mean abs joint error vs GA (rad, log)")
    ax3.set_title("Generated gait error over the cycle")
    ax3.grid(True, alpha=0.3)
    ax3.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)
