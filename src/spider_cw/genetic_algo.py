import json
import os
import threading
import time
from datetime import datetime

import numpy as np

from spider_cw.kinematics import foot_positions
from spider_cw.plot import animate_gait

# Script Params
GAITS_SAVE_DIR = os.getenv("GAITS_SAVE_DIR", "gaits")
DEBUG_GAIT_PROGRESS = os.getenv("DEBUG_GAIT_PROGRESS", "False").lower() == "true"
MAX_RENDER_THREADS = int(os.getenv("MAX_RENDER_THREADS", "4"))

# Chromosome Encoding
N_FRAMES = 300  # Frames in final gait
N_KEYFRAMES = 10  # Keyframes in the chromosome
N_LEGS = 8  # Number of legs on the spider
N_JOINTS = 24  # Total number of joints

JOINT_MIN = np.tile([-0.35, -1.10, -1.60], N_LEGS)  # shape (24,)
JOINT_MAX = np.tile([0.35, -0.50, -0.70], N_LEGS)  # shape (24,)

# Fitness Params
COXA_FORWARD_SIGN = np.array([-1, -1, -1, -1, 1, 1, 1, 1])
TARGET_STRIDE = 0.5
SMOOTH_SCALE = 0.1  # bigger = allows more jerky movement
WEIGHTS = {"stepping": 1.0, "coordination": 2.0, "lift": 3.0, "smoothness": 1.0}

# Genetic Algorithm Params
POPULATION_SIZE = 150
MAX_GENERATIONS = 500
TOURNAMENT_SIZE = 3  # bigger = stronger selection pressure
CROSSOVER_RATE = 0.9  # chance two parents are crossed (else copied)
MUTATION_RATE = 0.05  # chance each gene is mutated
MUTATION_STRENGTH = 0.1  # mutation std, as a fraction of the joint's range
NUM_ELITE = 3  # best N chromosomes copied unchanged each generation
INITIAL_SPREAD = 0.25  # fraction of each joint's half-range used around its centre
STALL_GENERATIONS = 100  # stop if the best fitness hasn't improved for this long


# Chromosome Stuff
def random_chromosome(rng):
    # Initialize keyframes around joint-range centres to avoid extreme starts

    # INITIAL_SPREAD is a fraction of each joint's half-range; the default 0.25
    # therefore samples within 12.5% of the full range on either side

    center = (JOINT_MIN + JOINT_MAX) / 2
    spread = INITIAL_SPREAD * (JOINT_MAX - JOINT_MIN) / 2
    return rng.uniform(center - spread, center + spread, size=(N_KEYFRAMES, N_JOINTS))


def bspline_interpolation(chromosome):
    # Periodic uniform cubic B-spline interpolation

    # Keyframes act as control points. Each frame is a
    # weighted average of the 4 nearest keyframes, and
    # the weights change smoothly moving along the gait

    key_pos = np.arange(N_FRAMES) * (N_KEYFRAMES / N_FRAMES)
    seg = np.floor(key_pos).astype(int)
    t = (key_pos - seg)[:, None]

    p0 = chromosome[(seg - 1) % N_KEYFRAMES]
    p1 = chromosome[seg % N_KEYFRAMES]
    p2 = chromosome[(seg + 1) % N_KEYFRAMES]
    p3 = chromosome[(seg + 2) % N_KEYFRAMES]

    w0 = (1 - t) ** 3 / 6
    w1 = (3 * t**3 - 6 * t**2 + 4) / 6
    w2 = (-3 * t**3 + 3 * t**2 + 3 * t + 1) / 6
    w3 = t**3 / 6

    return w0 * p0 + w1 * p1 + w2 * p2 + w3 * p3


def decode(chromosome):
    # Decodes a keyframe chromosome to a full gait
    # (N_KEYFRAMES, 24) chromosome -> (N_FRAMES, 24) gait

    return bspline_interpolation(chromosome)


# Fitness Stuff
def correlation(x, y):
    # How similarly 2 values move over time, from -1 to 1.

    # 1 = rise and fall together
    # -1 = one rises while the other falls
    # 0 = no relation

    if x.std() == 0 or y.std() == 0:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def stepping_fitness(coxa):
    # Each leg's coxa swing (max - min) should match TARGET_STRIDE
    # prevents the GA from settling on a gait that stands still

    stride = coxa.max(axis=0) - coxa.min(axis=0)
    error = np.abs(stride - TARGET_STRIDE) / TARGET_STRIDE
    return float(np.mean(np.exp(-4 * error**2)))


def coordination_fitness(coxa):
    # Neighbouring legs should be out of sync
    # Correlation -1 -> score 1
    # Correlation 1  -> score 0

    corrs = [correlation(coxa[:, i], coxa[:, (i + 1) % N_LEGS]) for i in range(N_LEGS)]
    return float(np.mean([(1 - c) / 2 for c in corrs]))


def lift_fitness(coxa, foot_height):
    # A leg should be raised while swinging forward and down
    # while pushing back

    # Correlate coxa velocity with foot height
    # np.roll wraps around because the gait loops

    velocity = np.roll(coxa, -1, axis=0) - coxa
    corrs = [correlation(velocity[:, i], foot_height[:, i]) for i in range(N_LEGS)]
    return float(np.mean([(1 + c) / 2 for c in corrs]))


def smoothness_fitness(chromosome):
    # Penalise sudden jerks / large accelerations / fast oscillation
    # Average squared acceleration between frames

    norm = chromosome / (JOINT_MAX - JOINT_MIN)
    accel = np.roll(norm, -1, axis=0) - 2 * norm + np.roll(norm, 1, axis=0)
    return float(np.exp(-np.mean(accel**2) / SMOOTH_SCALE))


def fitness_breakdown(chromosome):
    # Return component scores and their weighted sum.

    # Each component is in [0, 1]. WEIGHTS expresses its relative importance
    # with the defaults the maximum total is 5.0, not 1.0

    gait = decode(chromosome)
    feet = foot_positions(gait)

    coxa = gait[:, 0::3] * COXA_FORWARD_SIGN
    foot_height = feet[..., 2]

    scores = {
        "stepping": stepping_fitness(coxa),
        "coordination": coordination_fitness(coxa),
        "lift": lift_fitness(coxa, foot_height),
        "smoothness": smoothness_fitness(chromosome),
    }

    scores["total"] = sum(WEIGHTS[k] * scores[k] for k in WEIGHTS)
    return scores


def fitness(chromosome):
    # Overall fitness for the chromosome. Best possible = sum of WEIGHTS
    return fitness_breakdown(chromosome)["total"]


def tournament_select(population, fitnesses, rng):
    # Pick TOURNAMENT_SIZE distinct candidates and return the fittest

    # A small tournament balances selection pressure with continued population
    # diversity, increasing its size favors fitter candidates more strongly

    contenders = rng.choice(len(population), TOURNAMENT_SIZE, replace=False)
    winner = contenders[np.argmax(fitnesses[contenders])]
    return population[winner]


def crossover(parent1, parent2, rng):
    # Apply uniform crossover independently to each leg with CROSSOVER_RATE

    # For a selected leg, exchange all keyframes and all three joint columns
    # between parents, preserving the leg's complete movement as one block

    # If crossover is skipped, return unchanged copies of both parents

    child1, child2 = parent1.copy(), parent2.copy()

    if rng.random() > CROSSOVER_RATE:
        return child1, child2

    for leg in range(N_LEGS):
        if rng.random() < 0.5:
            cols = slice(3 * leg, 3 * leg + 3)
            child1[:, cols] = parent2[:, cols]
            child2[:, cols] = parent1[:, cols]

    return child1, child2


def mutate(chromosome, rng):
    # Mutate genes independently with range-scaled Gaussian noise

    # MUTATION_RATE is the per-gene probability. MUTATION_STRENGTH sets the
    # noise standard deviation as a fraction of that joint's allowed range;
    # clipping keeps every mutated keyframe within its joint limits.

    mask = rng.random(chromosome.shape) < MUTATION_RATE

    noise = rng.normal(
        0.0, MUTATION_STRENGTH * (JOINT_MAX - JOINT_MIN), size=chromosome.shape
    )

    return np.clip(chromosome + mask * noise, JOINT_MIN, JOINT_MAX)


def train_ga():
    # Run the GA and return the best chromosome and per-generation history

    # The history records best and mean fitness, the best chromosome's component
    # scores, and normalized gene spread as a diversity measure

    # The best chromosome is retained across generations, including
    # when a stop condition ends training before the generation limit

    rng = np.random.default_rng()
    max_fitness = sum(WEIGHTS.values())

    # Initialisation
    population = [random_chromosome(rng) for _ in range(POPULATION_SIZE)]
    history = {"best": [], "mean": [], "breakdown": [], "diversity": []}
    best_ever, best_ever_fit, last_improvement = None, -np.inf, 0

    threads = []

    for gen in range(MAX_GENERATIONS):
        # Score every chromosome, then identify the strongest gait in this generation
        fitnesses = np.array([fitness(c) for c in population])
        best_idx = int(np.argmax(fitnesses))

        # Preserve a copy of the global best because later generations may regress
        if fitnesses[best_idx] > best_ever_fit + 1e-6:
            best_ever = population[best_idx].copy()
            best_ever_fit = fitnesses[best_idx]
            last_improvement = gen

        # Measure gene spread relative to each joint's full range as a diversity metric
        genes = np.stack(population)
        spread = genes.std(axis=0) / (JOINT_MAX - JOINT_MIN)

        # Record summary values and component scores for plotting after the GA finishes
        history["best"].append(fitnesses[best_idx])
        history["mean"].append(fitnesses.mean())
        history["breakdown"].append(fitness_breakdown(population[best_idx]))
        history["diversity"].append(float(spread.mean()))

        if gen % 25 == 0:
            b = history["breakdown"][-1]
            if DEBUG_GAIT_PROGRESS:
                # Render periodic gaits in worker threads so GA progress is not blocked
                # by generating and saving each animation
                run_date = str(datetime.now()).replace(" ", "_")
                gait = decode(population[best_idx])

                threads = [x for x in threads if x.is_alive()]

                wait_start = None
                while len(threads) >= MAX_RENDER_THREADS:
                    if wait_start is None:
                        wait_start = time.perf_counter()
                        print(
                            "[DEBUG | gait_animation]: Too many render threads alive waiting for thread to finish..."
                        )
                    threads[0].join()
                    threads = [x for x in threads if x.is_alive()]

                if wait_start is not None:
                    print(
                        f"[DEBUG | gait_animation]: Blocked for {time.perf_counter() - wait_start:.2f}s waiting for a render slot"
                    )

                animation_thread = threading.Thread(
                    target=animate_gait,
                    kwargs={
                        "chromosome": gait,
                        "title": f"generation {gen}",
                        "save": f"gaits/gen-{gen}_{run_date}.gif",
                    },
                )
                animation_thread.start()
                threads.append(animation_thread)

            # Print a compact generation summary with the best and mean fitness scores
            print(
                f"gen {gen:4d} | best {fitnesses[best_idx]:.3f} / {max_fitness:.1f} "
                f"| mean {fitnesses.mean():.3f} | "
                + " ".join(f"{k[:5]} {b[k]:.2f}" for k in WEIGHTS)
            )

        # Stop on near-maximum fitness, a long stall, or MAX_GENERATIONS
        if best_ever_fit >= 0.99 * max_fitness:
            print(f"Stopping at gen {gen}: reached 99% of max fitness.")
            break
        if gen - last_improvement >= STALL_GENERATIONS:
            print(
                f"Stopping at gen {gen}: no improvement for {STALL_GENERATIONS} generations."
            )
            break

        # Carry the strongest chromosomes forward unchanged before breeding the rest
        elite_idx = np.argsort(fitnesses)[-NUM_ELITE:]
        next_population = [population[i].copy() for i in elite_idx]

        # Fill the next generation through tournament selection, crossover, and mutation
        while len(next_population) < POPULATION_SIZE:
            p1 = tournament_select(population, fitnesses, rng)
            p2 = tournament_select(population, fitnesses, rng)
            c1, c2 = crossover(p1, p2, rng)
            next_population.append(mutate(c1, rng))
            if len(next_population) < POPULATION_SIZE:
                next_population.append(mutate(c2, rng))

        population = next_population

    # Wait for all debug animations to finish before returning the final result
    for thread in threads:
        thread.join()

    print(f"Best fitness: {best_ever_fit:.3f} / {max_fitness:.1f}")
    return best_ever, history


def benchmark_stepping_fitness():
    from spider_cw.visualization import plot_fitness
    global TARGET_STRIDE
    original = TARGET_STRIDE
    strides = [0.1, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.6]
    try:
        for stride in strides:
            TARGET_STRIDE = stride

            best, history = train_ga()
            os.makedirs("visualisations", exist_ok=True)
            plot_fitness(history, f"fitness_stepping_bench_{stride}.png")
    finally:
        TARGET_STRIDE = original



def main():
    # Import the plotting helpers used to inspect the best evolved gait
    from spider_cw.visualization import (
        plot_diversity,
        plot_fitness,
        plot_foot_paths,
        plot_footfall,
        plot_gait,
        plot_leg_spline,
    )

    # Prepare the output folder and a timestamp to keep each run's files distinct
    os.makedirs("gaits", exist_ok=True)
    run_date = (
        str(datetime.now())
        .replace(" ", "_")
        .replace(".", "_")
        .replace("-", "_")
        .replace(":", "_")
    )

    # Train the genetic algorithm and convert its best chromosome into joint values
    best, history = train_ga()
    best_gait = decode(best)

    # Save the resulting gait data as JSON for reuse.
    os.makedirs("outputs", exist_ok=True)
    chromo_output = os.path.join("outputs", "chromosome.json")
    with open(chromo_output, "w") as f:
        json.dump(best_gait.tolist(), f, indent=4)

    # Render an animation and diagnostic plots for the best gait and training run
    gaits_path = os.path.join("gaits", f"best-{run_date}.gif")
    animate_gait(best_gait, save=gaits_path)

    os.makedirs("visualisations", exist_ok=True)
    plot_fitness(history)
    plot_gait(best_gait)
    plot_footfall(best_gait)
    plot_foot_paths(best_gait)
    plot_diversity(history)
    plot_leg_spline(best, leg=0)


if __name__ == "__main__":
    main()
    # benchmark_stepping_fitness()
