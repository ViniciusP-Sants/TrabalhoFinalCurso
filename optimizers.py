import random
import numpy as np
from deap import base, creator, tools
from antenna_model import BOUNDS_LOW, BOUNDS_HIGH, evaluate_antenna_fitness

POP_SIZE = 30
MAX_ITER = 100

if not hasattr(creator, "FitnessMin"):
    creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
if not hasattr(creator, "IndividualGA"):
    creator.create("IndividualGA", list, fitness=creator.FitnessMin)
if not hasattr(creator, "ParticlePSO"):
    creator.create("ParticlePSO", list, fitness=creator.FitnessMin, speed=list, best=None)


def init_common_population(seed, pop_size):
    """Gera a mesma população inicial para todos os algoritmos em uma dada seed."""
    rng = np.random.default_rng(seed)
    pop_init = rng.uniform(BOUNDS_LOW, BOUNDS_HIGH, size=(pop_size, len(BOUNDS_LOW)))
    return pop_init.tolist()


# ==============================================================================
# 1. ALGORITMO GENÉTICO (GA) CANÔNICO - DEAP
# ==============================================================================
def run_ga(seed=None, pop_size=POP_SIZE, max_iter=MAX_ITER, cxpb=0.75, mutpb=0.20):
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    init_coords = init_common_population(seed, pop_size)

    toolbox = base.Toolbox()
    toolbox.register("evaluate", evaluate_antenna_fitness)
    toolbox.register("mate", tools.cxBlend, alpha=0.35)
    toolbox.register("mutate", tools.mutGaussian, mu=0.0, sigma=0.25, indpb=0.35)
    toolbox.register("select", tools.selTournament, tournsize=3)

    pop = [creator.IndividualGA(c) for c in init_coords]
    hof = tools.HallOfFame(1)
    convergence_curve = []

    for ind in pop:
        ind.fitness.values = toolbox.evaluate(ind)
    hof.update(pop)
    convergence_curve.append(hof[0].fitness.values[0])

    for _ in range(1, max_iter):
        offspring = toolbox.select(pop, len(pop) - 1)
        offspring = list(map(toolbox.clone, offspring))

        for child1, child2 in zip(offspring[::2], offspring[1::2]):
            if random.random() < cxpb:
                toolbox.mate(child1, child2)
                del child1.fitness.values
                del child2.fitness.values

        for mutant in offspring:
            if random.random() < mutpb:
                toolbox.mutate(mutant)
                del mutant.fitness.values

        for ind in offspring:
            if not ind.fitness.valid:
                ind[:] = np.clip(ind, BOUNDS_LOW, BOUNDS_HIGH).tolist()
                ind.fitness.values = toolbox.evaluate(ind)

        # Elitismo (preserva o melhor indivíduo no Hall of Fame)
        pop[:] = offspring + [toolbox.clone(hof[0])]
        hof.update(pop)
        convergence_curve.append(hof[0].fitness.values[0])

    return list(hof[0]), hof[0].fitness.values[0], np.array(convergence_curve)


# ==============================================================================
# 2. PARTICLE SWARM OPTIMIZATION (PSO) CANÔNICO - DEAP
# ==============================================================================
def run_pso(seed=None, pop_size=POP_SIZE, max_iter=MAX_ITER, w=0.70, c1=1.5, c2=1.5):
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    init_coords = init_common_population(seed, pop_size)
    span = BOUNDS_HIGH - BOUNDS_LOW

    swarm = []
    for c in init_coords:
        part = creator.ParticlePSO(c)
        part.speed = [random.uniform(-0.15 * s, 0.15 * s) for s in span]
        swarm.append(part)

    gbest = None
    convergence_curve = []

    for _ in range(max_iter):
        for part in swarm:
            part.fitness.values = evaluate_antenna_fitness(part)
            if part.best is None or part.fitness.values[0] < part.best.fitness.values[0]:
                part.best = creator.IndividualGA(part)
                part.best.fitness.values = part.fitness.values
            if gbest is None or part.fitness.values[0] < gbest.fitness.values[0]:
                gbest = creator.IndividualGA(part)
                gbest.fitness.values = part.fitness.values

        convergence_curve.append(gbest.fitness.values[0])

        for part in swarm:
            for i in range(len(part)):
                r1, r2 = random.random(), random.random()
                vel_c = c1 * r1 * (part.best[i] - part[i])
                vel_s = c2 * r2 * (gbest[i] - part[i])
                part.speed[i] = w * part.speed[i] + vel_c + vel_s
                # Limita velocidade máxima a 20% do espaço de busca
                v_max = 0.20 * span[i]
                part.speed[i] = float(np.clip(part.speed[i], -v_max, v_max))
                part[i] = float(np.clip(part[i] + part.speed[i], BOUNDS_LOW[i], BOUNDS_HIGH[i]))

    return list(gbest), gbest.fitness.values[0], np.array(convergence_curve)


# ==============================================================================
# 3. GREY WOLF OPTIMIZER (GWO) CANÔNICO - DEAP + NumPy
# ==============================================================================
def run_gwo(seed=None, pop_size=POP_SIZE, max_iter=MAX_ITER):
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    init_coords = init_common_population(seed, pop_size)
    pack = [creator.IndividualGA(c) for c in init_coords]
    dim = len(BOUNDS_LOW)

    alpha_pos, alpha_score = np.zeros(dim), float("inf")
    beta_pos, beta_score = np.zeros(dim), float("inf")
    delta_pos, delta_score = np.zeros(dim), float("inf")

    convergence_curve = []

    for it in range(max_iter):
        for wolf in pack:
            wolf[:] = np.clip(wolf, BOUNDS_LOW, BOUNDS_HIGH).tolist()
            wolf.fitness.values = evaluate_antenna_fitness(wolf)
            fit = wolf.fitness.values[0]

            if fit < alpha_score:
                delta_score, delta_pos = beta_score, beta_pos.copy()
                beta_score, beta_pos = alpha_score, alpha_pos.copy()
                alpha_score, alpha_pos = fit, np.array(wolf, dtype=float)
            elif fit < beta_score:
                delta_score, delta_pos = beta_score, beta_pos.copy()
                beta_score, beta_pos = fit, np.array(wolf, dtype=float)
            elif fit < delta_score:
                delta_score, delta_pos = fit, np.array(wolf, dtype=float)

        convergence_curve.append(alpha_score)

        # Decaimento linear canônico de 'a' de 2 até 0 (Mirjalili et al., 2014)
        a = 2.0 - it * (2.0 / max_iter)

        for wolf in pack:
            X = np.array(wolf, dtype=float)

            r1, r2 = np.random.rand(dim), np.random.rand(dim)
            X1 = alpha_pos - (2.0 * a * r1 - a) * np.abs(2.0 * r2 * alpha_pos - X)

            r1, r2 = np.random.rand(dim), np.random.rand(dim)
            X2 = beta_pos - (2.0 * a * r1 - a) * np.abs(2.0 * r2 * beta_pos - X)

            r1, r2 = np.random.rand(dim), np.random.rand(dim)
            X3 = delta_pos - (2.0 * a * r1 - a) * np.abs(2.0 * r2 * delta_pos - X)

            wolf[:] = np.clip((X1 + X2 + X3) / 3.0, BOUNDS_LOW, BOUNDS_HIGH).tolist()

    return alpha_pos.tolist(), float(alpha_score), np.array(convergence_curve)