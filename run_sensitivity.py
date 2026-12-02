import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from optimizers import run_ga, run_pso, run_gwo

N_RUNS = 30
plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.linestyle": "--", "grid.alpha": 0.4})


def run_batch(algo_func, **kwargs):
    """Executa N_RUNS rodadas independentes e retorna médias, desvios e curva média."""
    fits, curves, times = [], [], []
    for run_idx in range(1, N_RUNS + 1):
        seed = 100 + run_idx
        t0 = time.perf_counter()
        _, fit, curve = algo_func(seed=seed, **kwargs)
        times.append((time.perf_counter() - t0) * 1000.0)
        fits.append(fit)
        curves.append(curve)
    return {
        "fit_mean": float(np.mean(fits)),
        "fit_std": float(np.std(fits)),
        "time_ms": float(np.mean(times)),
        "curve_mean": np.mean(curves, axis=0),
    }


def plot_sensitivity(results_dict, title, xlabel, filename):
    plt.figure(figsize=(8, 5))
    styles = ["-", "--", "-."]
    colors = ["#1f77b4", "#ff7f0e", "#d62728"]

    for (label, res), ls, col in zip(results_dict.items(), styles, colors):
        iters = np.arange(1, len(res["curve_mean"]) + 1)
        legend_txt = f"{label} (Final: {res['fit_mean']:.5f} ± {res['fit_std']:.5f})"
        plt.plot(iters, res["curve_mean"], linestyle=ls, color=col, linewidth=2.0, label=legend_txt)

    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("Valor Médio da Função Custo (Fitness)")
    plt.legend(loc="upper right", fontsize=9.5)
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    plt.close()


def main():
    summary = []
    print(f"Iniciando Análise de Sensibilidade ({N_RUNS} execuções por configuração)...\n")

    # --------------------------------------------------------------------------
    # 1. GA: Variação de Gerações (100, 150, 200) e Taxa de Mutação (0.05, 0.20, 0.40)
    # --------------------------------------------------------------------------
    ga_iters = {}
    for g in [100, 150, 200]:
        res = run_batch(run_ga, pop_size=30, max_iter=g, cxpb=0.75, mutpb=0.20)
        ga_iters[f"G = {g}"] = res
        summary.append(["GA", f"Gerações={g}", res["fit_mean"], res["fit_std"], res["time_ms"]])
    plot_sensitivity(ga_iters, "GA: Sensibilidade ao Número de Gerações (Média de 30x)", "Gerações", "fig_sens_ga_geracoes.png")

    ga_mut = {}
    for pm in [0.05, 0.20, 0.40]:
        res = run_batch(run_ga, pop_size=30, max_iter=100, cxpb=0.75, mutpb=pm)
        ga_mut[f"pm = {pm:.2f}"] = res
        summary.append(["GA", f"Mutação={pm:.2f}", res["fit_mean"], res["fit_std"], res["time_ms"]])
    plot_sensitivity(ga_mut, "GA: Sensibilidade à Taxa de Mutação (Média de 30x)", "Gerações", "fig_sens_ga_mutacao.png")

    # --------------------------------------------------------------------------
    # 2. PSO: Variação de Iterações (100, 150, 200) e Peso de Inércia w (0.40, 0.70, 0.90)
    # --------------------------------------------------------------------------
    pso_iters = {}
    for it in [100, 150, 200]:
        res = run_batch(run_pso, pop_size=30, max_iter=it, w=0.70, c1=1.5, c2=1.5)
        pso_iters[f"T = {it}"] = res
        summary.append(["PSO", f"Iterações={it}", res["fit_mean"], res["fit_std"], res["time_ms"]])
    plot_sensitivity(pso_iters, "PSO: Sensibilidade ao Número de Iterações (Média de 30x)", "Iterações", "fig_sens_pso_iteracoes.png")

    pso_w = {}
    for w_val in [0.40, 0.70, 0.90]:
        res = run_batch(run_pso, pop_size=30, max_iter=100, w=w_val, c1=1.5, c2=1.5)
        pso_w[f"w = {w_val:.2f}"] = res
        summary.append(["PSO", f"Inércia w={w_val:.2f}", res["fit_mean"], res["fit_std"], res["time_ms"]])
    plot_sensitivity(pso_w, "PSO: Sensibilidade ao Peso de Inércia w (Média de 30x)", "Iterações", "fig_sens_pso_inercia.png")

    # --------------------------------------------------------------------------
    # 3. GWO: Variação de Iterações (100, 150, 200) e Tamanho da Alcateia N (15, 30, 50)
    # --------------------------------------------------------------------------
    gwo_iters = {}
    for it in [100, 150, 200]:
        res = run_batch(run_gwo, pop_size=30, max_iter=it)
        gwo_iters[f"T = {it}"] = res
        summary.append(["GWO", f"Iterações={it}", res["fit_mean"], res["fit_std"], res["time_ms"]])
    plot_sensitivity(gwo_iters, "GWO: Sensibilidade ao Número de Iterações (Média de 30x)", "Iterações", "fig_sens_gwo_iteracoes.png")

    gwo_pop = {}
    for n_pop in [15, 30, 50]:
        res = run_batch(run_gwo, pop_size=n_pop, max_iter=100)
        gwo_pop[f"N = {n_pop}"] = res
        summary.append(["GWO", f"Alcateia N={n_pop}", res["fit_mean"], res["fit_std"], res["time_ms"]])
    plot_sensitivity(gwo_pop, "GWO: Sensibilidade ao Tamanho da Alcateia (Média de 30x)", "Iterações", "fig_sens_gwo_populacao.png")

    # Salva e imprime a tabela resumo
    df_res = pd.DataFrame(summary, columns=["Algoritmo", "Configuração", "Fitness_Medio", "Fitness_DP", "Tempo_ms"])
    df_res.to_csv("tabela_sensibilidade.csv", index=False)
    print(df_res.to_string(index=False))
    print("\nConcluído! 6 figuras de sensibilidade (300 DPI) e 'tabela_sensibilidade.csv' salvos.")


if __name__ == "__main__":
    main()