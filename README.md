# Otimização Metaheurística de Antena de Microfita (*Patch*) em 2,4 GHz (GA, PSO e GWO) com Validação Eletromagnética 3D (MoM)

Repositório oficial dos códigos-fonte, experimentos estatísticos e scripts de validação eletromagnética desenvolvidos no Trabalho de Conclusão de Curso (TCC) em **Engenharia de Computação** pela **Universidade Federal de Itajubá (UNIFEI – Campus Itabira)**.

---

## Visão Geral

Este projeto apresenta um *benchmark* comparativo, transparente e estatisticamente validado de três algoritmos metaheurísticos em suas versões **100% canônicas** aplicados à síntese geométrica de uma antena de microfita retangular (*patch*) alimentada por linha com recuo (*inset feed*) para operação na banda ISM de **2,4 GHz**:

- **GA** (*Genetic Algorithm*) — implementado nativamente via `DEAP`;
- **PSO** (*Particle Swarm Optimization*) — implementado nativamente via `DEAP`;
- **GWO** (*Grey Wolf Optimizer*) — adaptação híbrida em `DEAP` + `NumPy`.

O fluxo de engenharia adotado opera em duas camadas complementares:
1. **Otimização e Benchmark Estatístico (Python 3.12):** acoplamento das metaheurísticas a um modelo analítico-empírico de linha de transmissão (substrato FR4: $\varepsilon_r = 4{,}4$, $h = 1{,}6\text{ mm}$, $\tan\delta = 0{,}02$) para otimizar o comprimento ($L$), a largura ($W$) e o recuo da alimentação ($X_f$) em **30 execuções independentes pareadas por população inicial**, seguidas de análise de sensibilidade paramétrica e testes estatísticos não paramétricos.
2. **Validação em Onda Completa e Ajuste Fino 3D (MATLAB Antenna Toolbox):** simulação tridimensional pelo **Método dos Momentos (MoM)** (`patchMicrostripInsetfed`) da solução vencedora do PSO, quantificando os efeitos parasitas do plano de terra finito ($50{,}0 \times 55{,}0\text{ mm}$) e das fendas de alimentação, seguida de sintonia fina coordenada de $L$ e $X_f$.

---

## Estrutura do Repositório

```text
.
├── python/
│   ├── antenna_model.py        # Modelo analítico-empírico de linha de transmissão (FR4, 2,4 GHz) e função fitness
│   ├── optimizers.py           # Implementações canônicas de GA, PSO e GWO (DEAP / NumPy)
│   ├── run_experiments.py      # Execução das 30 rodadas pareadas, sensibilidade paramétrica e testes estatísticos
│   └── plot_results.py         # Geração dos gráficos comparativos (S11, VSWR, convergência e boxplot)
├── figuras/                    # Gráficos e diagramas gerados em alta resolução (300 DPI)
└── README.md
```

---

## Principais Resultados

### 1. Benchmark Metaheurístico em Python (Média de 30 Execuções Pareadas)

Configuração padrão: população $N = 30$, $T_{\max} = 100$ iterações, mesmas populações iniciais para os três algoritmos.

| Modelo / Algoritmo | L (mm) | W (mm) | X<sub>f</sub> (mm) | f<sub>r</sub> (GHz) | S<sub>11</sub> (dB) | VSWR | Ganho (dBi) | BW (MHz) | Fitness Médio |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline** (Não Otimizado) | 32,00 | 38,00 | 10,00 | 2,2238 | -2,69 | 6,50 | -0,27 | 91,0 | 4,92708 |
| **GWO** (Canônico) | 29,53 | 38,26 | 10,12 | 2,4001 | -21,49 | 1,18 | 3,46 | 164,3 | 0,27605 |
| **GA** (Canônico) | 29,53 | 38,36 | 10,10 | 2,4000 | -21,72 | 1,18 | 3,47 | 165,9 | 0,26351 |
| **PSO (Canônico)** | **29,54** | **38,25** | **10,10** | **2,4000** | **-21,98** | **1,17** | **3,50** | **170,0** | **0,25619** |

- **Validação Estatística Não Paramétrica:** Testes globais de **Friedman** ($Q = 49{,}4000$, $p = 1{,}87 \times 10^{-11}$) e **Kruskal-Wallis** ($H = 65{,}2610$, $p = 6{,}74 \times 10^{-15}$), seguidos por comparações *post-hoc* bilaterais de **Wilcoxon** com correção de Bonferroni ($\alpha_{\text{Bonf}} = 0{,}0167$), confirmando a hierarquia estatisticamente significativa: **$\text{PSO} \succ \text{GA} \succ \text{GWO}$**.
- **Sensibilidade Paramétrica:** Avaliada para $T_{\max} \in \{100, 150, 200\}$, mutação do GA ($p_m \in \{0{,}05; 0{,}20; 0{,}40\}$), inércia do PSO ($w \in \{0{,}40; 0{,}70; 0{,}90\}$) e alcateia do GWO ($N \in \{15, 30, 50\}$).

### 2. Validação Eletromagnética em Onda Completa (MATLAB Antenna Toolbox — MoM)

Substrato FR4 ($1{,}6\text{ mm}$, $\varepsilon_r = 4{,}4$, $\tan\delta = 0{,}02$), cobre $35\;\mu\text{m}$, plano de terra $50{,}0 \times 55{,}0\text{ mm}$, $W_f = 3{,}05\text{ mm}$ e fendas $g = 1{,}50\text{ mm}$.

| Métrica | Python (PSO) | MATLAB MoM (PSO Direto) | MATLAB MoM (Ajuste 3D) |
| :--- | :---: | :---: | :---: |
| Comprimento $L$ (mm) | 29,54 | 29,54 | **30,70** |
| Largura $W$ (mm) | 38,25 | 38,25 | **38,25** |
| Recuo $X_f$ (mm) | 10,10 | 10,10 | **9,50** |
| Frequência de ressonância $f_r$ (GHz) | 2,4000 | 2,5440 | **2,4190** |
| $S_{11}$ na ressonância (dB) | -21,98 | -11,49 | **-11,11** |
| $S_{11}$ em 2,400 GHz (dB) | -21,98 | -3,02 | **-10,35** |
| VSWR em 2,400 GHz | 1,17 | 5,81 | **1,87** |
| Largura de banda -10 dB (MHz) | 170,0 | 63,0 | **46,0** |
| Eficiência de radiação em 2,4 GHz (%) | 49,1 | 49,1 | **48,9** |
| Ganho IEEE em 2,4 GHz (dBi) | — | 3,34 | **3,33** |
| Ganho Realizado em 2,4 GHz (dBi) | 3,50 | 0,34 | **2,91** |

---

## Requisitos e Instalação

### Ambiente Python (Otimização e Estatística)
- **Python 3.12+**
- Bibliotecas necessárias:

```bash
pip install deap numpy scipy matplotlib
```

### Ambiente MATLAB (Validação Eletromagnética 3D)
- **MATLAB** (R2022b ou superior recomendado)
- **Antenna Toolbox**

---

## Como Executar

### 1. Benchmark de Otimização e Análise Estatística (Python)

```bash
git clone [https://github.com/SEU-USUARIO/SEU-REPOSITORIO.git](https://github.com/SEU-USUARIO/SEU-REPOSITORIO.git)
cd SEU-REPOSITORIO/python
python run_experiments.py
```
Os experimentos utilizam sementes fixas e populações iniciais pareadas, assegurando a reprodutibilidade exata das métricas e dos testes estatísticos reportados na monografia.

---

## Autor

**Vinícius Pereira dos Santos**  
Graduando em Engenharia de Computação — Universidade Federal de Itajubá (UNIFEI), Campus Itabira  
Minas Gerais, Brasil
