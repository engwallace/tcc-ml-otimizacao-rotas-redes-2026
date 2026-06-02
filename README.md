# Análise Comparativa de Algoritmos de Machine Learning Aplicados à Otimização de Rotas em Redes de Comunicação Simuladas

> **TCC – Engenharia da Computação · UNINTER · 2026**  
> Autor: Wallace Salvador Ferreira da Silva · Co-autor: Leonardo Correia

---

## 📄 Trabalho Completo (PDF)

**[TCC_ML_Otimizacao_Rotas_Redes_2026.pdf](https://github.com/engwallace/tcc-ml-otimizacao-rotas-redes-2026/raw/main/TCC_ML_Otimizacao_Rotas_Redes_2026.pdf)**

## 🌐 Página de Resultados (GitHub Pages)

**<a href="https://engwallace.github.io/tcc-ml-otimizacao-rotas-redes-2026/" target="_blank">https://engwallace.github.io/tcc-ml-otimizacao-rotas-redes-2026/</a>**

A página interativa contém todos os resultados experimentais: gráficos, tabelas, testes estatísticos e galeria completa de figuras.

---

## Resumo

Este trabalho realiza uma análise comparativa de **sete algoritmos de aprendizado de máquina (ML)** aplicados à otimização de rotas em redes de comunicação simuladas. O sistema foi desenvolvido em **Python**, com simulador de rede próprio, e avalia o impacto dos modelos em métricas de desempenho (latência, perda de pacotes e throughput), comparando-os ao roteamento por hop count e ao algoritmo de Dijkstra ponderado por latência. A validação é feita com testes estatísticos de significância (Wilcoxon pareado e Cohen's d).

---

## Estrutura do Repositório

```
.
├── index.html                        # Página de resultados (GitHub Pages)
├── requirements.txt                  # Dependências Python para reprodução
├── simulacao/
│   ├── network_simulator.py          # Simulador de rede (malha parcial, 16-64 nós)
│   ├── ml_models.py                  # Treinamento e avaliação dos 7 modelos de ML
│   ├── run_experiments.py            # Pipeline de experimentos principal
│   ├── run_experiments_v2.py         # Pipeline com GridSearch e multitopologia
│   ├── visualizations.py             # Geração de gráficos e tabelas
│   └── visualizations_v2.py          # Visualizações estendidas
└── evidencias/
    ├── tabela_resultados_modelos.csv  # Métricas R², RMSE, MAE, MAPE dos 7 modelos
    ├── tabela_gridsearch.csv         # Resultados do GridSearch (top 3 modelos)
    ├── tabela_comparacao_triplice.csv # ML vs. Dijkstra vs. Hop Count
    ├── tabela_cenarios.csv           # Desempenho por cenário de carga
    ├── tabela_multitopologia.csv     # Escalabilidade (16, 32 e 64 nós)
    ├── tabela_testes_estatisticos.csv # Wilcoxon pareado + Cohen's d
    ├── tabela_tempo_decisao.csv      # Tempo de decisão de roteamento
    └── *.png                         # 19 figuras de evidências experimentais
```

---

## Metodologia

### Ambiente de Simulação

- Simulador implementado em **Python 3.14** com `NetworkX` e `scikit-learn`
- Topologia em **malha parcial** com 16 nós e 27 enlaces (grade 4×4 com diagonais aleatórias)
- Latência efetiva modelada por filas M/M/1: $L_{eff} = L_{base} / (1 - \rho)$
- **15.000 amostras** coletadas em 4 cenários de carga

### Cenários de Carga

| Cenário | Utilização | Perda de pacotes | Descrição |
|---------|-----------|-----------------|-----------|
| Baixa (Low) | 5–20% | < 1% | Operação normal |
| Média (Medium) | 30–60% | 1–5% | Pico moderado |
| Alta (High) | 60–95% | 5–15% | Congestionamento severo |
| Com Picos (Spike) | 10–98% | variável | Rajadas aleatórias |

### Modelos de ML Avaliados

1. Regressão Linear
2. Ridge Regression (regularização L2)
3. Árvore de Decisão
4. **Random Forest** ← melhor custo-benefício
5. **Gradient Boosting**
6. SVR (kernel RBF)
7. **Rede Neural MLP** ← melhor R²

### Avaliação

- Métricas: **R²**, **RMSE**, **MAE**, **MAPE**
- Validação cruzada **5-fold**
- **GridSearch** com 3-fold nos 3 melhores modelos
- Comparação tríplice: ML × Dijkstra × Hop Count (200 fluxos/cenário)
- Testes estatísticos: **Wilcoxon pareado** + **Cohen's d**
- Escalabilidade: topologias de **16, 32 e 64 nós**

---

## Principais Resultados

### Desempenho Preditivo

| Modelo | R² | RMSE (ms) | MAE (ms) | MAPE |
|--------|-----|-----------|----------|------|
| MLP Neural Network | 0,9934 | 3,030 | 1,853 | 5,42% |
| Gradient Boosting | 0,9931 | 3,096 | 1,754 | 4,46% |
| Random Forest | 0,9925 | 3,221 | 1,801 | 4,28% |
| Árvore de Decisão | 0,9904 | 3,647 | 1,991 | 4,78% |
| SVR (RBF) | 0,9833 | 4,818 | 1,897 | 4,93% |
| Regressão Linear | 0,9557 | 7,844 | 5,038 | 24,26% |
| Ridge Regression | 0,9557 | 7,844 | 5,038 | 24,26% |

### Comparação Tríplice (cenário Alta carga)

| Método | Latência Média | Redução vs. Hop Count |
|--------|---------------|----------------------|
| Hop Count | 35,63 ms | — |
| **ML** | **25,43 ms** | **−28,6%** |
| Dijkstra ponderado | 24,94 ms | −30,0% |

### Testes Estatísticos

- **ML vs. Hop Count:** p < 0,001 em todos os cenários ✓ (diferença significativa)
- **ML vs. Dijkstra:** p > 0,76 em todos os cenários (desempenho equivalente)
- O ML aprende a **aproximar a solução ótima** do Dijkstra com potencial de adaptação dinâmica
- Na avaliação por cenário de carga, o ML Best atingiu redução de 30,7% em alta carga.

---

## Como Reproduzir os Experimentos

### Pré-requisitos

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

### Executar

```bash
# Experimento principal (7 modelos + comparação tríplice)
python simulacao/run_experiments.py

# Experimento completo (+ GridSearch + multitopologia)
python simulacao/run_experiments_v2.py
```

Os resultados são gerados na pasta `evidencias/` (CSVs + PNGs).

---

## Tecnologias Utilizadas

![Python](https://img.shields.io/badge/Python-3.14-blue?logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-orange?logo=scikit-learn)
![NetworkX](https://img.shields.io/badge/NetworkX-3.x-green)
![Matplotlib](https://img.shields.io/badge/Matplotlib-3.x-blue)

---

## Referências Principais

- MITCHELL, T. M. *Machine Learning*. New York: McGraw-Hill, 1997.
- KUROSE, J. F.; ROSS, K. W. *Computer Networking: a Top-Down Approach*. 6. ed. Pearson, 2013.
- PEDREGOSA, F. et al. Scikit-learn: Machine Learning in Python. *JMLR*, v. 12, p. 2825–2830, 2011.
- GOODFELLOW, I.; BENGIO, Y.; COURVILLE, A. *Deep Learning*. MIT Press, 2016.

---

## Licença

Este repositório é de uso acadêmico. Todos os direitos reservados ao autor.
