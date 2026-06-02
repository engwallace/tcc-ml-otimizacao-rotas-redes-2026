"""
Script Principal de Execução de Experimentos para TCC

Análise Comparativa de Algoritmos de Aprendizado de Máquina
Aplicados à Otimização de Rotas em Redes de Comunicação Simuladas

Autor: Wallace Salvador Ferreira da Silva
Centro Universitário Internacional – UNINTER
Engenharia da Computação - 2026

Uso: python run_experiments.py
"""

import sys
import os
import json
import time
from typing import Dict
import numpy as np
import pandas as pd

# Fix encoding for Windows console without replacing stdout on import.
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

sys.path.insert(0, os.path.dirname(__file__))

from network_simulator import NetworkSimulator
from ml_models import (
    create_models, prepare_data, run_model_comparison,
    select_best_path, FEATURE_COLUMNS
)
from visualizations import (
    plot_topology, plot_model_comparison_bars, plot_predictions_scatter,
    plot_training_times, plot_scenario_comparison, plot_improvement_heatmap,
    plot_cross_validation, plot_feature_importance, plot_residuals,
    generate_results_table, export_results_csv
)


def print_header():
    print("\n" + "=" * 72)
    print("  TCC - ENGENHARIA DA COMPUTAÇÃO - UNINTER")
    print("  Análise Comparativa de Algoritmos de ML para Otimização de Rotas")
    print("  Wallace Salvador Ferreira da Silva - 2026")
    print("=" * 72)


def step1_topology(sim: NetworkSimulator):
    """Etapa 1: Análise da topologia da rede."""
    print("\n" + "-" * 50)
    print("  ETAPA 1: TOPOLOGIA DA REDE")
    print("-" * 50)

    info = sim.get_topology_info()
    print(f"  Nós: {info['num_nodes']}")
    print(f"  Arestas: {info['num_edges']}")
    print(f"  Grau médio: {info['avg_degree']:.2f}")
    print(f"  Diâmetro: {info['diameter']}")
    print(f"  Coef. Agrupamento: {info['avg_clustering']:.4f}")
    print(f"  Densidade: {info['density']:.4f}")
    print(f"  Conectada: {info['is_connected']}")

    plot_topology(sim.graph)
    return info


def step2_collect_data(sim: NetworkSimulator, num_samples: int = 3000):
    """Etapa 2: Coleta de dados de treinamento."""
    print("\n" + "-" * 50)
    print("  ETAPA 2: COLETA DE DADOS DE TREINAMENTO")
    print("-" * 50)

    start = time.time()
    raw_data = sim.collect_training_data(num_samples=num_samples)
    elapsed = time.time() - start

    df = pd.DataFrame(raw_data)
    print(f"  Amostras coletadas: {len(raw_data)}")
    print(f"  Tempo de coleta: {elapsed:.2f}s")
    print(f"  Cenários representados: {df['scenario'].value_counts().to_dict()}")
    print(f"\n  Estatísticas descritivas da latência real:")
    print(f"    Média: {df['real_latency'].mean():.4f} ms")
    print(f"    Desvio padrão: {df['real_latency'].std():.4f} ms")
    print(f"    Mín: {df['real_latency'].min():.4f} ms")
    print(f"    Máx: {df['real_latency'].max():.4f} ms")
    print(f"    Mediana: {df['real_latency'].median():.4f} ms")

    return raw_data


def step3_train_compare(raw_data):
    """Etapa 3: Treinamento e comparação de modelos."""
    print("\n" + "-" * 50)
    print("  ETAPA 3: TREINAMENTO E COMPARAÇÃO DE MODELOS")
    print("-" * 50)

    results = run_model_comparison(raw_data, test_size=0.2)

    # Tabela resumo
    table = generate_results_table(results)
    print(f"\n  TABELA RESUMO (ordenada por RMSE):")
    print(f"  {'Modelo':<25} {'R²':>8} {'RMSE':>10} {'MAE':>10} {'MAPE%':>8} {'Treino(s)':>10}")
    print(f"  {'-'*75}")
    for _, row in table.iterrows():
        print(f"  {row['model']:<25} {row['r2']:>8.4f} {row['rmse']:>10.4f} "
              f"{row['mae']:>10.4f} {row['mape']:>8.2f} {row['training_time_s']:>10.4f}")

    return results


def step4_scenario_evaluation(sim: NetworkSimulator, results: Dict):
    """Etapa 4: Avaliação por cenário de carga."""
    print("\n" + "-" * 50)
    print("  ETAPA 4: AVALIAÇÃO POR CENÁRIO DE CARGA")
    print("-" * 50)

    # Encontrar melhor modelo
    eval_df = pd.DataFrame(results['evaluation'])
    best_model_name = eval_df.loc[eval_df['rmse'].idxmin(), 'model']
    best_model = results['models'][best_model_name]
    print(f"  Melhor modelo selecionado: {best_model_name}")

    scenarios = ["low", "medium", "high"]
    scenario_results = {}
    nodes = list(sim.graph.nodes())
    num_tests = 200

    for scenario in scenarios:
        print(f"\n  Cenário: {scenario.upper()}")
        trad_latencies = []
        trad_losses = []
        trad_throughputs = []
        ml_latencies = []
        ml_losses = []
        ml_throughputs = []

        for _ in range(num_tests):
            sim.set_load_scenario(scenario)
            src = sim.rng.choice(nodes)
            dst = sim.rng.choice([n for n in nodes if n != src])

            # --- TRADICIONAL: menor número de saltos ---
            trad_path = sim.shortest_path_hops(src, dst)
            trad_result = sim.simulate_flow(src, dst, trad_path)
            trad_latencies.append(trad_result.total_latency)
            trad_losses.append(trad_result.packet_loss * 100)
            trad_throughputs.append(trad_result.throughput)

            # --- ML: selecionar melhor caminho ---
            all_paths = sim.get_all_simple_paths(src, dst, max_length=6)
            if all_paths:
                paths_features = [sim.get_path_features(p) for p in all_paths]
                valid_features = [f for f in paths_features if f.get('valid', False)]
                if valid_features:
                    best_idx, _ = select_best_path(best_model, valid_features)
                    valid_paths = [all_paths[i] for i, f in enumerate(paths_features) if f.get('valid', False)]
                    ml_path = valid_paths[best_idx] if best_idx < len(valid_paths) else trad_path
                else:
                    ml_path = trad_path
            else:
                ml_path = trad_path

            ml_result = sim.simulate_flow(src, dst, ml_path)
            ml_latencies.append(ml_result.total_latency)
            ml_losses.append(ml_result.packet_loss * 100)
            ml_throughputs.append(ml_result.throughput)

        scenario_results[scenario] = {
            'traditional': {
                'avg_latency': np.mean(trad_latencies),
                'std_latency': np.std(trad_latencies),
                'avg_loss': np.mean(trad_losses),
                'std_loss': np.std(trad_losses),
                'avg_throughput': np.mean(trad_throughputs),
                'std_throughput': np.std(trad_throughputs),
            },
            'ml_best': {
                'avg_latency': np.mean(ml_latencies),
                'std_latency': np.std(ml_latencies),
                'avg_loss': np.mean(ml_losses),
                'std_loss': np.std(ml_losses),
                'avg_throughput': np.mean(ml_throughputs),
                'std_throughput': np.std(ml_throughputs),
            }
        }

        # Imprimir resultados do cenário
        trad = scenario_results[scenario]['traditional']
        ml = scenario_results[scenario]['ml_best']
        print(f"    Tradicional → Latência: {trad['avg_latency']:.2f}±{trad['std_latency']:.2f} ms | "
              f"Perda: {trad['avg_loss']:.2f}% | Throughput: {trad['avg_throughput']:.2f} Mbps")
        print(f"    ML ({best_model_name}) → Latência: {ml['avg_latency']:.2f}±{ml['std_latency']:.2f} ms | "
              f"Perda: {ml['avg_loss']:.2f}% | Throughput: {ml['avg_throughput']:.2f} Mbps")

        # Calcular melhoria
        lat_improvement = ((trad['avg_latency'] - ml['avg_latency']) / trad['avg_latency']) * 100
        loss_improvement = ((trad['avg_loss'] - ml['avg_loss']) / trad['avg_loss']) * 100 if trad['avg_loss'] > 0 else 0
        print(f"    Melhoria → Latência: {lat_improvement:+.1f}% | Perda: {loss_improvement:+.1f}%")

    return scenario_results


def step5_generate_evidence(results, scenario_results):
    """Etapa 5: Geração de todas as evidências visuais."""
    print("\n" + "-" * 50)
    print("  ETAPA 5: GERAÇÃO DE EVIDÊNCIAS VISUAIS")
    print("-" * 50)

    plot_model_comparison_bars(results)
    plot_predictions_scatter(results)
    plot_training_times(results)
    plot_scenario_comparison(scenario_results)
    plot_improvement_heatmap(scenario_results)
    plot_cross_validation(results)
    plot_feature_importance(results)
    plot_residuals(results)
    export_results_csv(results, scenario_results)

    print(f"\n  Todas as evidências geradas na pasta 'evidencias/'!")


def main():
    print_header()

    # Etapa 1: Criar e analisar topologia
    sim = NetworkSimulator(num_nodes=16, seed=42)
    topo_info = step1_topology(sim)

    # Etapa 2: Coletar dados
    raw_data = step2_collect_data(sim, num_samples=3000)

    # Etapa 3: Treinar e comparar modelos
    results = step3_train_compare(raw_data)

    # Etapa 4: Avaliar por cenários de carga
    scenario_results = step4_scenario_evaluation(sim, results)

    # Etapa 5: Gerar todas as evidências
    step5_generate_evidence(results, scenario_results)

    # Resumo final
    print("\n" + "=" * 72)
    print("  EXPERIMENTO CONCLUÍDO COM SUCESSO!")
    print("=" * 72)
    print(f"\n  Arquivos gerados na pasta 'evidencias/':")
    evidencias_dir = os.path.join(os.path.dirname(__file__), '..', 'evidencias')
    if os.path.exists(evidencias_dir):
        for f in sorted(os.listdir(evidencias_dir)):
            size = os.path.getsize(os.path.join(evidencias_dir, f))
            print(f"    {f} ({size/1024:.1f} KB)")

    print(f"\n  Total de amostras: {len(raw_data)}")
    print(f"  Modelos avaliados: {len(results['evaluation'])}")
    eval_df = pd.DataFrame(results['evaluation'])
    best = eval_df.loc[eval_df['rmse'].idxmin()]
    print(f"  Melhor modelo: {best['model']} (R²={best['r2']:.4f}, RMSE={best['rmse']:.4f})")
    print()


if __name__ == '__main__':
    main()
