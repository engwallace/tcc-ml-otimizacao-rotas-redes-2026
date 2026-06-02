"""
Script de Experimentos AMPLIADOS para TCC - Versão 2.0

Inclui todas as melhorias:
1. Testes estatísticos de significância (Wilcoxon, t-test)
2. GridSearch de hiperparâmetros
3. Curvas de aprendizado
4. Matriz de correlação e distribuições do dataset
5. Comparação com Dijkstra ponderado (latência)
6. Análise por modelo × cenário
7. Topologias maiores (32 e 64 nós)
8. Tempo de decisão end-to-end

Autor: Wallace Salvador Ferreira da Silva
Centro Universitário Internacional – UNINTER
Engenharia da Computação - 2026
"""

import sys
import os
import time
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import GridSearchCV, learning_curve, train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, os.path.dirname(__file__))

from network_simulator import NetworkSimulator
from ml_models import (
    create_models, prepare_data, run_model_comparison,
    select_best_path, FEATURE_COLUMNS, TARGET_COLUMN, RouteOptimizer
)
from visualizations import (
    plot_topology, plot_model_comparison_bars, plot_predictions_scatter,
    plot_training_times, plot_scenario_comparison, plot_improvement_heatmap,
    plot_cross_validation, plot_feature_importance, plot_residuals,
    generate_results_table, export_results_csv
)
from visualizations_v2 import (
    plot_correlation_matrix, plot_dataset_distributions,
    plot_learning_curves, plot_statistical_tests,
    plot_all_models_scenarios, plot_multi_topology_comparison,
    plot_gridsearch_results, plot_dijkstra_comparison,
    plot_end_to_end_times, plot_dataset_boxplots_by_scenario,
    export_all_csv_v2
)


OUTPUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'evidencias')


def print_header():
    print("\n" + "=" * 72)
    print("  TCC - ENGENHARIA DA COMPUTAÇÃO - UNINTER (v2.0 - AMPLIADO)")
    print("  Análise Comparativa de Algoritmos de ML para Otimização de Rotas")
    print("  Wallace Salvador Ferreira da Silva - 2026")
    print("=" * 72)


def step1_topology(sim: NetworkSimulator):
    print("\n" + "-" * 60)
    print("  ETAPA 1: TOPOLOGIA DA REDE")
    print("-" * 60)
    info = sim.get_topology_info()
    for k, v in info.items():
        print(f"  {k}: {v}")
    plot_topology(sim.graph)
    return info


def step2_collect_data(sim: NetworkSimulator, num_samples: int = 3000):
    print("\n" + "-" * 60)
    print("  ETAPA 2: COLETA DE DADOS DE TREINAMENTO")
    print("-" * 60)
    start = time.time()
    raw_data = sim.collect_training_data(num_samples=num_samples)
    elapsed = time.time() - start
    df = pd.DataFrame(raw_data)
    print(f"  Amostras: {len(raw_data)} | Tempo: {elapsed:.2f}s")
    print(f"  Cenários: {df['scenario'].value_counts().to_dict()}")
    print(f"  Latência real → Média: {df['real_latency'].mean():.2f} | "
          f"Std: {df['real_latency'].std():.2f} | "
          f"Med: {df['real_latency'].median():.2f} ms")
    return raw_data


def step3_train_compare(raw_data):
    print("\n" + "-" * 60)
    print("  ETAPA 3: TREINAMENTO E COMPARAÇÃO DE MODELOS")
    print("-" * 60)
    results = run_model_comparison(raw_data, test_size=0.2)
    table = generate_results_table(results)
    print(f"\n  {'Modelo':<25} {'R²':>8} {'RMSE':>10} {'MAE':>10} {'MAPE%':>8}")
    print(f"  {'-'*60}")
    for _, row in table.iterrows():
        print(f"  {row['model']:<25} {row['r2']:>8.4f} {row['rmse']:>10.4f} "
              f"{row['mae']:>10.4f} {row['mape']:>8.2f}")
    return results


# ==============================================================
# NOVA ETAPA: Testes Estatísticos de Significância
# ==============================================================
def step_statistical_tests(sim: NetworkSimulator, results: dict, num_trials: int = 100):
    """Testes de significância: ML vs Tradicional vs Dijkstra ponderado."""
    print("\n" + "-" * 60)
    print("  ETAPA NOVA: TESTES ESTATÍSTICOS DE SIGNIFICÂNCIA")
    print("-" * 60)

    eval_df = pd.DataFrame(results['evaluation'])
    best_model_name = eval_df.loc[eval_df['rmse'].idxmin(), 'model']
    best_model = results['models'][best_model_name]

    nodes = list(sim.graph.nodes())
    scenarios = ["low", "medium", "high"]
    test_results = {}

    for scenario in scenarios:
        trad_lats = []
        dijkstra_lats = []
        ml_lats = []

        for _ in range(num_trials):
            sim.set_load_scenario(scenario)
            src = sim.rng.choice(nodes)
            dst = sim.rng.choice([n for n in nodes if n != src])

            # Tradicional (hop count)
            trad_path = sim.shortest_path_hops(src, dst)
            trad_res = sim.simulate_flow(src, dst, trad_path)
            trad_lats.append(trad_res.total_latency)

            # Dijkstra ponderado (latência)
            dijk_path = sim.shortest_path_latency(src, dst)
            dijk_res = sim.simulate_flow(src, dst, dijk_path)
            dijkstra_lats.append(dijk_res.total_latency)

            # ML
            all_paths = sim.get_all_simple_paths(src, dst, max_length=6)
            if all_paths:
                pf = [sim.get_path_features(p) for p in all_paths]
                valid = [(i, f) for i, f in enumerate(pf) if f.get('valid', False)]
                if valid:
                    idxs, feats = zip(*valid)
                    best_idx, _ = select_best_path(best_model, list(feats))
                    ml_path = all_paths[idxs[best_idx]]
                else:
                    ml_path = trad_path
            else:
                ml_path = trad_path

            ml_res = sim.simulate_flow(src, dst, ml_path)
            ml_lats.append(ml_res.total_latency)

        trad_arr = np.array(trad_lats)
        dijk_arr = np.array(dijkstra_lats)
        ml_arr = np.array(ml_lats)

        # Teste de Wilcoxon (pareado, não paramétrico)
        result_ml_trad = stats.wilcoxon(trad_arr, ml_arr, alternative='greater')
        result_ml_dijk = stats.wilcoxon(dijk_arr, ml_arr, alternative='greater')
        result_dijk_trad = stats.wilcoxon(trad_arr, dijk_arr, alternative='greater')
        stat_ml_trad, p_ml_trad = float(result_ml_trad.statistic), float(result_ml_trad.pvalue)  # type: ignore[reportAttributeAccessIssue]
        stat_ml_dijk, p_ml_dijk = float(result_ml_dijk.statistic), float(result_ml_dijk.pvalue)  # type: ignore[reportAttributeAccessIssue]
        stat_dijk_trad, p_dijk_trad = float(result_dijk_trad.statistic), float(result_dijk_trad.pvalue)  # type: ignore[reportAttributeAccessIssue]

        # Teste t pareado
        result_t_ml_trad = stats.ttest_rel(trad_arr, ml_arr)
        result_t_ml_dijk = stats.ttest_rel(dijk_arr, ml_arr)
        t_ml_trad, tp_ml_trad = float(result_t_ml_trad.statistic), float(result_t_ml_trad.pvalue)  # type: ignore[reportAttributeAccessIssue]
        t_ml_dijk, tp_ml_dijk = float(result_t_ml_dijk.statistic), float(result_t_ml_dijk.pvalue)  # type: ignore[reportAttributeAccessIssue]

        # Effect size (Cohen's d)
        def cohens_d(a, b):
            diff = a - b
            return diff.mean() / diff.std() if diff.std() > 0 else 0

        test_results[scenario] = {
            'traditional': {'mean': trad_arr.mean(), 'std': trad_arr.std(), 'data': trad_arr},
            'dijkstra': {'mean': dijk_arr.mean(), 'std': dijk_arr.std(), 'data': dijk_arr},
            'ml': {'mean': ml_arr.mean(), 'std': ml_arr.std(), 'data': ml_arr},
            'wilcoxon_ml_vs_trad': {'statistic': stat_ml_trad, 'p_value': p_ml_trad},
            'wilcoxon_ml_vs_dijk': {'statistic': stat_ml_dijk, 'p_value': p_ml_dijk},
            'wilcoxon_dijk_vs_trad': {'statistic': stat_dijk_trad, 'p_value': p_dijk_trad},
            'ttest_ml_vs_trad': {'t_stat': t_ml_trad, 'p_value': tp_ml_trad},
            'ttest_ml_vs_dijk': {'t_stat': t_ml_dijk, 'p_value': tp_ml_dijk},
            'cohens_d_ml_vs_trad': cohens_d(trad_arr, ml_arr),
            'cohens_d_ml_vs_dijk': cohens_d(dijk_arr, ml_arr),
        }

        print(f"\n  Cenário: {scenario.upper()}")
        print(f"    Hop Count:  {trad_arr.mean():.2f} ± {trad_arr.std():.2f} ms")
        print(f"    Dijkstra:   {dijk_arr.mean():.2f} ± {dijk_arr.std():.2f} ms")
        print(f"    ML:         {ml_arr.mean():.2f} ± {ml_arr.std():.2f} ms")
        print(f"    Wilcoxon ML vs Hop Count: p={p_ml_trad:.6f} {'***' if p_ml_trad < 0.001 else '**' if p_ml_trad < 0.01 else '*' if p_ml_trad < 0.05 else 'ns'}")
        print(f"    Wilcoxon ML vs Dijkstra:  p={p_ml_dijk:.6f} {'***' if p_ml_dijk < 0.001 else '**' if p_ml_dijk < 0.01 else '*' if p_ml_dijk < 0.05 else 'ns'}")
        print(f"    Cohen's d (ML vs Trad):   {test_results[scenario]['cohens_d_ml_vs_trad']:.4f}")

    return test_results


# ==============================================================
# NOVA ETAPA: GridSearch de Hiperparâmetros
# ==============================================================
def step_gridsearch(raw_data):
    """Busca de hiperparâmetros para os 3 melhores modelos."""
    print("\n" + "-" * 60)
    print("  ETAPA NOVA: GRIDSEARCH DE HIPERPARÂMETROS")
    print("-" * 60)

    from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
    from sklearn.neural_network import MLPRegressor

    df, X, y = prepare_data(raw_data)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    param_grids = {
        'Random Forest': {
            'model': RandomForestRegressor(random_state=42, n_jobs=-1),
            'params': {
                'n_estimators': [50, 100, 200],
                'max_depth': [8, 12, None],
                'min_samples_split': [2, 5],
            }
        },
        'Gradient Boosting': {
            'model': GradientBoostingRegressor(random_state=42),
            'params': {
                'n_estimators': [50, 100, 200],
                'max_depth': [3, 5, 7],
                'learning_rate': [0.05, 0.1, 0.2],
            }
        },
        'MLP': {
            'model': MLPRegressor(random_state=42, max_iter=300, early_stopping=True),
            'params': {
                'hidden_layer_sizes': [(64, 32), (128, 64)],
                'learning_rate_init': [0.001, 0.01],
                'alpha': [0.0001, 0.001],
            }
        }
    }

    gs_results = {}

    # Usar subsample para GridSearch (mais rápido)
    max_gs_samples = 5000
    if len(X_train_s) > max_gs_samples:
        rng = np.random.RandomState(42)
        idx = rng.choice(len(X_train_s), max_gs_samples, replace=False)
        X_gs, y_gs = X_train_s[idx], y_train.iloc[idx] if hasattr(y_train, 'iloc') else y_train[idx]
    else:
        X_gs, y_gs = X_train_s, y_train

    for name, config in param_grids.items():
        print(f"  GridSearch: {name}...", end=" ", flush=True)
        start = time.time()
        gs = GridSearchCV(
            config['model'], config['params'],
            cv=3, scoring='neg_mean_squared_error',
            n_jobs=-1, verbose=0
        )
        gs.fit(X_gs, y_gs)
        elapsed = time.time() - start

        from sklearn.metrics import r2_score, mean_squared_error
        y_pred = gs.best_estimator_.predict(X_test_s)
        r2 = r2_score(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))

        gs_results[name] = {
            'best_params': gs.best_params_,
            'best_score': -gs.best_score_,
            'r2_test': r2,
            'rmse_test': rmse,
            'time': elapsed,
            'cv_results': pd.DataFrame(gs.cv_results_),
        }
        print(f"R²={r2:.4f} | RMSE={rmse:.4f} | Best: {gs.best_params_} ({elapsed:.1f}s)")

    return gs_results


# ==============================================================
# NOVA ETAPA: Curvas de Aprendizado
# ==============================================================
def step_learning_curves(raw_data):
    """Gera curvas de aprendizado para cada modelo."""
    print("\n" + "-" * 60)
    print("  ETAPA NOVA: CURVAS DE APRENDIZADO")
    print("-" * 60)

    df, X, y = prepare_data(raw_data)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    models = create_models()
    lc_results = {}

    train_sizes_frac = [0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0]

    for model_opt in models:
        print(f"  Curva: {model_opt.name}...", end=" ", flush=True)
        try:
            lc_result = learning_curve(
                model_opt.model, X_scaled, y,
                train_sizes=train_sizes_frac,
                cv=3, scoring='neg_mean_squared_error',
                n_jobs=-1, random_state=42
            )
            train_sizes = lc_result[0]
            train_scores = lc_result[1]
            test_scores = lc_result[2]
            lc_results[model_opt.name] = {
                'train_sizes': train_sizes,
                'train_rmse': np.sqrt(-train_scores),
                'test_rmse': np.sqrt(-test_scores),
            }
            print(f"OK ({len(train_sizes)} pontos)")
        except Exception as e:
            print(f"ERRO: {e}")

    return lc_results


# ==============================================================
# NOVA ETAPA: Análise por Modelo × Cenário
# ==============================================================
def step_all_models_scenarios(sim: NetworkSimulator, results: dict, num_tests: int = 100):
    """Avalia TODOS os modelos em TODOS os cenários."""
    print("\n" + "-" * 60)
    print("  ETAPA NOVA: TODOS OS MODELOS × TODOS OS CENÁRIOS")
    print("-" * 60)

    scenarios = ["low", "medium", "high"]
    nodes = list(sim.graph.nodes())
    all_results = {}

    for model_name, model_obj in results['models'].items():
        all_results[model_name] = {}
        for scenario in scenarios:
            lats = []
            for _ in range(num_tests):
                sim.set_load_scenario(scenario)
                src = sim.rng.choice(nodes)
                dst = sim.rng.choice([n for n in nodes if n != src])

                all_paths = sim.get_all_simple_paths(src, dst, max_length=6)
                if all_paths:
                    pf = [sim.get_path_features(p) for p in all_paths]
                    valid = [(i, f) for i, f in enumerate(pf) if f.get('valid', False)]
                    if valid:
                        idxs, feats = zip(*valid)
                        best_idx, _ = select_best_path(model_obj, list(feats))
                        path = all_paths[idxs[best_idx]]
                    else:
                        path = sim.shortest_path_hops(src, dst)
                else:
                    path = sim.shortest_path_hops(src, dst)

                res = sim.simulate_flow(src, dst, path)
                lats.append(res.total_latency)

            all_results[model_name][scenario] = {
                'mean': np.mean(lats), 'std': np.std(lats),
                'median': np.median(lats)
            }

        print(f"  {model_name:<25} → "
              f"Low: {all_results[model_name]['low']['mean']:.2f} | "
              f"Med: {all_results[model_name]['medium']['mean']:.2f} | "
              f"High: {all_results[model_name]['high']['mean']:.2f} ms")

    return all_results


# ==============================================================
# NOVA ETAPA: Topologias Múltiplas
# ==============================================================
def step_multi_topology(raw_data_16):
    """Testa com topologias de 16, 32 e 64 nós."""
    print("\n" + "-" * 60)
    print("  ETAPA NOVA: TOPOLOGIAS MÚLTIPLAS (16, 32, 64 NÓS)")
    print("-" * 60)

    from sklearn.metrics import r2_score, mean_squared_error

    topology_results = {}

    for n_nodes in [16, 32, 64]:
        print(f"\n  Topologia: {n_nodes} nós")
        sim = NetworkSimulator(num_nodes=n_nodes, seed=42)
        info = sim.get_topology_info()
        print(f"    Arestas: {info['num_edges']} | Grau médio: {info['avg_degree']:.2f} | "
              f"Diâmetro: {info['diameter']}")

        if n_nodes == 16:
            plot_topology(sim.graph, os.path.join(OUTPUT_DIR, f'topo_{n_nodes}_nodes.png'))

        # Coletar dados
        samples = min(2000, 1000 * (n_nodes // 16))
        raw = sim.collect_training_data(num_samples=samples)
        df, X, y = prepare_data(raw)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_train)
        X_te = scaler.transform(X_test)

        models = create_models()
        topo_models = {}

        for m in models:
            m.train(X_train, y_train)
            ev = m.evaluate(X_test, y_test)
            topo_models[m.name] = {'r2': ev['r2'], 'rmse': ev['rmse']}

        topology_results[n_nodes] = {
            'info': info,
            'samples': len(raw),
            'models': topo_models
        }

        # Imprimir top 3
        sorted_m = sorted(topo_models.items(), key=lambda x: x[1]['rmse'])
        for name, vals in sorted_m[:3]:
            print(f"    {name:<25} R²={vals['r2']:.4f} RMSE={vals['rmse']:.4f}")

    return topology_results


# ==============================================================
# NOVA ETAPA: Tempo End-to-End
# ==============================================================
def step_end_to_end_timing(sim: NetworkSimulator, results: dict, num_tests: int = 200):
    """Mede tempo total de decisão: enumerar caminhos + predição ML vs Dijkstra."""
    print("\n" + "-" * 60)
    print("  ETAPA NOVA: TEMPO DE DECISÃO END-TO-END")
    print("-" * 60)

    eval_df = pd.DataFrame(results['evaluation'])
    best_name = eval_df.loc[eval_df['rmse'].idxmin(), 'model']
    best_model = results['models'][best_name]
    nodes = list(sim.graph.nodes())

    dijkstra_times = []
    hop_times = []
    ml_times = []

    sim.set_load_scenario("high")

    for _ in range(num_tests):
        src = sim.rng.choice(nodes)
        dst = sim.rng.choice([n for n in nodes if n != src])

        # Hop count timing
        t0 = time.perf_counter()
        _ = sim.shortest_path_hops(src, dst)
        hop_times.append((time.perf_counter() - t0) * 1000)

        # Dijkstra timing
        t0 = time.perf_counter()
        _ = sim.shortest_path_latency(src, dst)
        dijkstra_times.append((time.perf_counter() - t0) * 1000)

        # ML timing (enumerate + predict)
        t0 = time.perf_counter()
        paths = sim.get_all_simple_paths(src, dst, max_length=6)
        if paths:
            pf = [sim.get_path_features(p) for p in paths]
            valid = [f for f in pf if f.get('valid', False)]
            if valid:
                select_best_path(best_model, valid)
        ml_times.append((time.perf_counter() - t0) * 1000)

    timing_results = {
        'hop_count': {'mean': np.mean(hop_times), 'std': np.std(hop_times), 'data': hop_times},
        'dijkstra': {'mean': np.mean(dijkstra_times), 'std': np.std(dijkstra_times), 'data': dijkstra_times},
        'ml': {'mean': np.mean(ml_times), 'std': np.std(ml_times), 'data': ml_times},
    }

    print(f"  Hop Count:  {np.mean(hop_times):.4f} ± {np.std(hop_times):.4f} ms")
    print(f"  Dijkstra:   {np.mean(dijkstra_times):.4f} ± {np.std(dijkstra_times):.4f} ms")
    print(f"  ML (total): {np.mean(ml_times):.4f} ± {np.std(ml_times):.4f} ms")

    return timing_results


# ==============================================================
# NOVA ETAPA: Comparação Tríplice (Hop Count vs Dijkstra vs ML)
# ==============================================================
def step_dijkstra_comparison(sim: NetworkSimulator, results: dict, num_tests: int = 200):
    """Comparação completa: Hop Count vs Dijkstra Ponderado vs ML."""
    print("\n" + "-" * 60)
    print("  ETAPA NOVA: COMPARAÇÃO TRÍPLICE (HOP vs DIJKSTRA vs ML)")
    print("-" * 60)

    eval_df = pd.DataFrame(results['evaluation'])
    best_name = eval_df.loc[eval_df['rmse'].idxmin(), 'model']
    best_model = results['models'][best_name]
    nodes = list(sim.graph.nodes())
    scenarios = ["low", "medium", "high"]
    triple_results = {}

    for scenario in scenarios:
        hop_lats, dijk_lats, ml_lats = [], [], []
        hop_loss, dijk_loss, ml_loss = [], [], []
        hop_tp, dijk_tp, ml_tp = [], [], []

        for _ in range(num_tests):
            sim.set_load_scenario(scenario)
            src = sim.rng.choice(nodes)
            dst = sim.rng.choice([n for n in nodes if n != src])

            # Hop count
            p1 = sim.shortest_path_hops(src, dst)
            r1 = sim.simulate_flow(src, dst, p1)
            hop_lats.append(r1.total_latency)
            hop_loss.append(r1.packet_loss * 100)
            hop_tp.append(r1.throughput)

            # Dijkstra ponderado
            p2 = sim.shortest_path_latency(src, dst)
            r2 = sim.simulate_flow(src, dst, p2)
            dijk_lats.append(r2.total_latency)
            dijk_loss.append(r2.packet_loss * 100)
            dijk_tp.append(r2.throughput)

            # ML
            all_paths = sim.get_all_simple_paths(src, dst, max_length=6)
            if all_paths:
                pf = [sim.get_path_features(p) for p in all_paths]
                valid = [(i, f) for i, f in enumerate(pf) if f.get('valid', False)]
                if valid:
                    idxs, feats = zip(*valid)
                    bi, _ = select_best_path(best_model, list(feats))
                    p3 = all_paths[idxs[bi]]
                else:
                    p3 = p1
            else:
                p3 = p1

            r3 = sim.simulate_flow(src, dst, p3)
            ml_lats.append(r3.total_latency)
            ml_loss.append(r3.packet_loss * 100)
            ml_tp.append(r3.throughput)

        triple_results[scenario] = {
            'hop_count': {
                'avg_latency': np.mean(hop_lats), 'std_latency': np.std(hop_lats),
                'avg_loss': np.mean(hop_loss), 'avg_throughput': np.mean(hop_tp)
            },
            'dijkstra': {
                'avg_latency': np.mean(dijk_lats), 'std_latency': np.std(dijk_lats),
                'avg_loss': np.mean(dijk_loss), 'avg_throughput': np.mean(dijk_tp)
            },
            'ml': {
                'avg_latency': np.mean(ml_lats), 'std_latency': np.std(ml_lats),
                'avg_loss': np.mean(ml_loss), 'avg_throughput': np.mean(ml_tp)
            }
        }

        print(f"\n  {scenario.upper()}")
        print(f"    Hop Count: {np.mean(hop_lats):.2f}±{np.std(hop_lats):.2f} ms | "
              f"Perda: {np.mean(hop_loss):.2f}%")
        print(f"    Dijkstra:  {np.mean(dijk_lats):.2f}±{np.std(dijk_lats):.2f} ms | "
              f"Perda: {np.mean(dijk_loss):.2f}%")
        print(f"    ML:        {np.mean(ml_lats):.2f}±{np.std(ml_lats):.2f} ms | "
              f"Perda: {np.mean(ml_loss):.2f}%")

    return triple_results


# ==============================================================
# MAIN
# ==============================================================
def main():
    print_header()

    # --- Etapas originais ---
    sim = NetworkSimulator(num_nodes=16, seed=42)
    topo_info = step1_topology(sim)
    raw_data = step2_collect_data(sim, num_samples=3000)
    results = step3_train_compare(raw_data)

    # --- NOVAS ETAPAS ---
    df = pd.DataFrame(raw_data)

    # Correlação e distribuições
    print("\n" + "-" * 60)
    print("  ETAPA NOVA: ANÁLISE EXPLORATÓRIA DO DATASET")
    print("-" * 60)
    plot_correlation_matrix(df)
    plot_dataset_distributions(df)
    plot_dataset_boxplots_by_scenario(df)

    # Testes estatísticos
    stat_results = step_statistical_tests(sim, results, num_trials=200)
    plot_statistical_tests(stat_results)

    # GridSearch
    gs_results = step_gridsearch(raw_data)
    plot_gridsearch_results(gs_results)

    # Curvas de aprendizado
    lc_results = step_learning_curves(raw_data)
    plot_learning_curves(lc_results)

    # Comparação tríplice (Hop vs Dijkstra vs ML)
    triple_results = step_dijkstra_comparison(sim, results, num_tests=200)
    plot_dijkstra_comparison(triple_results)

    # Todos os modelos × cenários
    all_ms_results = step_all_models_scenarios(sim, results, num_tests=100)
    plot_all_models_scenarios(all_ms_results)

    # Topologias múltiplas
    topo_results = step_multi_topology(raw_data)
    plot_multi_topology_comparison(topo_results)

    # Tempo end-to-end
    timing_results = step_end_to_end_timing(sim, results, num_tests=200)
    plot_end_to_end_times(timing_results)

    # Gráficos originais
    print("\n" + "-" * 60)
    print("  GERANDO GRÁFICOS ORIGINAIS ATUALIZADOS")
    print("-" * 60)

    # Cenário original (para compatibilidade)
    from run_experiments import step4_scenario_evaluation, step5_generate_evidence
    scenario_results = step4_scenario_evaluation(sim, results)
    step5_generate_evidence(results, scenario_results)

    # Exportar CSVs ampliados
    export_all_csv_v2(results, stat_results, gs_results,
                      triple_results, topo_results, timing_results)

    # Resumo final
    print("\n" + "=" * 72)
    print("  EXPERIMENTO AMPLIADO CONCLUÍDO COM SUCESSO!")
    print("=" * 72)

    evidencias_dir = OUTPUT_DIR
    if os.path.exists(evidencias_dir):
        files = sorted(os.listdir(evidencias_dir))
        total_size = sum(os.path.getsize(os.path.join(evidencias_dir, f)) for f in files)
        print(f"\n  Total de arquivos: {len(files)} ({total_size/1024:.0f} KB)")
        for f in files:
            size = os.path.getsize(os.path.join(evidencias_dir, f))
            print(f"    {f} ({size/1024:.1f} KB)")

    print()


if __name__ == '__main__':
    main()
