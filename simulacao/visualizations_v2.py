"""
Módulo de Visualização V2 - Gráficos Ampliados para TCC

Novos gráficos:
- Matriz de correlação
- Distribuições do dataset
- Curvas de aprendizado
- Testes estatísticos
- Todos os modelos × cenários
- Comparação multitopologia
- GridSearch
- Comparação tríplice (Hop vs Dijkstra vs ML)
- Tempo end-to-end

Autor: Wallace Salvador Ferreira da Silva
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import os
from typing import Dict, Optional

plt.rcParams.update({
    'font.size': 11,
    'font.family': 'serif',
    'axes.titlesize': 13,
    'axes.labelsize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 9,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'axes.grid': True,
    'grid.alpha': 0.3,
})

COLORS = ['#2196F3', '#4CAF50', '#FF9800', '#E91E63', '#9C27B0', '#00BCD4', '#795548']
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'evidencias')


def ensure_output_dir():
    os.makedirs(OUTPUT_DIR, exist_ok=True)


# ==============================================================
# 1. MATRIZ DE CORRELAÇÃO
# ==============================================================
def plot_correlation_matrix(df: pd.DataFrame, filepath: Optional[str] = None):
    """Gera heatmap de correlação entre features e target."""
    ensure_output_dir()

    feature_cols = [
        'hops', 'avg_latency', 'max_latency', 'total_loss_prob',
        'max_loss', 'min_bandwidth', 'avg_bandwidth', 'total_jitter',
        'avg_load', 'max_load', 'real_latency'
    ]
    available = [c for c in feature_cols if c in df.columns]
    corr = df[available].corr()

    fig, ax = plt.subplots(figsize=(12, 10))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r',
                center=0, vmin=-1, vmax=1, square=True, ax=ax,
                linewidths=0.5, cbar_kws={'label': 'Correlação de Pearson'})
    ax.set_title('Matriz de Correlação das Features e Variável-Alvo',
                 fontweight='bold', fontsize=14, pad=20)
    plt.tight_layout()

    path = filepath or os.path.join(OUTPUT_DIR, '10_correlacao_features.png')
    fig.savefig(path)
    plt.close(fig)
    print(f"  [OK] Matriz de correlação: {os.path.basename(path)}")


# ==============================================================
# 2. DISTRIBUIÇÕES DO DATASET
# ==============================================================
def plot_dataset_distributions(df: pd.DataFrame, filepath: Optional[str] = None):
    """Histogramas das principais features."""
    ensure_output_dir()

    features = ['real_latency', 'avg_latency', 'avg_load', 'hops',
                'total_loss_prob', 'min_bandwidth', 'total_jitter', 'max_load']
    available = [f for f in features if f in df.columns]

    n = len(available)
    cols = 4
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(16, 4 * rows))
    axes_flat = axes.flatten()

    for idx, feat in enumerate(available):
        ax = axes_flat[idx]
        ax.hist(df[feat], bins=50, color=COLORS[idx % len(COLORS)],
                alpha=0.7, edgecolor='white')
        ax.axvline(df[feat].mean(), color='red', linestyle='--', linewidth=1.5,
                   label=f'Média: {df[feat].mean():.2f}')
        ax.axvline(df[feat].median(), color='green', linestyle=':', linewidth=1.5,
                   label=f'Mediana: {df[feat].median():.2f}')
        ax.set_title(feat, fontweight='bold')
        ax.legend(fontsize=7)

    for idx in range(n, len(axes_flat)):
        axes_flat[idx].set_visible(False)

    fig.suptitle('Distribuição das Features do Dataset', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()

    path = filepath or os.path.join(OUTPUT_DIR, '11_distribuicoes_features.png')
    fig.savefig(path)
    plt.close(fig)
    print(f"  [OK] Distribuições: {os.path.basename(path)}")


def plot_dataset_boxplots_by_scenario(df: pd.DataFrame, filepath: Optional[str] = None):
    """Box plots das métricas por cenário de carga."""
    ensure_output_dir()

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    metrics = ['real_latency', 'total_loss_prob', 'avg_load']
    titles = ['Latência Real (ms)', 'Prob. Perda Total', 'Carga Média']

    for idx, (metric, title) in enumerate(zip(metrics, titles)):
        if metric not in df.columns:
            continue
        ax = axes[idx]
        data_by_scenario = [df[df['scenario'] == s][metric].values
                            for s in ['low', 'medium', 'high', 'spike']]
        bp = ax.boxplot(data_by_scenario,
                        labels=['Low', 'Medium', 'High', 'Spike'],
                        patch_artist=True, notch=True)
        for patch, color in zip(bp['boxes'], COLORS):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        ax.set_title(title, fontweight='bold')
        ax.set_xlabel('Cenário de Carga')

    fig.suptitle('Distribuição das Métricas por Cenário de Carga',
                 fontsize=14, fontweight='bold', y=1.04)
    plt.tight_layout()

    path = filepath or os.path.join(OUTPUT_DIR, '12_boxplots_cenarios.png')
    fig.savefig(path)
    plt.close(fig)
    print(f"  [OK] Boxplots por cenário: {os.path.basename(path)}")


# ==============================================================
# 3. CURVAS DE APRENDIZADO
# ==============================================================
def plot_learning_curves(lc_results: Dict, filepath: Optional[str] = None):
    """Curvas de aprendizado para cada modelo."""
    ensure_output_dir()

    n = len(lc_results)
    cols = 3
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(16, 5 * rows))
    axes_flat = axes.flatten()

    for idx, (name, data) in enumerate(lc_results.items()):
        ax = axes_flat[idx]
        sizes = data['train_sizes']
        train_mean = data['train_rmse'].mean(axis=1)
        train_std = data['train_rmse'].std(axis=1)
        test_mean = data['test_rmse'].mean(axis=1)
        test_std = data['test_rmse'].std(axis=1)

        ax.fill_between(sizes, train_mean - train_std, train_mean + train_std,
                        alpha=0.1, color='blue')
        ax.fill_between(sizes, test_mean - test_std, test_mean + test_std,
                        alpha=0.1, color='orange')
        ax.plot(sizes, train_mean, 'o-', color='blue', label='Treino', markersize=4)
        ax.plot(sizes, test_mean, 'o-', color='orange', label='Validação', markersize=4)

        ax.set_xlabel('Tamanho do Conjunto de Treino')
        ax.set_ylabel('RMSE (ms)')
        ax.set_title(name, fontweight='bold', fontsize=10)
        ax.legend(fontsize=8)

    for idx in range(n, len(axes_flat)):
        axes_flat[idx].set_visible(False)

    fig.suptitle('Curvas de Aprendizado (RMSE vs. Tamanho do Dataset)',
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()

    path = filepath or os.path.join(OUTPUT_DIR, '13_curvas_aprendizado.png')
    fig.savefig(path)
    plt.close(fig)
    print(f"  [OK] Curvas de aprendizado: {os.path.basename(path)}")


# ==============================================================
# 4. TESTES ESTATÍSTICOS
# ==============================================================
def plot_statistical_tests(stat_results: Dict, filepath: Optional[str] = None):
    """Visualiza testes estatísticos."""
    ensure_output_dir()

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    scenarios = list(stat_results.keys())

    for idx, scenario in enumerate(scenarios):
        ax = axes[idx]
        data = stat_results[scenario]

        # Box plots das distribuições
        bdata = [data['traditional']['data'], data['dijkstra']['data'], data['ml']['data']]
        bp = ax.boxplot(bdata, labels=['Hop Count', 'Dijkstra', 'ML'],
                        patch_artist=True, notch=True, widths=0.6)
        colors_box = ['#FF5722', '#FF9800', '#2196F3']
        for patch, c in zip(bp['boxes'], colors_box):
            patch.set_facecolor(c)
            patch.set_alpha(0.7)

        # Anotações de p-valor
        p_ml_trad = data['wilcoxon_ml_vs_trad']['p_value']
        p_ml_dijk = data['wilcoxon_ml_vs_dijk']['p_value']
        cd = data['cohens_d_ml_vs_trad']

        sig_ml_trad = '***' if p_ml_trad < 0.001 else '**' if p_ml_trad < 0.01 else '*' if p_ml_trad < 0.05 else 'n.s.'
        sig_ml_dijk = '***' if p_ml_dijk < 0.001 else '**' if p_ml_dijk < 0.01 else '*' if p_ml_dijk < 0.05 else 'n.s.'

        ylim = ax.get_ylim()
        y_top = ylim[1]
        ax.annotate(f'ML vs Hop: p={p_ml_trad:.4f} {sig_ml_trad}',
                    xy=(0.5, 0.95), xycoords='axes fraction',
                    fontsize=8, ha='center', fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', alpha=0.8))
        ax.annotate(f'ML vs Dijk: p={p_ml_dijk:.4f} {sig_ml_dijk}\nCohen d={cd:.3f}',
                    xy=(0.5, 0.82), xycoords='axes fraction',
                    fontsize=8, ha='center',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='lightcyan', alpha=0.8))

        ax.set_title(f'Cenário: {scenario.upper()}', fontweight='bold')
        ax.set_ylabel('Latência (ms)')

    fig.suptitle('Testes Estatísticos de Significância (Wilcoxon Pareado)',
                 fontsize=14, fontweight='bold', y=1.04)
    plt.tight_layout()

    path = filepath or os.path.join(OUTPUT_DIR, '14_testes_estatisticos.png')
    fig.savefig(path)
    plt.close(fig)
    print(f"  [OK] Testes estatísticos: {os.path.basename(path)}")


# ==============================================================
# 5. TODOS OS MODELOS × CENÁRIOS
# ==============================================================
def plot_all_models_scenarios(all_results: Dict, filepath: Optional[str] = None):
    """Heatmap: latência média de cada modelo em cada cenário."""
    ensure_output_dir()

    models = list(all_results.keys())
    scenarios = ['low', 'medium', 'high']

    data = np.zeros((len(models), len(scenarios)))
    for i, model in enumerate(models):
        for j, scenario in enumerate(scenarios):
            data[i][j] = all_results[model][scenario]['mean']

    fig, ax = plt.subplots(figsize=(10, 7))
    sns.heatmap(data, annot=True, fmt='.1f', cmap='YlOrRd',
                xticklabels=[s.capitalize() for s in scenarios],
                yticklabels=models, ax=ax,
                cbar_kws={'label': 'Latência Média (ms)'},
                linewidths=0.5)
    ax.set_title('Latência Média: Todos os Modelos × Cenários de Carga',
                 fontweight='bold', fontsize=13, pad=15)
    plt.tight_layout()

    path = filepath or os.path.join(OUTPUT_DIR, '15_modelos_x_cenarios.png')
    fig.savefig(path)
    plt.close(fig)
    print(f"  [OK] Modelos × Cenários: {os.path.basename(path)}")


# ==============================================================
# 6. MULTITOPOLOGIA
# ==============================================================
def plot_multi_topology_comparison(topo_results: Dict, filepath: Optional[str] = None):
    """Compara R² e RMSE dos modelos em diferentes topologias."""
    ensure_output_dir()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    topologies = sorted(topo_results.keys())

    # Selecionar top modelos
    top_models = ['Random Forest', 'Gradient Boosting', 'MLP Neural Network',
                  'Árvore de Decisão', 'Regressão Linear']

    for idx, model_name in enumerate(top_models):
        r2_vals = []
        rmse_vals = []
        for n in topologies:
            if model_name in topo_results[n]['models']:
                r2_vals.append(topo_results[n]['models'][model_name]['r2'])
                rmse_vals.append(topo_results[n]['models'][model_name]['rmse'])
            else:
                r2_vals.append(None)
                rmse_vals.append(None)

        ax1.plot(topologies, r2_vals, 'o-', label=model_name,
                 color=COLORS[idx % len(COLORS)], linewidth=2, markersize=8)
        ax2.plot(topologies, rmse_vals, 's-', label=model_name,
                 color=COLORS[idx % len(COLORS)], linewidth=2, markersize=8)

    ax1.set_xlabel('Número de Nós')
    ax1.set_ylabel('R²')
    ax1.set_title('R² por Topologia', fontweight='bold')
    ax1.legend(fontsize=8)
    ax1.set_xticks(topologies)

    ax2.set_xlabel('Número de Nós')
    ax2.set_ylabel('RMSE (ms)')
    ax2.set_title('RMSE por Topologia', fontweight='bold')
    ax2.legend(fontsize=8)
    ax2.set_xticks(topologies)

    fig.suptitle('Desempenho dos Modelos em Diferentes Topologias',
                 fontsize=14, fontweight='bold', y=1.04)
    plt.tight_layout()

    path = filepath or os.path.join(OUTPUT_DIR, '16_multitopologia.png')
    fig.savefig(path)
    plt.close(fig)
    print(f"  [OK] Multitopologia: {os.path.basename(path)}")


# ==============================================================
# 7. GRIDSEARCH
# ==============================================================
def plot_gridsearch_results(gs_results: Dict, filepath: Optional[str] = None):
    """Resultados do GridSearch."""
    ensure_output_dir()

    fig, axes = plt.subplots(1, len(gs_results), figsize=(6 * len(gs_results), 5))
    if len(gs_results) == 1:
        axes = [axes]

    for idx, (name, data) in enumerate(gs_results.items()):
        ax = axes[idx]
        cv_df = data['cv_results']
        # Score (negativo MSE) → RMSE
        mean_rmse = np.sqrt(-cv_df['mean_test_score'].values)
        ranks = cv_df['rank_test_score'].values

        # Plot top 15
        sorted_idx = np.argsort(mean_rmse)[:15]
        y_pos = range(len(sorted_idx))

        bars = ax.barh(y_pos, mean_rmse[sorted_idx],
                       color=COLORS[idx % len(COLORS)], alpha=0.8, edgecolor='white')
        
        # Destacar melhor
        bars[0].set_edgecolor('black')
        bars[0].set_linewidth(2)

        ax.set_yticks(y_pos)
        labels = []
        for i in sorted_idx:
            params = cv_df.iloc[i]['params']
            short = ', '.join(f'{k.split("_")[-1]}={v}' for k, v in
                              (params if isinstance(params, dict) else eval(params)).items())
            labels.append(short[:40])
        ax.set_yticklabels(labels, fontsize=7)
        ax.set_xlabel('RMSE (ms)')
        ax.set_title(f'{name}\nMelhor: RMSE={data["rmse_test"]:.4f}',
                     fontweight='bold', fontsize=10)
        ax.invert_yaxis()

    fig.suptitle('GridSearch: Top 15 Configurações por Modelo',
                 fontsize=14, fontweight='bold', y=1.04)
    plt.tight_layout()

    path = filepath or os.path.join(OUTPUT_DIR, '17_gridsearch.png')
    fig.savefig(path)
    plt.close(fig)
    print(f"  [OK] GridSearch: {os.path.basename(path)}")


# ==============================================================
# 8. COMPARAÇÃO TRÍPLICE
# ==============================================================
def plot_dijkstra_comparison(triple_results: Dict, filepath: Optional[str] = None):
    """Gráfico de barras agrupadas: Hop vs Dijkstra vs ML."""
    ensure_output_dir()

    scenarios = list(triple_results.keys())
    metrics = {
        'avg_latency': ('Latência Média (ms)', False),
        'avg_loss': ('Perda de Pacotes (%)', False),
        'avg_throughput': ('Throughput Médio (Mbps)', True),
    }

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    for idx, (metric, (label, higher_better)) in enumerate(metrics.items()):
        ax = axes[idx]
        hop_vals = [triple_results[s]['hop_count'][metric] for s in scenarios]
        dijk_vals = [triple_results[s]['dijkstra'][metric] for s in scenarios]
        ml_vals = [triple_results[s]['ml'][metric] for s in scenarios]

        x = np.arange(len(scenarios))
        width = 0.25

        bars1 = ax.bar(x - width, hop_vals, width, label='Hop Count',
                       color='#FF5722', alpha=0.85)
        bars2 = ax.bar(x, dijk_vals, width, label='Dijkstra',
                       color='#FF9800', alpha=0.85)
        bars3 = ax.bar(x + width, ml_vals, width, label='ML',
                       color='#2196F3', alpha=0.85)

        ax.set_xlabel('Cenário de Carga')
        ax.set_ylabel(label)
        ax.set_title(label, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels([s.capitalize() for s in scenarios])
        ax.legend(fontsize=8)

        for bars in [bars1, bars2, bars3]:
            for bar in bars:
                ax.text(bar.get_x() + bar.get_width() / 2., bar.get_height(),
                        f'{bar.get_height():.1f}', ha='center', va='bottom', fontsize=7)

    fig.suptitle('Comparação Tríplice: Hop Count vs. Dijkstra vs. ML',
                 fontsize=14, fontweight='bold', y=1.04)
    plt.tight_layout()

    path = filepath or os.path.join(OUTPUT_DIR, '18_comparacao_triplice.png')
    fig.savefig(path)
    plt.close(fig)
    print(f"  [OK] Comparação tríplice: {os.path.basename(path)}")


# ==============================================================
# 9. TEMPO END-TO-END
# ==============================================================
def plot_end_to_end_times(timing_results: Dict, filepath: Optional[str] = None):
    """Gráfico de tempo de decisão end-to-end."""
    ensure_output_dir()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    methods = ['hop_count', 'dijkstra', 'ml']
    labels = ['Hop Count', 'Dijkstra', 'ML (enumerar + predição)']
    means = [timing_results[m]['mean'] for m in methods]
    stds = [timing_results[m]['std'] for m in methods]
    colors = ['#FF5722', '#FF9800', '#2196F3']

    # Bar chart
    bars = ax1.bar(labels, means, yerr=stds, capsize=5,
                   color=colors, alpha=0.85, edgecolor='white')
    ax1.set_ylabel('Tempo (ms)')
    ax1.set_title('Tempo Médio de Decisão End-to-End', fontweight='bold')
    for bar, mean in zip(bars, means):
        ax1.text(bar.get_x() + bar.get_width() / 2., bar.get_height() + 0.001,
                 f'{mean:.4f} ms', ha='center', va='bottom', fontsize=9, fontweight='bold')

    # Violin plot
    data = [timing_results[m]['data'] for m in methods]
    parts = ax2.violinplot(data, showmeans=True, showmedians=True)
    for pc, c in zip(parts['bodies'], colors):
        pc.set_facecolor(c)
        pc.set_alpha(0.7)
    ax2.set_xticks([1, 2, 3])
    ax2.set_xticklabels(labels, fontsize=9)
    ax2.set_ylabel('Tempo (ms)')
    ax2.set_title('Distribuição do Tempo de Decisão', fontweight='bold')

    fig.suptitle('Análise de Tempo de Decisão de Roteamento',
                 fontsize=14, fontweight='bold', y=1.04)
    plt.tight_layout()

    path = filepath or os.path.join(OUTPUT_DIR, '19_tempo_end_to_end.png')
    fig.savefig(path)
    plt.close(fig)
    print(f"  [OK] Tempo end-to-end: {os.path.basename(path)}")


# ==============================================================
# EXPORTAR CSVs V2
# ==============================================================
def export_all_csv_v2(results, stat_results, gs_results,
                      triple_results, topo_results, timing_results):
    """Exporta todos os CSVs ampliados."""
    ensure_output_dir()

    # Testes estatísticos
    rows = []
    for scenario, data in stat_results.items():
        rows.append({
            'cenario': scenario,
            'hop_mean_lat': data['traditional']['mean'],
            'dijkstra_mean_lat': data['dijkstra']['mean'],
            'ml_mean_lat': data['ml']['mean'],
            'wilcoxon_p_ml_vs_hop': data['wilcoxon_ml_vs_trad']['p_value'],
            'wilcoxon_p_ml_vs_dijk': data['wilcoxon_ml_vs_dijk']['p_value'],
            'cohens_d_ml_vs_hop': data['cohens_d_ml_vs_trad'],
            'cohens_d_ml_vs_dijk': data['cohens_d_ml_vs_dijk'],
        })
    pd.DataFrame(rows).to_csv(
        os.path.join(OUTPUT_DIR, 'tabela_testes_estatisticos.csv'), index=False)

    # GridSearch
    rows = []
    for name, data in gs_results.items():
        rows.append({
            'modelo': name,
            'rmse_apos_tuning': data['rmse_test'],
            'r2_apos_tuning': data['r2_test'],
            'tempo_busca_s': data['time'],
            'melhores_params': str(data['best_params']),
        })
    pd.DataFrame(rows).to_csv(
        os.path.join(OUTPUT_DIR, 'tabela_gridsearch.csv'), index=False)

    # Comparação tríplice
    rows = []
    for scenario, data in triple_results.items():
        for method in ['hop_count', 'dijkstra', 'ml']:
            row = {'cenario': scenario, 'metodo': method}
            row.update(data[method])
            rows.append(row)
    pd.DataFrame(rows).to_csv(
        os.path.join(OUTPUT_DIR, 'tabela_comparacao_triplice.csv'), index=False)

    # Topologias
    rows = []
    for n_nodes, data in topo_results.items():
        for model, vals in data['models'].items():
            rows.append({
                'topologia_nos': n_nodes,
                'modelo': model,
                'r2': vals['r2'],
                'rmse': vals['rmse'],
            })
    pd.DataFrame(rows).to_csv(
        os.path.join(OUTPUT_DIR, 'tabela_multitopologia.csv'), index=False)

    # Timing
    rows = []
    for method, data in timing_results.items():
        rows.append({
            'metodo': method,
            'media_ms': data['mean'],
            'std_ms': data['std'],
        })
    pd.DataFrame(rows).to_csv(
        os.path.join(OUTPUT_DIR, 'tabela_tempo_decisao.csv'), index=False)

    print(f"  [OK] CSVs ampliados exportados")
