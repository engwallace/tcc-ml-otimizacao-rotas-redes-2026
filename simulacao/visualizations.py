"""
Módulo de Visualização e Geração de Evidências para TCC

Gera gráficos comparativos, tabelas e exporta resultados
para documentação acadêmica.

Autor: Wallace Salvador Ferreira da Silva
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import numpy as np
import pandas as pd
import networkx as nx
from typing import Dict, List, Optional
import os

# Configuração visual profissional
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


def plot_topology(graph: nx.Graph, filepath: Optional[str] = None):
    """Gera visualização da topologia da rede."""
    ensure_output_dir()
    fig, ax = plt.subplots(1, 1, figsize=(10, 8))

    pos = nx.spring_layout(graph, seed=42, k=2)
    
    # Desenhar arestas com espessura proporcional à bandwidth
    edge_widths = []
    for u, v, data in graph.edges(data=True):
        bw = data['metrics'].bandwidth
        edge_widths.append(0.5 + bw / 5000)

    nx.draw_networkx_edges(graph, pos, width=edge_widths, alpha=0.4, 
                           edge_color='#666666', ax=ax)
    nx.draw_networkx_nodes(graph, pos, node_size=500, node_color='#2196F3',
                           edgecolors='#1565C0', linewidths=2, ax=ax)
    nx.draw_networkx_labels(graph, pos, font_size=9, font_weight='bold',
                            font_color='white', ax=ax)

    ax.set_title('Topologia da Rede Simulada (Malha Parcial)', fontweight='bold')
    ax.axis('off')

    path = filepath or os.path.join(OUTPUT_DIR, '01_topologia_rede.png')
    fig.savefig(path)
    plt.close(fig)
    print(f"  [OK] Topologia salva: {path}")


def plot_model_comparison_bars(results: Dict, filepath: Optional[str] = None):
    """Gráfico de barras comparando métricas dos modelos."""
    ensure_output_dir()

    eval_data = results['evaluation']
    df = pd.DataFrame(eval_data)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    metrics = [
        ('r2', 'R² (Coeficiente de Determinação)', True),
        ('rmse', 'RMSE (Raiz do Erro Quadrático Médio)', False),
        ('mae', 'MAE (Erro Absoluto Médio)', False),
        ('mape', 'MAPE (%) (Erro Percentual Absoluto Médio)', False),
    ]

    for idx, (col, title, higher_better) in enumerate(metrics):
        ax = axes[idx // 2][idx % 2]
        bars = ax.bar(range(len(df)), df[col], color=COLORS[:len(df)], 
                      edgecolor='white', linewidth=0.5)
        ax.set_title(title, fontweight='bold')
        ax.set_xticks(range(len(df)))
        ax.set_xticklabels(df['model'], rotation=35, ha='right', fontsize=8)

        # Destacar melhor
        best_idx = df[col].idxmax() if higher_better else df[col].idxmin()
        bars[best_idx].set_edgecolor('#000000')
        bars[best_idx].set_linewidth(2.5)

        for bar, val in zip(bars, df[col]):
            ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + bar.get_height()*0.02,
                    f'{val:.4f}', ha='center', va='bottom', fontsize=8, fontweight='bold')

    fig.suptitle('Comparação de Desempenho dos Modelos de ML', fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()

    path = filepath or os.path.join(OUTPUT_DIR, '02_comparacao_modelos.png')
    fig.savefig(path)
    plt.close(fig)
    print(f"  [OK] Comparação de modelos salva: {path}")


def plot_predictions_scatter(results: Dict, filepath: Optional[str] = None):
    """Scatter plot: valor real vs predito para cada modelo."""
    ensure_output_dir()

    y_test = results['data_info']['y_test']
    predictions = results['predictions']
    n_models = len(predictions)
    cols = 3
    rows = (n_models + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(15, 5 * rows))
    axes_flat = axes.flatten() if n_models > 1 else [axes]

    for idx, (name, y_pred) in enumerate(predictions.items()):
        ax = axes_flat[idx]
        ax.scatter(y_test, y_pred, alpha=0.3, s=10, color=COLORS[idx % len(COLORS)])

        # Linha ideal
        lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
        ax.plot(lims, lims, 'r--', linewidth=1.5, label='Ideal (y=x)')

        r2 = 1 - np.sum((y_test - y_pred)**2) / np.sum((y_test - np.mean(y_test))**2)
        ax.set_title(f'{name}\nR² = {r2:.4f}', fontweight='bold', fontsize=10)
        ax.set_xlabel('Latência Real (ms)')
        ax.set_ylabel('Latência Predita (ms)')
        ax.legend(fontsize=8)

    # Remover eixos vazios
    for idx in range(n_models, len(axes_flat)):
        axes_flat[idx].set_visible(False)

    fig.suptitle('Valor Real vs. Predito por Modelo', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()

    path = filepath or os.path.join(OUTPUT_DIR, '03_real_vs_predito.png')
    fig.savefig(path)
    plt.close(fig)
    print(f"  [OK] Real vs Predito salvo: {path}")


def plot_training_times(results: Dict, filepath: Optional[str] = None):
    """Gráfico de tempos de treinamento e inferência."""
    ensure_output_dir()

    eval_data = results['evaluation']
    df = pd.DataFrame(eval_data)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Tempo de treinamento
    bars1 = ax1.barh(df['model'], df['training_time_s'], color=COLORS[:len(df)], edgecolor='white')
    ax1.set_xlabel('Tempo de Treinamento (s)')
    ax1.set_title('Tempo de Treinamento por Modelo', fontweight='bold')
    for bar, val in zip(bars1, df['training_time_s']):
        ax1.text(bar.get_width() + bar.get_width()*0.03, bar.get_y() + bar.get_height()/2.,
                f'{val:.4f}s', va='center', fontsize=9)

    # Tempo de inferência
    bars2 = ax2.barh(df['model'], df['avg_inference_ms'], color=COLORS[:len(df)], edgecolor='white')
    ax2.set_xlabel('Tempo Médio de Inferência (ms)')
    ax2.set_title('Tempo de Inferência por Modelo', fontweight='bold')
    for bar, val in zip(bars2, df['avg_inference_ms']):
        ax2.text(bar.get_width() + bar.get_width()*0.03, bar.get_y() + bar.get_height()/2.,
                f'{val:.4f}ms', va='center', fontsize=9)

    plt.tight_layout()

    path = filepath or os.path.join(OUTPUT_DIR, '04_tempos_execucao.png')
    fig.savefig(path)
    plt.close(fig)
    print(f"  [OK] Tempos de execução salvos: {path}")


def plot_scenario_comparison(scenario_results: Dict, filepath: Optional[str] = None):
    """Compara desempenho de ML vs Traditional por cenário de carga."""
    ensure_output_dir()

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    scenarios = list(scenario_results.keys())

    metrics_labels = {
        'avg_latency': 'Latência Média (ms)',
        'avg_loss': 'Perda de Pacotes Média (%)',
        'avg_throughput': 'Throughput Médio (Mbps)'
    }

    for idx, (metric, label) in enumerate(metrics_labels.items()):
        ax = axes[idx]
        traditional_vals = [scenario_results[s]['traditional'][metric] for s in scenarios]
        ml_vals = [scenario_results[s]['ml_best'][metric] for s in scenarios]

        x = np.arange(len(scenarios))
        width = 0.35

        bars1 = ax.bar(x - width/2, traditional_vals, width, label='Hop Count (Tradicional)',
                       color='#FF5722', alpha=0.85, edgecolor='white')
        bars2 = ax.bar(x + width/2, ml_vals, width, label='Melhor ML',
                       color='#2196F3', alpha=0.85, edgecolor='white')

        ax.set_xlabel('Cenário de Carga')
        ax.set_ylabel(label)
        ax.set_title(label, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels([s.capitalize() for s in scenarios])
        ax.legend()

        # Valores nas barras
        for bar in bars1:
            ax.text(bar.get_x() + bar.get_width()/2., bar.get_height(),
                    f'{bar.get_height():.2f}', ha='center', va='bottom', fontsize=8)
        for bar in bars2:
            ax.text(bar.get_x() + bar.get_width()/2., bar.get_height(),
                    f'{bar.get_height():.2f}', ha='center', va='bottom', fontsize=8)

    fig.suptitle('Roteamento Tradicional vs. ML por Cenário de Carga',
                 fontsize=14, fontweight='bold', y=1.04)
    plt.tight_layout()

    path = filepath or os.path.join(OUTPUT_DIR, '05_cenarios_carga.png')
    fig.savefig(path)
    plt.close(fig)
    print(f"  [OK] Comparação por cenários salva: {path}")


def plot_improvement_heatmap(scenario_results: Dict, filepath: Optional[str] = None):
    """Heatmap mostrando % de melhoria do ML sobre o tradicional."""
    ensure_output_dir()

    scenarios = list(scenario_results.keys())
    metrics = ['avg_latency', 'avg_loss', 'avg_throughput']
    metric_names = ['Latência', 'Perda de Pacotes', 'Throughput']

    improvement = np.zeros((len(metrics), len(scenarios)))

    for j, scenario in enumerate(scenarios):
        for i, metric in enumerate(metrics):
            trad = scenario_results[scenario]['traditional'][metric]
            ml = scenario_results[scenario]['ml_best'][metric]
            if trad != 0:
                if metric == 'avg_throughput':
                    improvement[i][j] = ((ml - trad) / trad) * 100
                else:
                    improvement[i][j] = ((trad - ml) / trad) * 100

    fig, ax = plt.subplots(figsize=(10, 4))
    im = sns.heatmap(improvement, annot=True, fmt='.1f', cmap='RdYlGn',
                     xticklabels=[s.capitalize() for s in scenarios],
                     yticklabels=metric_names,
                     center=0, ax=ax,
                     cbar_kws={'label': 'Melhoria (%)'})
    ax.set_title('Percentual de Melhoria: ML vs. Roteamento Tradicional',
                 fontweight='bold', fontsize=13) 
    plt.tight_layout()

    path = filepath or os.path.join(OUTPUT_DIR, '06_heatmap_melhoria.png')
    fig.savefig(path)
    plt.close(fig)
    print(f"  [OK] Heatmap de melhoria salvo: {path}")


def plot_cross_validation(results: Dict, filepath: Optional[str] = None):
    """Box plot da validação cruzada."""
    ensure_output_dir()

    fig, ax = plt.subplots(figsize=(12, 6))

    cv_data = []
    labels = []
    for model_obj in results['models'].values():
        if model_obj.cv_scores is not None:
            cv_data.append(-model_obj.cv_scores)  # Negative MSE → MSE
            labels.append(model_obj.name)

    bp = ax.boxplot(cv_data, tick_labels=labels, patch_artist=True, notch=True)
    for patch, color in zip(bp['boxes'], COLORS[:len(cv_data)]):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    ax.set_ylabel('MSE (Erro Quadrático Médio)')
    ax.set_title('Validação Cruzada (5-Fold) - Distribuição do MSE por Modelo',
                 fontweight='bold')
    plt.xticks(rotation=30, ha='right')
    plt.tight_layout()

    path = filepath or os.path.join(OUTPUT_DIR, '07_validacao_cruzada.png')
    fig.savefig(path)
    plt.close(fig)
    print(f"  [OK] Validação cruzada salva: {path}")


def plot_feature_importance(results: Dict, filepath: Optional[str] = None):
    """Importância das features para modelos baseados em árvore."""
    ensure_output_dir()

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    tree_models = ['Random Forest', 'Gradient Boosting']

    for idx, name in enumerate(tree_models):
        if name in results['models']:
            model = results['models'][name]
            importances = model.model.feature_importances_
            features = FEATURE_COLUMNS = [
                'hops', 'avg_latency', 'max_latency', 'total_loss_prob',
                'max_loss', 'min_bandwidth', 'avg_bandwidth', 'total_jitter',
                'avg_load', 'max_load'
            ]
            sorted_idx = np.argsort(importances)

            ax = axes[idx]
            ax.barh(range(len(features)), importances[sorted_idx],
                    color=COLORS[idx + 2], alpha=0.85, edgecolor='white')
            ax.set_yticks(range(len(features)))
            ax.set_yticklabels([features[i] for i in sorted_idx])
            ax.set_xlabel('Importância')
            ax.set_title(f'Importância das Features\n{name}', fontweight='bold')

    plt.tight_layout()

    path = filepath or os.path.join(OUTPUT_DIR, '08_importancia_features.png')
    fig.savefig(path)
    plt.close(fig)
    print(f"  [OK] Importância das features salva: {path}")


def plot_residuals(results: Dict, filepath: Optional[str] = None):
    """Gráfico de resíduos para análise de erro."""
    ensure_output_dir()

    y_test = results['data_info']['y_test']
    predictions = results['predictions']
    n_models = len(predictions)
    cols = 3
    rows = (n_models + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(15, 4.5 * rows))
    axes_flat = axes.flatten()

    for idx, (name, y_pred) in enumerate(predictions.items()):
        ax = axes_flat[idx]
        residuals = y_test - y_pred
        ax.scatter(y_pred, residuals, alpha=0.3, s=8, color=COLORS[idx % len(COLORS)])
        ax.axhline(y=0, color='red', linestyle='--', linewidth=1.5)
        ax.set_xlabel('Valor Predito (ms)')
        ax.set_ylabel('Resíduo (ms)')
        ax.set_title(f'{name}', fontweight='bold', fontsize=10)

    for idx in range(n_models, len(axes_flat)):
        axes_flat[idx].set_visible(False)

    fig.suptitle('Análise de Resíduos por Modelo', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()

    path = filepath or os.path.join(OUTPUT_DIR, '09_residuos.png')
    fig.savefig(path)
    plt.close(fig)
    print(f"  [OK] Análise de resíduos salva: {path}")


def generate_results_table(results: Dict) -> pd.DataFrame:
    """Gera tabela resumo dos resultados."""
    eval_df = pd.DataFrame(results['evaluation'])
    cv_df = pd.DataFrame(results['cross_validation'])
    merged = eval_df.merge(cv_df, on='model')

    cols_order = ['model', 'r2', 'rmse', 'mae', 'mape',
                  'cv_mean_rmse', 'cv_std_mse',
                  'training_time_s', 'avg_inference_ms']

    available = [c for c in cols_order if c in merged.columns]
    return merged[available].sort_values('rmse')


def export_results_csv(results: Dict, scenario_results: Optional[Dict] = None):
    """Exporta resultados em CSV para referência."""
    ensure_output_dir()

    # Tabela de modelos
    table = generate_results_table(results)
    table.to_csv(os.path.join(OUTPUT_DIR, 'tabela_resultados_modelos.csv'), index=False)

    # Cenários
    if scenario_results:
        rows = []
        for scenario, data in scenario_results.items():
            for method in ['traditional', 'ml_best']:
                row = {'cenario': scenario, 'metodo': method}
                row.update(data[method])
                rows.append(row)
        pd.DataFrame(rows).to_csv(
            os.path.join(OUTPUT_DIR, 'tabela_cenarios.csv'), index=False
        )

    print(f"  [OK] CSVs exportados para: {OUTPUT_DIR}")
