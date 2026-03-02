"""
Módulo de Modelos de Aprendizado de Máquina para Otimização de Rotas

Implementa e compara diferentes algoritmos de ML para predição
de custo de rotas e seleção do melhor caminho.

Autor: Wallace Salvador Ferreira da Silva
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    mean_absolute_percentage_error
)
from typing import List, Dict, Tuple, Optional
import time
import warnings
warnings.filterwarnings('ignore')


# Features utilizadas para treinamento
FEATURE_COLUMNS = [
    'hops', 'avg_latency', 'max_latency', 'total_loss_prob',
    'max_loss', 'min_bandwidth', 'avg_bandwidth', 'total_jitter',
    'avg_load', 'max_load'
]

TARGET_COLUMN = 'real_latency'


class RouteOptimizer:
    """Classe base para otimizadores de rota baseados em ML."""

    def __init__(self, name: str, model):
        self.name = name
        self.model = model
        self.scaler = StandardScaler()
        self.is_trained = False
        self.training_time = 0.0
        self.inference_times = []
        self.cv_scores = None

    def train(self, X_train: np.ndarray, y_train: np.ndarray):
        """Treina o modelo."""
        X_scaled = self.scaler.fit_transform(X_train)
        start = time.time()
        self.model.fit(X_scaled, y_train)
        self.training_time = time.time() - start
        self.is_trained = True

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Prediz custo de rotas."""
        X_scaled = self.scaler.transform(X)
        start = time.time()
        pred = self.model.predict(X_scaled)
        elapsed = time.time() - start
        self.inference_times.append(elapsed)
        return pred

    def predict_single(self, features: Dict) -> float:
        """Prediz custo de uma única rota."""
        X = np.array([[features.get(col, 0) for col in FEATURE_COLUMNS]])
        return self.predict(X)[0]

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict:
        """Avalia desempenho do modelo."""
        y_pred = self.predict(X_test)
        return {
            'model': self.name,
            'mse': mean_squared_error(y_test, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
            'mae': mean_absolute_error(y_test, y_pred),
            'mape': mean_absolute_percentage_error(y_test, y_pred) * 100,
            'r2': r2_score(y_test, y_pred),
            'training_time_s': self.training_time,
            'avg_inference_ms': np.mean(self.inference_times) * 1000 if self.inference_times else 0,
        }

    def cross_validate(self, X: np.ndarray, y: np.ndarray, cv: int = 5) -> Dict:
        """Validação cruzada k-fold."""
        X_scaled = self.scaler.fit_transform(X)
        scores = cross_val_score(self.model, X_scaled, y, cv=cv, scoring='neg_mean_squared_error')
        self.cv_scores = scores
        return {
            'model': self.name,
            'cv_mean_mse': -scores.mean(),
            'cv_std_mse': scores.std(),
            'cv_mean_rmse': np.sqrt(-scores.mean()),
        }


def create_models() -> List[RouteOptimizer]:
    """Cria todos os modelos para comparação."""
    return [
        RouteOptimizer("Regressão Linear", LinearRegression()),
        RouteOptimizer("Ridge Regression", Ridge(alpha=1.0)),
        RouteOptimizer("Árvore de Decisão", DecisionTreeRegressor(
            max_depth=10, min_samples_split=5, random_state=42
        )),
        RouteOptimizer("Random Forest", RandomForestRegressor(
            n_estimators=100, max_depth=12, min_samples_split=5,
            random_state=42, n_jobs=-1
        )),
        RouteOptimizer("Gradient Boosting", GradientBoostingRegressor(
            n_estimators=100, max_depth=5, learning_rate=0.1,
            random_state=42
        )),
        RouteOptimizer("SVR (RBF)", SVR(kernel='rbf', C=10, epsilon=0.1)),
        RouteOptimizer("MLP Neural Network", MLPRegressor(
            hidden_layer_sizes=(64, 32, 16), max_iter=500,
            activation='relu', solver='adam', random_state=42,
            early_stopping=True, validation_fraction=0.1
        )),
    ]


def prepare_data(raw_data: List[Dict]) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Prepara dados para treinamento."""
    df = pd.DataFrame(raw_data)
    X: np.ndarray = np.array(df[FEATURE_COLUMNS].values)
    y: np.ndarray = np.array(df[TARGET_COLUMN].values)
    return df, X, y


def run_model_comparison(raw_data: List[Dict], test_size: float = 0.2) -> Dict:
    """
    Executa comparação completa de todos os modelos.
    Retorna métricas de avaliação, tempos e predições.
    """
    df, X, y = prepare_data(raw_data)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )

    models = create_models()
    results = {
        'evaluation': [],
        'cross_validation': [],
        'predictions': {},
        'models': {},
        'data_info': {
            'total_samples': len(df),
            'train_samples': len(X_train),
            'test_samples': len(X_test),
            'features': FEATURE_COLUMNS,
            'target': TARGET_COLUMN,
            'y_test': y_test,
            'X_test': X_test,
        }
    }

    print(f"\n{'='*70}")
    print(f"  COMPARAÇÃO DE MODELOS DE APRENDIZADO DE MÁQUINA")
    print(f"  Dataset: {len(df)} amostras | Treino: {len(X_train)} | Teste: {len(X_test)}")
    print(f"{'='*70}\n")

    for model in models:
        print(f"  Treinando: {model.name}...", end=" ")

        # Treinamento
        model.train(X_train, y_train)

        # Avaliação
        eval_result = model.evaluate(X_test, y_test)
        results['evaluation'].append(eval_result)

        # Validação cruzada
        cv_result = model.cross_validate(X, y, cv=5)
        results['cross_validation'].append(cv_result)

        # Predições para gráficos
        y_pred = model.predict(X_test)
        results['predictions'][model.name] = y_pred

        # Guardar modelo
        results['models'][model.name] = model

        print(f"R²={eval_result['r2']:.4f} | RMSE={eval_result['rmse']:.4f} | "
              f"Treino={model.training_time:.4f}s")

    print(f"\n{'='*70}")
    return results


def select_best_path(optimizer: RouteOptimizer, paths_features: List[Dict]) -> Tuple[int, float]:
    """
    Seleciona o melhor caminho usando o modelo de ML.
    Retorna (índice do melhor caminho, custo predito).
    """
    if not paths_features:
        return -1, float('inf')

    predictions = []
    for feat in paths_features:
        if feat.get('valid', True):
            cost = optimizer.predict_single(feat)
            predictions.append(cost)
        else:
            predictions.append(float('inf'))

    best_idx = int(np.argmin(predictions))
    return best_idx, predictions[best_idx]
