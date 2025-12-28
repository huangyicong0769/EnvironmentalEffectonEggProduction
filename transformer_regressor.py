"""Transformer-based regressor wrapper using PyTorch.

Provides a lightweight `TransformerRegressor` with `fit`/`predict` API.

Example:
    from transformer_regressor import TransformerRegressor
    model = TransformerRegressor(input_dim=X.shape[1])
    model.fit(X.values, y.values, epochs=50)
    preds = model.predict(X.values)
"""
from __future__ import annotations

import math
from typing import Optional
import os

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import argparse
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import cross_val_score, KFold
from sklearn.metrics import mean_squared_error, r2_score
from cov import load_data
from sklearn.base import BaseEstimator, RegressorMixin

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import TensorDataset, DataLoader
except Exception as e:
    raise ImportError("PyTorch is required for transformer_regressor.py. Install with `pip install torch`.") from e


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model % 2 == 1:
            pe[:, 1::2] = torch.cos(position * div_term)[:, : pe[:, 1::2].shape[1]]
        else:
            pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (batch, seq_len, d_model)
        seq_len = x.size(1)
        x = x + self.pe[:, :seq_len]
        return x


class _TransformerModel(nn.Module):
    def __init__(self, input_dim: int, d_model: int = 64, nhead: int = 4,
                 num_layers: int = 2, dim_feedforward: int = 128, dropout: float = 0.1):
        super().__init__()
        # Project each scalar feature value (last dim=1) to a d_model embedding
        self.input_proj = nn.Linear(1, d_model)
        self.pos_enc = PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model // 2 if d_model >= 2 else 1),
            nn.ReLU(),
            nn.Linear(d_model // 2 if d_model >= 2 else 1, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, features) -> treat features as sequence length of 1 repeated? We'll reshape to (batch, seq_len, d_model)
        # For tabular data, treat features as sequence dimension: (batch, seq_len=input_dim, 1) then project.
        # Reshape to (batch, seq_len, 1)
        b = x.size(0)
        seq = x.unsqueeze(-1)  # (batch, input_dim, 1)
        h = self.input_proj(seq)  # linear applies last dim -> (batch, input_dim, d_model)
        h = self.pos_enc(h)
        h = self.transformer(h)  # (batch, input_dim, d_model)
        # Pool across sequence dimension
        h = h.mean(dim=1)
        out = self.head(h)
        return out.squeeze(-1)


class TransformerRegressor(BaseEstimator, RegressorMixin):
    """Sklearn-like wrapper around a small PyTorch Transformer for regression.

    Inputs can be numpy arrays or pandas objects. Predict returns numpy 1d array.
    """

    def __init__(self,
                 input_dim: int,
                 d_model: int = 128,
                 nhead: int = 4,
                 num_layers: int = 2,
                 dim_feedforward: int = 128,
                 dropout: float = 0.0,
                 lr: float = 0.001,
                 batch_size: int = 16,
                 epochs: int = 50,
                 device: Optional[str] = None,
                 verbose: bool = False):
        self.input_dim = int(input_dim)
        self.d_model = int(d_model)
        self.nhead = int(nhead)
        self.num_layers = int(num_layers)
        self.dim_feedforward = int(dim_feedforward)
        self.dropout = float(dropout)
        self.lr = float(lr)
        self.batch_size = int(batch_size)
        self.epochs = int(epochs)
        self.verbose = bool(verbose)
        # Normalize device argument: accept None, 'cpu', 'cuda', 'cuda:0', or numeric index like '0'
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            # handle integer index (int type or numeric string)
            try:
                if isinstance(device, int) or (isinstance(device, str) and device.isdigit()):
                    idx = int(device)
                    if torch.cuda.is_available() and idx >= 0 and idx < torch.cuda.device_count():
                        self.device = f"cuda:{idx}"
                    else:
                        # CUDA not available or index out of range -> fallback to CPU
                        self.device = "cpu"
                else:
                    # string like 'cuda', 'cuda:0', 'cpu'
                    d = str(device)
                    if d == 'cuda' and torch.cuda.is_available():
                        self.device = 'cuda'
                    elif d.startswith('cuda:'):
                        try:
                            idx = int(d.split(':', 1)[1])
                            if torch.cuda.is_available() and idx >= 0 and idx < torch.cuda.device_count():
                                self.device = d
                            else:
                                self.device = 'cpu'
                        except Exception:
                            self.device = 'cpu'
                    elif d == 'cpu':
                        self.device = 'cpu'
                    else:
                        # unknown string -> fallback to cpu
                        self.device = 'cpu'
            except Exception:
                self.device = 'cpu'

        self._build_model()

    def _build_model(self):
        self.model = _TransformerModel(self.input_dim, self.d_model, self.nhead,
                                       self.num_layers, self.dim_feedforward, self.dropout)
        self.model.to(self.device)
        self.criterion = nn.MSELoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)

    def fit(self, X, y, epochs: Optional[int] = None):
        """Train model. X: (n_samples, n_features), y: (n_samples,)"""
        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.float32).reshape(-1, 1)
        assert X_arr.shape[1] == self.input_dim, "input_dim mismatch"
        epochs = int(epochs) if epochs is not None else self.epochs

        # record training loss history
        self.loss_history = []
        self.train_rmse_history = []
        self.train_r2_history = []
        ds = TensorDataset(torch.from_numpy(X_arr), torch.from_numpy(y_arr))
        loader = DataLoader(ds, batch_size=self.batch_size, shuffle=True)

        self.model.train()
        for ep in range(1, epochs + 1):
            epoch_loss = 0.0
            for xb, yb in loader:
                xb = xb.to(self.device)
                yb = yb.to(self.device)
                self.optimizer.zero_grad()
                out = self.model(xb)
                loss = self.criterion(out.unsqueeze(1), yb)
                loss.backward()
                self.optimizer.step()
                epoch_loss += float(loss.item()) * xb.size(0)
            epoch_loss = epoch_loss / len(ds)
            self.loss_history.append(epoch_loss)

            # compute train metrics each epoch (on full training set)
            try:
                preds = self.predict(X_arr)
                rmse = float(np.sqrt(mean_squared_error(y_arr.ravel(), preds)))
                r2 = float(r2_score(y_arr.ravel(), preds))
            except Exception:
                rmse = float('nan')
                r2 = float('nan')
            self.train_rmse_history.append(rmse)
            self.train_r2_history.append(r2)

            if self.verbose:
                print(f"Epoch {ep}/{epochs}, loss={epoch_loss:.6f}, train_rmse={rmse:.6f}, train_r2={r2:.6f}")
        return self

    def predict(self, X) -> np.ndarray:
        """Predict method: X array-like (n_samples, n_features) -> 1D numpy array."""
        X_arr = np.asarray(X, dtype=np.float32)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)
        assert X_arr.shape[1] == self.input_dim, f"input_dim mismatch: expected {self.input_dim}, got {X_arr.shape[1]}"
        self.model.eval()
        with torch.no_grad():
            xb = torch.from_numpy(X_arr).to(self.device)
            out = self.model(xb).cpu().numpy()
        return out.ravel()

    def get_params(self, deep: bool = True):
        return dict(
            input_dim=self.input_dim,
            d_model=self.d_model,
            nhead=self.nhead,
            num_layers=self.num_layers,
            dim_feedforward=self.dim_feedforward,
            dropout=self.dropout,
            lr=self.lr,
            batch_size=self.batch_size,
            epochs=self.epochs,
            device=self.device,
            verbose=self.verbose,
        )

    def set_params(self, **params):
        # Set provided params; rebuild model if architecture-related params changed
        arch_keys = {'input_dim', 'd_model', 'nhead', 'num_layers', 'dim_feedforward', 'dropout'}
        rebuild = False
        for k, v in params.items():
            if hasattr(self, k):
                if k in arch_keys and getattr(self, k) != v:
                    rebuild = True
                setattr(self, k, v)
        if rebuild:
            self._build_model()
        return self


def evaluate_model(model, X, y, cv: int = 5, n_jobs: int = 1) -> tuple[dict, np.ndarray]:
    """Evaluate a fitted model: returns metrics dict and predictions array.

    model: estimator with `predict` (and optionally sklearn-style for CV)
    X: array-like or DataFrame
    y: array-like or Series
    """
    X_arr = np.asarray(X)
    y_arr = np.asarray(y).ravel()
    y_pred = model.predict(X_arr)
    rmse = float(np.sqrt(mean_squared_error(y_arr, y_pred)))
    r2 = float(r2_score(y_arr, y_pred))
    scores_r2 = None
    scores_rmse = None
    if cv and cv > 1:
        kf = KFold(n_splits=cv, shuffle=True, random_state=0)
        scores_r2 = cross_val_score(model, X_arr, y_arr, scoring='r2', cv=kf, n_jobs=n_jobs)
        neg_mse = cross_val_score(model, X_arr, y_arr, scoring='neg_mean_squared_error', cv=kf, n_jobs=n_jobs)
        scores_rmse = np.sqrt(-neg_mse)

    metrics = {
        'r2': r2,
        'rmse': rmse,
        'cv_r2_mean': float(np.mean(scores_r2)) if scores_r2 is not None else None,
        'cv_r2_std': float(np.std(scores_r2)) if scores_r2 is not None else None,
        'cv_rmse_mean': float(np.mean(scores_rmse)) if scores_rmse is not None else None,
        'cv_rmse_std': float(np.std(scores_rmse)) if scores_rmse is not None else None,
    }
    return metrics, np.asarray(y_pred)


def cross_val_rmse(estimator, X, y, cv: int = 5, epochs: Optional[int] = None, n_jobs: int = 1) -> float:
    """Compute CV RMSE for given estimator. If estimator accepts `epochs` in set_params, pass it."""
    try:
        kf = KFold(n_splits=cv, shuffle=True, random_state=0) if cv and cv > 1 else cv
        # If estimator supports set_params for epochs, clone with epochs
        est = estimator
        if epochs is not None and hasattr(estimator, 'set_params'):
            try:
                est = estimator.set_params(epochs=epochs)
            except Exception:
                est = estimator
        scores = cross_val_score(est, X, y, scoring='neg_mean_squared_error', cv=kf, n_jobs=n_jobs)
        rmses = np.sqrt(-scores)
        return float(np.mean(rmses))
    except Exception:
        return float('nan')


def cross_val_metric(estimator, X, y, cv: int = 5, metric: str = 'rmse', epochs: Optional[int] = None, n_jobs: int = 1) -> float:
    """Compute cross-validated metric for given estimator.

    metric: 'rmse' or 'r2'
    """
    try:
        kf = KFold(n_splits=cv, shuffle=True, random_state=0) if cv and cv > 1 else cv
        est = estimator
        if epochs is not None and hasattr(estimator, 'set_params'):
            try:
                est = estimator.set_params(epochs=epochs)
            except Exception:
                est = estimator
        if metric == 'rmse':
            scores = cross_val_score(est, X, y, scoring='neg_mean_squared_error', cv=kf, n_jobs=n_jobs)
            vals = np.sqrt(-scores)
            return float(np.mean(vals))
        elif metric == 'r2':
            scores = cross_val_score(est, X, y, scoring='r2', cv=kf, n_jobs=n_jobs)
            return float(np.mean(scores))
        else:
            raise ValueError('Unsupported metric')
    except Exception:
        return float('nan')


def save_metrics(metrics: dict, path: str):
    df = pd.DataFrame([metrics])
    df.to_csv(path, index=False)


def plot_pred_actual(y, y_pred, title: str = 'predicted vs actual', output: Optional[str] = None):
    plt.figure(figsize=(6, 6))
    plt.scatter(y, y_pred, alpha=0.7)
    mn = min(np.min(y), np.min(y_pred))
    mx = max(np.max(y), np.max(y_pred))
    plt.plot([mn, mx], [mn, mx], color='k', linestyle='--')
    plt.xlabel('Actual')
    plt.ylabel('Predicted')
    plt.title(title)
    plt.tight_layout()
    if output:
        plt.savefig(output, dpi=300)
    else:
        plt.show()
    plt.close()


def plot_training_metrics(estimator, outdir: Optional[str] = None):
    """Plot training loss history if available on estimator as `loss_history` list."""
    if not hasattr(estimator, 'loss_history') or estimator.loss_history is None:
        return False
    plt.figure(figsize=(6, 4))
    plt.plot(estimator.loss_history, label='training_loss')
    plt.xlabel('Epoch')
    plt.ylabel('Training loss')
    plt.title('Transformer training progress')
    plt.legend(loc='best')
    plt.tight_layout()
    if outdir:
        fname = os.path.join(outdir, 'transformer_training_loss.png')
        plt.savefig(fname, dpi=300)
    else:
        plt.show()
    plt.close()
    return True


def parse_list_arg(s: Optional[str]) -> list[str]:
    if not s:
        return []
    return [x.strip() for x in s.split(',') if x.strip()]


def ensure_outdir(path: Optional[str]):
    if path:
        os.makedirs(path, exist_ok=True)


def main():
    parser = argparse.ArgumentParser(description='Transformer regressor train/eval')
    parser.add_argument('--file', '-f', required=True, help='CSV file path')
    parser.add_argument('--index', '-i', default=None, help='optional index column name')
    parser.add_argument('--features', '-x', default=None, help='comma-separated feature names')
    parser.add_argument('--target', '-y', required=True, help='target column name')
    parser.add_argument('--outdir', '-o', default=None, help='output directory')
    parser.add_argument('--cv', type=int, default=5, help='cross-validation folds')
    parser.add_argument('--plot', action='store_true', help='save plots')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--d_model', type=int, default=128)
    parser.add_argument('--nhead', type=int, default=4)
    parser.add_argument('--num_layers', type=int, default=2)
    parser.add_argument('--dim_feedforward', type=int, default=128)
    parser.add_argument('--dropout', type=float, default=0.0)
    parser.add_argument('--device', default=None)
    parser.add_argument('--scale', choices=['zscore', 'minmax', 'none'], default='zscore')
    parser.add_argument('--verbose', action='store_true')
    args = parser.parse_args()

    df = load_data(args.file, index_col=args.index)
    if df.empty:
        print('No data')
        raise SystemExit(1)

    features = parse_list_arg(args.features) if args.features else [c for c in df.columns]
    if args.target not in df.columns:
        print(f"Target {args.target} not found in data columns: {list(df.columns)}")
        raise SystemExit(1)
    if args.target in features:
        features.remove(args.target)

    X = df[features].copy()
    y = df[args.target].copy()

    ensure_outdir(args.outdir)

    scaler = None
    if args.scale and args.scale != 'none':
        if args.scale == 'zscore':
            scaler = StandardScaler()
        else:
            scaler = MinMaxScaler()
        X_scaled = pd.DataFrame(scaler.fit_transform(X), index=X.index, columns=X.columns)
    else:
        X_scaled = X

    model = TransformerRegressor(
        input_dim=X_scaled.shape[1],
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        dim_feedforward=args.dim_feedforward,
        dropout=args.dropout,
        lr=args.lr,
        batch_size=args.batch_size,
        epochs=args.epochs,
        device=args.device,
        verbose=args.verbose,
    )

    model.fit(X_scaled.values, y.values, epochs=args.epochs)
    # print final training loss/rmse/r2
    try:
        final_loss = model.loss_history[-1] if hasattr(model, 'loss_history') and model.loss_history else None
        final_rmse = model.train_rmse_history[-1] if hasattr(model, 'train_rmse_history') and model.train_rmse_history else None
        final_r2 = model.train_r2_history[-1] if hasattr(model, 'train_r2_history') and model.train_r2_history else None
        if args.verbose:
            print(f"Final training: loss={final_loss}, train_rmse={final_rmse}, train_r2={final_r2}")
        else:
            print(f"Final training loss={final_loss}")
    except Exception:
        pass

    metrics, y_pred = evaluate_model(model, X_scaled.values, y.values, cv=args.cv)
    print('Transformer metrics:', metrics)

    if args.outdir:
        pd.DataFrame({'actual': y, 'predicted': y_pred}).to_csv(os.path.join(args.outdir, 'transformer_predictions.csv'))
        save_metrics(metrics, os.path.join(args.outdir, 'transformer_metrics.csv'))
        # save training history if available
        try:
            history = {
                'loss': model.loss_history,
                'train_rmse': getattr(model, 'train_rmse_history', []),
                'train_r2': getattr(model, 'train_r2_history', []),
            }
            df_hist = pd.DataFrame(history)
            # use 1-based epoch index
            if not df_hist.empty:
                df_hist.index = range(1, len(df_hist) + 1)
            df_hist.to_csv(os.path.join(args.outdir, 'transformer_training_history.csv'), index_label='epoch')
        except Exception:
            pass
        if scaler is not None:
            try:
                s_path = os.path.join(args.outdir, 'transformer_scaler_params.csv')
                s_params = {}
                attrs = ['mean_', 'scale_', 'var_', 'min_', 'data_min_', 'data_max_']
                for a in attrs:
                    if hasattr(scaler, a):
                        val = getattr(scaler, a)
                        s_params[a.rstrip('_')] = list(val) if hasattr(val, 'tolist') else val
                if s_params:
                    df_params = pd.DataFrame(s_params)
                    if df_params.shape[0] == X.shape[1]:
                        df_params.index = X.columns
                    df_params.to_csv(s_path)
            except Exception:
                pass
        try:
            plot_training_metrics(model, args.outdir)
        except Exception:
            pass
        if args.plot:
            plot_pred_actual(y.values, y_pred, 'Transformer predicted vs actual', os.path.join(args.outdir, 'transformer_pred_actual.png'))
    else:
        if args.plot:
            plot_training_metrics(model, None)
            plot_pred_actual(y.values, y_pred, 'Transformer predicted vs actual', None)


if __name__ == '__main__':
    main()

