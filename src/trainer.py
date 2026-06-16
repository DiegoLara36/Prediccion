"""
Entrenamiento del LSTM (PyTorch) con early stopping, evaluación honesta
(baseline ingenuo + acierto direccional) y proyección con bandas de
confianza vía Monte Carlo Dropout.
"""
import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from config import MODELS_DIR


class TrainingHistory:
    def __init__(self):
        self.history = {'loss': [], 'val_loss': [], 'mae': [], 'val_mae': []}

    def append(self, loss, val_loss, mae, val_mae):
        self.history['loss'].append(loss)
        self.history['val_loss'].append(val_loss)
        self.history['mae'].append(mae)
        self.history['val_mae'].append(val_mae)


class ModelTrainer:
    def __init__(self, model, ticker="stock", learning_rate=0.001):
        self.model = model
        self.ticker = ticker
        self.learning_rate = learning_rate
        self.history = TrainingHistory()
        self.metrics = None
        # ── Detección de GPU (antes forzaba CPU) ──
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        print(f"🖥️  Dispositivo: {self.device}")

    def train(self, X_train, y_train, X_test, y_test,
              epochs=50, batch_size=32, patience_early=10, patience_lr=5, verbose=1):
        model_path = os.path.join(MODELS_DIR, f"{self.ticker.replace('^', '')}_best.pth")

        X_train_t = torch.FloatTensor(X_train).to(self.device)
        y_train_t = torch.FloatTensor(y_train).reshape(-1, 1).to(self.device)
        X_test_t = torch.FloatTensor(X_test).to(self.device)
        y_test_t = torch.FloatTensor(y_test).reshape(-1, 1).to(self.device)

        train_loader = DataLoader(TensorDataset(X_train_t, y_train_t),
                                  batch_size=batch_size, shuffle=True)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=patience_lr, min_lr=1e-6)
        criterion, mae_fn = nn.MSELoss(), nn.L1Loss()

        best_val_loss, patience_counter = float('inf'), 0
        print(f"\n{'='*60}\n🧠 ENTRENAMIENTO LSTM - {self.ticker}\n{'='*60}")

        for epoch in range(epochs):
            self.model.train()
            train_losses, train_maes = [], []
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                output = self.model(batch_X)
                loss = criterion(output, batch_y)
                loss.backward()
                optimizer.step()
                train_losses.append(loss.item())
                with torch.no_grad():
                    train_maes.append(mae_fn(output, batch_y).item())

            avg_train_loss, avg_train_mae = np.mean(train_losses), np.mean(train_maes)

            self.model.eval()
            with torch.no_grad():
                val_output = self.model(X_test_t)
                val_loss = criterion(val_output, y_test_t).item()
                val_mae = mae_fn(val_output, y_test_t).item()

            self.history.append(avg_train_loss, val_loss, avg_train_mae, val_mae)
            scheduler.step(val_loss)
            current_lr = optimizer.param_groups[0]['lr']

            if val_loss < best_val_loss:
                best_val_loss, patience_counter = val_loss, 0
                torch.save(self.model.state_dict(), model_path)
            else:
                patience_counter += 1

            if verbose >= 1:
                print(f"   Epoch {epoch+1:3d}/{epochs} — Loss: {avg_train_loss:.6f} | "
                      f"Val: {val_loss:.6f} | MAE: {avg_train_mae:.6f} | "
                      f"LR: {current_lr:.1e}" + (" ★" if patience_counter == 0 else ""))

            if patience_counter >= patience_early:
                print(f"\n   ⚠️ Early stopping en época {epoch+1}")
                break

        self.model.load_state_dict(torch.load(model_path, weights_only=True))
        self.model.eval()
        print(f"\n✅ Entrenamiento completado | 💾 {model_path}")
        return self.history

    def evaluate(self, X_test, preprocessor):
        """Evalúa con métricas estándar + baseline ingenuo + acierto direccional."""
        self.model.eval()
        Xt = torch.FloatTensor(X_test).to(self.device)
        with torch.no_grad():
            scaled_pred = self.model(Xt).cpu().numpy().flatten()

        predictions = preprocessor.reconstruct_prices(scaled_pred, "test")
        y_real = preprocessor.real_prices("test")
        base = preprocessor.baseline_prices("test")   # precio de ayer
        m = min(len(predictions), len(y_real), len(base))
        predictions, y_real, base = predictions[:m], y_real[:m], base[:m]

        # Métricas del modelo
        rmse = np.sqrt(mean_squared_error(y_real, predictions))
        mae = mean_absolute_error(y_real, predictions)
        r2 = r2_score(y_real, predictions)
        mape = np.mean(np.abs((y_real - predictions) / y_real)) * 100

        # Baseline ingenuo ("mañana = hoy")
        naive_rmse = np.sqrt(mean_squared_error(y_real, base))
        naive_mae = mean_absolute_error(y_real, base)

        # Acierto direccional (lo que de verdad importa en finanzas)
        dir_real = np.sign(y_real - base)
        dir_pred = np.sign(predictions - base)
        mask = dir_real != 0
        directional = (dir_real[mask] == dir_pred[mask]).mean() * 100

        # ¿El modelo le gana al ingenuo? (skill score sobre RMSE)
        skill = (1 - rmse / naive_rmse) * 100

        self.metrics = {
            'RMSE': rmse, 'MAE': mae, 'R²': r2, 'MAPE': mape,
            'Naive_RMSE': naive_rmse, 'Naive_MAE': naive_mae,
            'Directional_Acc': directional, 'Skill_vs_Naive': skill,
        }

        print(f"\n{'='*60}\n📊 EVALUACIÓN HONESTA - {self.ticker}\n{'='*60}")
        print(f"   RMSE modelo:   ${rmse:.2f}   |  RMSE ingenuo: ${naive_rmse:.2f}")
        print(f"   MAE modelo:    ${mae:.2f}   |  MAE ingenuo:  ${naive_mae:.2f}")
        print(f"   R²:            {r2:.4f}     |  MAPE: {mape:.2f}%")
        print(f"   🎯 Acierto direccional: {directional:.1f}%  (azar ≈ 50%)")
        print(f"   🏆 Mejora vs ingenuo:   {skill:+.1f}%  "
              f"({'útil' if skill > 0 else 'NO supera al baseline'})")
        print(f"{'='*60}\n")
        return predictions, y_real, self.metrics

    def predict_future(self, last_sequence, preprocessor, days=30, n_samples=100):
        """Proyección iterativa con bandas de confianza (Monte Carlo Dropout)."""
        print(f"\n🔮 Proyectando {days} días ({n_samples} simulaciones MC) - {self.ticker}...")

        def enable_dropout(m):
            for module in m.modules():
                if isinstance(module, nn.Dropout):
                    module.train()

        self.model.eval()
        enable_dropout(self.model)   # dropout activo en inferencia -> incertidumbre
        start_price = preprocessor.last_price
        paths = np.zeros((n_samples, days))

        for s in range(n_samples):
            seq, price = last_sequence.copy(), start_price
            for d in range(days):
                inp = torch.FloatTensor(seq).reshape(1, -1, 1).to(self.device)
                with torch.no_grad():
                    pred_scaled = self.model(inp).item()
                val = preprocessor.inverse_scale([pred_scaled])[0]
                price = price * np.exp(val) if preprocessor.mode == "return" else val
                paths[s, d] = price
                seq = np.append(seq[1:], pred_scaled)

        mean_path = paths.mean(axis=0)
        lower = np.percentile(paths, 5, axis=0)
        upper = np.percentile(paths, 95, axis=0)

        print(f"   Día 1: ${mean_path[0]:.2f}  |  Día {days}: ${mean_path[-1]:.2f}")
        print(f"   Banda 90% final: [${lower[-1]:.2f}, ${upper[-1]:.2f}]")
        change = (mean_path[-1] - start_price) / start_price * 100
        print(f"   Cambio esperado: {change:+.2f}%")
        return mean_path, lower, upper