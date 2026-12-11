import torch
import torch.nn as nn
import torch.optim as optim
from typing import List, Dict
import itertools
import pickle

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class BetaNode(nn.Module):
    def __init__(self, conditions: Dict[str, float], poly_degree: int = 1, feature_dim: int = 0):
        super().__init__()
        self.conditions = conditions
        self.poly_degree = poly_degree
        expanded_dim = feature_dim + 1
        coeff_init = torch.randn(expanded_dim) * 0.1
        self.coeffs = nn.Parameter(coeff_init.to(device))
        self.frozen_mask = torch.ones_like(self.coeffs, device=device)
        self.activation = 0.0

class ANFIS(nn.Module):

    DEFAULT_FACTORS = ["x1", "x2", "x3", "x4", "x5", "x6"]

    DEFAULT_TERMS = {
        "x1": {"VL":0.1, "L":0.3, "M":0.5, "H":0.7, "VH":0.9},
        "x2": {"L":0.15, "M":0.48, "H":0.8},
        "x3": {"L":0.1, "M":0.35, "H":0.65, "VH":0.9},
        "x4": {"L":0.25, "M":0.5, "H":0.7, "VH":0.97},
        "x5": {"L":0.15, "M":0.42, "H":0.65, "VH":0.75},
        "x6": {"L":0.15, "M":0.42, "H":0.55, "VH":0.87}
    }

    def __init__(self, rete=None, poly_degree: int = 2,
                 factor_names: List[str] = None, terms_num: Dict[str, Dict[str, float]] = None):
        super().__init__()
        self.rules: List[BetaNode] = nn.ModuleList()
        self.X, self.y = None, None
        self.poly_degree = poly_degree
        self.factor_names = factor_names or self.DEFAULT_FACTORS
        self.terms_num = terms_num or self.DEFAULT_TERMS
        self.feature_names = self._get_feature_names(poly_degree)

        if rete is not None:
            self.X, self.y = self._convert_rete_to_tensor(rete)
            for row in self.X:
                cond_dict = dict(zip(self.factor_names, row.tolist()))
                self.rules.append(BetaNode(cond_dict, poly_degree, len(self.feature_names)))
    
    def _expand_features(self, x_vec: torch.Tensor, degree: int = 2):
        if x_vec.dim() == 1:
            x_vec = x_vec.unsqueeze(0)
        B, n = x_vec.shape
        features = [x_vec]

        if degree == 2:
            squares = x_vec ** 2
            features.append(squares)
            cross_terms = []
            for i, j in itertools.combinations(range(n), 2):
                cross_terms.append((x_vec[:, i] * x_vec[:, j]).unsqueeze(1))
            if cross_terms:
                features.append(torch.cat(cross_terms, dim=1))

        return torch.cat(features, dim=1)
    
    def _get_feature_names(self, degree: int = 1):
        names = self.factor_names.copy()
        if degree == 2:
            names += [f"{f}^2" for f in self.factor_names]
            for i, j in itertools.combinations(self.factor_names, 2):
                names.append(f"{i}*{j}")
        return names
    
    def update_config(self, factor_names: List[str] = None, terms_num: Dict[str, Dict[str, float]] = None):
        if factor_names is not None:
            self.factor_names = factor_names
        if terms_num is not None:
            self.terms_num = terms_num
        self.feature_names = self._get_feature_names(self.poly_degree)
        print("Configuration updated")

    def initialize_coeffs(self, weights: Dict[str, float], risk_reducing: set):
        with torch.no_grad():
            for r in self.rules:
                for i, f in enumerate(self.factor_names):
                    val = weights.get(f, 0.0)
                    if f in risk_reducing:
                        val = -val
                    r.coeffs[i+1].copy_(torch.tensor(val, device=device))

    def _convert_rete_to_tensor(self, rete):
        X_list, y_list = [], []
        for beta in rete.beta_nodes:
            numeric_conditions = [self.terms_num[f][term] for f, term in beta.conditions.items()]
            X_list.append(numeric_conditions)
            y_list.append(float(getattr(beta, "R_index", beta.R)))
        X_tensor = torch.tensor(X_list, dtype=torch.float32, device=device)
        y_tensor = torch.tensor(y_list, dtype=torch.float32, device=device)
        return X_tensor, y_tensor

    def _get_rule_terms(self, device):
        # центри термів правил не змінюються під час навчання, тому матриця
        # будується один раз і кешується (скидається при зміні набору правил)
        key = (id(self.rules), len(self.rules), str(device), tuple(self.factor_names))
        cache = getattr(self, "_rule_terms_cache", None)
        if cache is None or cache[0] != key:
            rule_terms = torch.tensor([[rule.conditions[f] for f in self.factor_names]
                                       for rule in self.rules], device=device)
            self._rule_terms_cache = (key, rule_terms)
        return self._rule_terms_cache[1]

    def _get_mask_matrix(self, device):
        # під час одного циклу навчання маски редукції незмінні – використовується
        # зафіксована на його початку матриця; поза навчанням маски збираються заново
        cached = getattr(self, "_mask_matrix_cache", None)
        if cached is not None:
            return cached
        return torch.stack([r.frozen_mask for r in self.rules], dim=0).to(device)

    def _calc_activations_batch(self, X_batch):
        batch_size = X_batch.size(0)
        n_rules = len(self.rules)
        X_exp = X_batch.unsqueeze(1).expand(batch_size, n_rules, len(self.factor_names))
        device = X_batch.device
        rule_terms = self._get_rule_terms(device)
        rule_terms_exp = rule_terms.unsqueeze(0).expand(batch_size, n_rules, len(self.factor_names))
        activations = 1 - torch.abs(X_exp - rule_terms_exp)
        activations = torch.clamp(activations, min=0.0)
        activations = torch.prod(activations, dim=2)
        activations = activations / activations.sum(dim=1, keepdim=True)  
        return activations

    def _calc_z_batch(self, X_batch):
        device = X_batch.device
        X_poly = self._expand_features(X_batch, self.poly_degree).to(device)
        coeffs_matrix = torch.stack([r.coeffs for r in self.rules], dim=0).to(device)
        coeffs_matrix = coeffs_matrix * self._get_mask_matrix(device)
        c0 = coeffs_matrix[:, 0]
        cf = coeffs_matrix[:, 1:]
        activations = self._calc_activations_batch(X_batch)
        z_rules = torch.matmul(X_poly, cf.t()) + c0.unsqueeze(0)
        z_total = (activations * z_rules).sum(dim=1)
        return z_total

    def predict_batch(self, X_batch):
        z_total = self._calc_z_batch(X_batch)
        return torch.sigmoid(z_total)

    def predict(self, x: Dict[str,float]):
        X_tensor = torch.tensor([x[f] for f in self.factor_names], dtype=torch.float32, device=device).unsqueeze(0)
        return self.predict_batch(X_tensor)[0]

    def train_model(self, lr=0.01, epochs=50, batch_size=32):
        if self.X is None or self.y is None:
            raise ValueError("No data")
        optimizer = optim.Adam(self.parameters(), lr=lr)
        n = self.X.size(0)
        masks = [r.frozen_mask for r in self.rules]
        self._mask_matrix_cache = torch.stack(masks, dim=0)

        for ep in range(epochs):
            perm = torch.randperm(n)
            mse_epoch = 0.0
            for i in range(0, n, batch_size):
                idx = perm[i:i+batch_size]
                X_batch, y_batch = self.X[idx], self.y[idx]
                optimizer.zero_grad()
                y_pred = self.predict_batch(X_batch)
                loss = ((y_batch - y_pred) ** 2).mean()
                loss.backward()
                # маскування градієнтів усіх правил однією груповою операцією
                torch._foreach_mul_([r.coeffs.grad for r in self.rules], masks)
                optimizer.step()
                mse_epoch += loss.item() * X_batch.size(0)
            mse_epoch /= n
            print(f"Epoch {ep+1}/{epochs}, MSE={mse_epoch:.6f}")
        self._mask_matrix_cache = None

    def train_and_reduce(self, initial_epochs=50, batch_size=32, reduction_epochs=20, significance_threshold=0.05, load_filepath=None):
        if load_filepath is not None:
            self.load_model(load_filepath)
        else:
            self.train_model(lr=0.01, epochs=initial_epochs, batch_size=batch_size)
        
        max_rounds = 5
        round_idx = 0

        while round_idx < max_rounds:
            print(f"\nModel reduction, round {round_idx+1}")
            print("Global equation:")
            print(self.get_global_polynomial_equation())

            global_coeffs = self.get_global_coefficients()
            insignificant = [i for i, c in enumerate(global_coeffs) if abs(c) < significance_threshold]

            new_insignificant = []
            for i in insignificant:
                if any(r.frozen_mask[i].item() == 1 for r in self.rules):
                    new_insignificant.append(i)

            if not new_insignificant:
                print("Reduction complete.")
                break

            print(f"Removing coefficients with indices: {insignificant} (|value| < {significance_threshold})")

            for r in self.rules:
                with torch.no_grad():
                    for i in insignificant:
                        r.frozen_mask[i] = 0 

            self.train_model(lr=0.01, epochs=reduction_epochs, batch_size=batch_size)
            round_idx += 1
        self.reduction_rounds_done = round_idx
    
    def get_global_coefficients(self):
        coeff_len = len(self.rules[0].coeffs)
        global_coeffs = torch.zeros(coeff_len, device=self.rules[0].coeffs.device)
        for r in self.rules:
            global_coeffs += (r.coeffs * r.frozen_mask).detach()     
        global_coeffs /= len(self.rules)
        return global_coeffs

    def get_global_polynomial_equation(self):
        n_rules = len(self.rules)
        coeffs_sum = torch.zeros(len(self.feature_names)+1, device=device)
        for r in self.rules:
            coeffs_sum += (r.coeffs * r.frozen_mask).detach()
        coeffs_avg = coeffs_sum / n_rules
        terms = []
        if coeffs_avg[0].item() != 0:
            terms.append(f"{coeffs_avg[0].item():.4f}")
        for i, f in enumerate(self.feature_names):
            if coeffs_avg[i+1].item() != 0:
                terms.append(f"{coeffs_avg[i+1].item():.4f}*{f}")
        return f"R = sigmoid({' + '.join(terms)})"

    def check_model_adequacy(self, rete_test):
        X_test, y_true = self._convert_rete_to_tensor(rete_test)
        y_pred = self.predict_batch(X_test)
        mae = torch.mean(torch.abs(y_true - y_pred)).item()
        rmse = torch.sqrt(torch.mean((y_true - y_pred)**2)).item()
        corr = torch.corrcoef(torch.stack([y_true, y_pred]))[0,1].item() if len(y_true) > 1 else 0.0
        return {'MAE': mae, 'RMSE': rmse, 'Correlation': corr}

    def save_model(self, filepath: str):
        data = {
            'rules': [
                {'conditions': r.conditions, 'coeffs': r.coeffs.detach().cpu(),
                 'frozen_mask': r.frozen_mask.detach().cpu()}
                for r in self.rules
            ],
            'factor_names': self.factor_names,
            'terms_num': self.terms_num,
            'poly_degree': self.poly_degree
        }
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)
        print(f"Model saved in {filepath}")

    def load_model(self, filepath: str):
        with open(filepath, 'rb') as f:
            data = pickle.load(f)

        self.rules = nn.ModuleList()
        self._rule_terms_cache = None
        self._mask_matrix_cache = None
        self.poly_degree = data.get('poly_degree', 1)
        self.factor_names = data.get('factor_names', self.DEFAULT_FACTORS)
        self.terms_num = data.get('terms_num', self.DEFAULT_TERMS)
        self.feature_names = self._get_feature_names(self.poly_degree)

        for r_data in data['rules']:
            r = BetaNode(r_data['conditions'], poly_degree=self.poly_degree)
            r.coeffs = nn.Parameter(r_data['coeffs'].to(device))
            mask = r_data.get('frozen_mask')
            # файли, збережені до появи маски, завантажуються без редукції (маска з одиниць)
            r.frozen_mask = mask.to(device) if mask is not None else torch.ones_like(r.coeffs, device=device)
            self.rules.append(r)

        print(f"Model loaded from {filepath}")
    
    def get_terms_after_reduction(self):
        factor_terms = {f: set() for f in self.factor_names}
        for r in self.rules:
            for i, f in enumerate(["bias"] + self.feature_names):
                if i == 0:
                    continue
                if r.frozen_mask[i].item() != 0:
                    factor_terms[f.split("^")[0].split("*")[0]].add(r.conditions.get(f.split("*")[0], None))

        final_terms = {}
        for f, vals in factor_terms.items():
            vals = {v: v for v in vals if v is not None}
            if vals:
                final_terms[f] = vals
            else:
                final_terms[f] = {}

        return final_terms
    
    def adaptive_retrain(self, X_new, y_new, lr=0.001, epochs=5, batch_size=64, threshold_pct=0.5,
                         X_val=None, y_val=None, patience=None):
        # X_val, y_val, patience – необов'язкова рання зупинка за валідаційною вибіркою:
        # навчання зупиняється, якщо MSE на валідації не покращується patience епох поспіль,
        # після чого відновлюється стан моделі з найменшою валідаційною похибкою.
        optimizer = optim.Adam(self.parameters(), lr=lr)
        criterion = nn.MSELoss()
        self.train()
        best_val, best_state, wait = float("inf"), None, 0
        self.epochs_trained = 0

        n_samples = X_new.size(0)
        masks = [r.frozen_mask for r in self.rules]
        zero_mask = torch.zeros_like(masks[0])
        self._mask_matrix_cache = torch.stack(masks, dim=0)
        for ep in range(epochs):
            perm = torch.randperm(n_samples)
            epoch_loss_sum = 0.0  # Сумма потерь за всю эпоху
            
            for i in range(0, n_samples, batch_size):
                indices = perm[i : i + batch_size]
                batch_x = X_new[indices]
                batch_y = y_new[indices]
                
                with torch.no_grad():
                    acts = self._calc_activations_batch(batch_x)
                    max_acts, _ = acts.max(dim=1, keepdim=True)
                    active_mask = (acts >= (max_acts * threshold_pct)).any(dim=0).cpu().tolist()

                optimizer.zero_grad()
                y_pred = self.predict_batch(batch_x)
                loss = criterion(y_pred, batch_y)
                loss.backward()

                torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)

                # неактивні правила не оновлюються (градієнт обнуляється), для активних
                # застосовується маска редукції – однією груповою операцією для всіх правил
                torch._foreach_mul_([r.coeffs.grad for r in self.rules],
                                    [m if a else zero_mask for m, a in zip(masks, active_mask)])

                optimizer.step()
                epoch_loss_sum += loss.item() * batch_x.size(0)
            
            # Расчет среднего MSE для текущей эпохи
            avg_mse = epoch_loss_sum / n_samples
            
            # Вывод лога (на первой, каждой 5-й и последней эпохе)
            if (ep + 1) % 5 == 0 or ep == 0 or (ep + 1) == epochs:
                print(f"Epoch {ep+1}/{epochs} | MSE: {avg_mse:.6f}")
            self.epochs_trained = ep + 1

            if X_val is not None:
                with torch.no_grad():
                    val_mse = criterion(self.predict_batch(X_val), y_val).item()
                if val_mse < best_val:
                    best_val, wait = val_mse, 0
                    best_state = {k: v.detach().clone() for k, v in self.state_dict().items()}
                    self.best_epoch = ep + 1
                else:
                    wait += 1
                    if patience is not None and wait >= patience:
                        break
        self._mask_matrix_cache = None
        if best_state is not None:
            self.load_state_dict(best_state)

