"""
Benchmark of the FuzzyRisk Reassess core.

Experiment A ("cold start"): adaptation on small samples (N = 50, 100, 250, 500, 1000 observations),
evaluated on the same test set (768 observations) for four models:
  1) FuzzyRisk Reassess - 2nd-order ANFIS pre-trained on the "Teacher" rules (model/anfis_f.pkl);
  2) 1st-order ANFIS (poly_degree=1) pre-trained on the "Teacher" rules;
  3) MLP trained from scratch on the observations only;
  4) 2nd-order ANFIS trained from scratch (no "Teacher - Student" stage).
All four models are trained with the same protocol: Adam, mini-batches of 32, at most 100 epochs,
early stopping on a validation set of 20% of N taken on top of the N training observations
(stop after 5 epochs without improvement, the best state is restored).

Experiment B (engineering metrics): latency of predict(), predict_batch() for 800 states,
adaptive_retrain() on 1000 records for 10 epochs, ReteNetwork.run_fact() vs a plain loop
over the rule base, and the share of active parameters after reduction.

Scenarios of experiment A:
  basic (default) - observations from MamdaniRuleBaseGenerator.generate_observations (as in section 3.5.4);
  hard (--hard)   - the same factor values, but the risk contains stronger nonlinear interactions of factors
                    (see generate_observations_hard below).

Usage (from the project root):
  python test/test_benchmark.py OUT_DIR                 # everything in one process
  python test/test_benchmark.py OUT_DIR --model K       # experiment A for model K only (0..3), for parallel runs
  python test/test_benchmark.py OUT_DIR --merge         # merge per-model results, experiment B, plot
  add --hard to any of the commands above to use the hard scenario
"""
import os, sys, json, time, random, copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from module.generator_mamdani import MamdaniRuleBaseGenerator
from module.rete_network import ReteNetwork
from module.anfis import ANFIS, device

args = sys.argv[1:]
OUT = args[0] if args and not args[0].startswith("--") else "benchmark_results"
ONLY = int(args[args.index("--model") + 1]) if "--model" in args else None
MERGE = "--merge" in args
HARD = "--hard" in args
os.makedirs(OUT, exist_ok=True)

SIZES = [50, 100, 250, 500, 1000]
REPEATS = 3
VAL_FRAC = 0.2                      # validation set = 20% of N, on top of N
PROTOCOL = dict(lr=5e-3, max_epochs=100, batch_size=32, patience=5)
THRESHOLD_PCT = 0.2                 # adaptive_retrain setting, as in the adaptation test (section 3.5.4)
WEIGHTS = {"x1": 0.154, "x2": 0.225, "x3": 0.354, "x4": 0.043, "x5": 0.124, "x6": 0.1}
REDUCING = {"x4", "x5", "x6"}
MODELS = ["FuzzyRisk Reassess (ANFIS-2 + Вчитель)", "ANFIS-1 + Вчитель", "MLP з нуля", "ANFIS-2 з нуля"]


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class Quiet:
    """Hides per-epoch logs of train_model / adaptive_retrain."""
    def __enter__(self):
        self._out = sys.stdout; sys.stdout = open(os.devnull, "w")
    def __exit__(self, *a):
        sys.stdout.close(); sys.stdout = self._out


# ---------------------------------------------------------------- hard scenario
HARD_RW = {"x1": 0.050, "x2": 0.400, "x3": 0.100, "x4": 0.250, "x5": 0.050, "x6": 0.150}


def generate_observations_hard(gen, n_samples):
    """Same procedure and random sequence as generate_observations (identical factor values for the same
    seed), but the risk is
        r = 0.5*sum(RW*v') + 0.20 + 0.1*[x1>0.7 and x3>0.7]
            + 0.40*x2*x4' + 0.20*x3^2 - 0.25*x1*x6' + noise,   v' = 1 - v for risk-reducing factors x4..x6.
    The linear part is halved and the bias is chosen so that the mean risk equals the basic scenario (0.524);
    the share of variance not explained by a linear model is 8.2% vs 2.6% in the basic scenario."""
    data = []
    term_lists = {f: list(gen.terms[f].keys()) for f in gen.factor_names}
    for _ in range(n_samples):
        v = {}
        for f in gen.factor_names:
            term = random.choice(term_lists[f])
            v[f] = round(gen.sample_term_value(f, term), 3)
        p = {f: (1.0 - v[f]) if f in gen.risk_reducing else v[f] for f in gen.factor_names}
        r = 0.5 * sum(HARD_RW[f] * p[f] for f in gen.factor_names) + 0.20
        r += 0.1 if (v["x1"] > 0.7 and v["x3"] > 0.7) else 0.0
        r += 0.40 * p["x2"] * p["x4"] + 0.20 * p["x3"] ** 2 - 0.25 * p["x1"] * p["x6"]
        r += random.normalvariate(0, 0.005)
        r = round(max(0.0, min(1.0, r)), 4)
        data.append({**v, "R_index": r, "R": gen.classify_risk(r)})
    return pd.DataFrame(data)


# ---------------------------------------------------------------- data (same split as the adaptation test)
seed_all(42)
gen = MamdaniRuleBaseGenerator()
obs = generate_observations_hard(gen, 3840) if HARD else gen.generate_observations(3840)
obs = obs.sample(frac=1, random_state=42).reset_index(drop=True)
train_obs, test_obs = obs.iloc[:3072].reset_index(drop=True), obs.iloc[3072:].reset_index(drop=True)
F = gen.factor_names


def tensors(df):
    return (torch.tensor(df[F].values, dtype=torch.float32, device=device),
            torch.tensor(df["R_index"].values, dtype=torch.float32, device=device))


X_test, y_test = tensors(test_obs)


def metrics(pred):
    p = pred.detach().cpu().numpy().ravel(); t = test_obs["R_index"].values
    acc = np.mean([gen.classify_risk(v) == c for v, c in zip(p, test_obs["R"].values)])
    return {"MAE": float(np.mean(np.abs(t - p))), "RMSE": float(np.sqrt(np.mean((t - p) ** 2))),
            "Accuracy": float(acc * 100)}


# ---------------------------------------------------------------- teacher rules and pre-trained models
rules = gen.generate_rules()
rules_df = pd.DataFrame(rules).sample(frac=1, random_state=42).reset_index(drop=True)
rete_train = ReteNetwork(rules_df.iloc[:3072])

ANFIS2_PATH = os.path.join(os.path.dirname(__file__), "..", "model", "anfis_f.pkl")
ANFIS1_PATH = os.path.join(OUT, "anfis_poly1_teacher.pkl")
if not os.path.exists(ANFIS1_PATH):
    print("Training 1st-order ANFIS on the Teacher rules ...")
    seed_all(42)
    a1 = ANFIS(rete_train, poly_degree=1)
    a1.initialize_coeffs(WEIGHTS, REDUCING)
    with Quiet():
        a1.train_and_reduce(initial_epochs=50, batch_size=128, reduction_epochs=30, significance_threshold=0.05)
    a1.save_model(ANFIS1_PATH)


def load(path):
    m = ANFIS(None, poly_degree=2)
    with Quiet():
        m.load_model(path)
    return m


def anfis_from_scratch():
    return ANFIS(rete_train, poly_degree=2)       # rule centres only, random coefficients, no teacher training


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(6, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 1))
    def forward(self, x):
        return torch.sigmoid(self.net(x)).squeeze(-1)


def train_anfis(m, X, y, Xv, yv):
    with Quiet():
        m.adaptive_retrain(X, y, lr=PROTOCOL["lr"], epochs=PROTOCOL["max_epochs"], batch_size=PROTOCOL["batch_size"],
                           threshold_pct=THRESHOLD_PCT, X_val=Xv, y_val=yv, patience=PROTOCOL["patience"])
    return m, m.best_epoch


def train_mlp(X, y, Xv, yv):
    """Same protocol as for ANFIS: Adam, mini-batches, early stopping on the validation set."""
    m = MLP().to(device); opt = torch.optim.Adam(m.parameters(), lr=PROTOCOL["lr"])
    best, best_state, best_ep, wait = float("inf"), None, 0, 0
    for ep in range(PROTOCOL["max_epochs"]):
        m.train()
        perm = torch.randperm(X.size(0))
        for i in range(0, X.size(0), PROTOCOL["batch_size"]):
            idx = perm[i:i + PROTOCOL["batch_size"]]
            opt.zero_grad(); loss = ((m(X[idx]) - y[idx]) ** 2).mean(); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            v = ((m(Xv) - yv) ** 2).mean().item()
        if v < best:
            best, best_state, best_ep, wait = v, copy.deepcopy(m.state_dict()), ep + 1, 0
        else:
            wait += 1
            if wait >= PROTOCOL["patience"]:
                break
    m.load_state_dict(best_state)
    return m, best_ep


def run_model(k, X, y, Xv, yv):
    if k == 2:
        m, ep = train_mlp(X, y, Xv, yv)
        with torch.no_grad():
            return metrics(m(X_test)), ep
    m = {0: lambda: load(ANFIS2_PATH), 1: lambda: load(ANFIS1_PATH), 3: anfis_from_scratch}[k]()
    m, ep = train_anfis(m, X, y, Xv, yv)
    with torch.no_grad():
        return metrics(m.predict_batch(X_test)), ep


# ---------------------------------------------------------------- experiment A
def experiment_a(k):
    path = os.path.join(OUT, f"experiment_A_model{k}.json")
    res = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
    if k in (0, 1):                                        # N = 0: the pre-trained model before adaptation
        with torch.no_grad():
            res["0"] = metrics(load(ANFIS2_PATH if k == 0 else ANFIS1_PATH).predict_batch(X_test))
    for n in SIZES:
        if str(n) in res:
            print(f"[{k}] N={n}: taken from checkpoint", flush=True); continue
        runs, eps = [], []
        for rep in range(REPEATS):
            sample = train_obs.sample(n=n + int(VAL_FRAC * n), random_state=100 + rep)
            X, y = tensors(sample.iloc[:n]); Xv, yv = tensors(sample.iloc[n:])
            seed_all(100 + rep)
            r, ep = run_model(k, X, y, Xv, yv)
            runs.append(r); eps.append(ep)
        res[str(n)] = {m: float(np.mean([r[m] for r in runs])) for m in ("MAE", "RMSE", "Accuracy")}
        res[str(n)].update(MAE_std=float(np.std([r["MAE"] for r in runs])), epochs=float(np.mean(eps)))
        json.dump(res, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"[{k}] {MODELS[k]} N={n}: MAE={res[str(n)]['MAE']:.4f} Acc={res[str(n)]['Accuracy']:.1f}% "
              f"epochs={res[str(n)]['epochs']:.0f}", flush=True)
    return res


# ---------------------------------------------------------------- experiment B
def experiment_b():
    bench = {"device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"}
    model = load(ANFIS2_PATH)
    state = {f: float(test_obs.loc[0, f]) for f in F}
    for _ in range(10):
        float(model.predict(state))
    sync(); t = time.perf_counter()
    for _ in range(200):
        float(model.predict(state))
    sync(); bench["predict_ms"] = (time.perf_counter() - t) / 200 * 1e3

    X800, _ = tensors(obs.iloc[:800])
    with torch.no_grad():
        model.predict_batch(X800); sync()
        t = time.perf_counter()
        for _ in range(20):
            model.predict_batch(X800)
        sync(); bench["predict_batch_800_ms"] = (time.perf_counter() - t) / 20 * 1e3

    X1000, y1000 = tensors(train_obs.iloc[:1000])
    m = load(ANFIS2_PATH)
    sync(); t = time.perf_counter()
    with Quiet():
        m.adaptive_retrain(X1000, y1000, lr=5e-3, epochs=10, batch_size=64, threshold_pct=THRESHOLD_PCT)
    sync(); bench["adaptive_retrain_1000x10_s"] = time.perf_counter() - t

    net = ReteNetwork(rules)
    random.seed(42)
    facts = [{f: random.choice(list(gen.terms[f])) for f in F} for _ in range(200)]
    for f in facts[:10]:
        net.run_fact(f)
    t = time.perf_counter()
    for f in facts:
        net.run_fact(f)
    bench["rete_us"] = (time.perf_counter() - t) / len(facts) * 1e6
    t = time.perf_counter()
    for f in facts:
        [r["R"] for r in rules if all(r[k] == f[k] for k in F)]
    bench["loop_us"] = (time.perf_counter() - t) / len(facts) * 1e6
    bench["rete_speedup"] = bench["loop_us"] / bench["rete_us"]

    total = sum(r.coeffs.numel() for r in model.rules)
    active = int(sum(r.frozen_mask.sum().item() for r in model.rules))
    bench.update({"params_total": total, "params_active": active, "compression_pct": (1 - active / total) * 100})
    print(json.dumps(bench, indent=1, ensure_ascii=False))
    return bench


def merge_and_plot(results):
    bench = experiment_b()
    with open(os.path.join(OUT, "benchmark_results.json"), "w", encoding="utf-8") as fh:
        json.dump({"experiment_A": results, "experiment_B": bench, "sizes": SIZES, "repeats": REPEATS,
                   "protocol": PROTOCOL, "val_frac": VAL_FRAC, "threshold_pct": THRESHOLD_PCT,
                   "n_test": len(test_obs)}, fh, ensure_ascii=False, indent=1)
    plt.figure(figsize=(10, 6))
    for name, marker in zip(MODELS, ["o", "s", "^", "D"]):
        plt.plot(SIZES, [results[name][str(n)]["MAE"] for n in SIZES], marker=marker, label=name)
    plt.xscale("log")
    plt.xticks(SIZES, [str(n) for n in SIZES])
    plt.xlabel("Обсяг навчальної вибірки N, спостережень")
    plt.ylabel("MAE на тестовій вибірці")
    plt.title("Залежність похибки MAE від обсягу вибірки" + (" (ускладнений сценарій)" if HARD else ""))
    plt.grid(True, which="major", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "mae_vs_sample_size.png"), dpi=200, facecolor="white")
    print("saved", OUT)


if ONLY is not None:
    experiment_a(ONLY)
elif MERGE:
    merge_and_plot({MODELS[k]: json.load(open(os.path.join(OUT, f"experiment_A_model{k}.json"), encoding="utf-8"))
                    for k in range(4)})
else:
    merge_and_plot({MODELS[k]: experiment_a(k) for k in range(4)})
