# FuzzyRisk Reassess

Нейронечітка модель оцінювання ризиків інформаційної безпеки логістичних систем на основі Fuzzy AHP та поліноміального ANFIS.

Програмна частина магістерської кваліфікаційної роботи (Туревський Д. В., НУ «Чернігівська політехніка», 2026).

Модель є ядром гібридної інформаційно-аналітичної системи. Вона побудована за концепцією «Вчитель – Учень»:

1. Ваги шести факторів ризику, визначені експертами методом Fuzzy AHP, використовуються для автоматичної генерації повної бази правил типу Мамдані («Вчитель», 3840 правил).
2. База правил подається в мережу Rete.
3. На основі бази правил навчається поліноміальна модель ANFIS другого порядку («Учень»).
4. Після редукції незначущих коефіцієнтів модель формує глобальне поліноміальне рівняння ризику.
5. На нових даних модель донавчається без повторного залучення експертів.

## Фактори ризику

| Фактор | Назва | Вплив |
|---|---|---|
| x1 | цінність активів | збільшує ризик |
| x2 | ймовірність реалізації загроз | збільшує ризик |
| x3 | рівень збитків | збільшує ризик |
| x4 | рівень контролю | зменшує ризик |
| x5 | витрати на систему ІБ | зменшує ризик |
| x6 | культура ІБ | зменшує ризик |

Значення факторів нормалізовані в діапазоні [0, 1]. На виході модель повертає рівень ризику R ∈ [0, 1]. Клас ризику (L / M / H / VH) визначається за найближчим центром шкали (0,1 / 0,3 / 0,5 / 0,8).

## Структура проекту

```
module/                    модулі ядра
  generator_mamdani.py     MamdaniRuleBaseGenerator – генерація бази правил і синтетичних спостережень
  rete_network.py          ReteNetwork – альфа-/бета-вузли, зіставлення фактів з правилами
  anfis.py                 ANFIS – поліноміальна модель, навчання, редукція, адаптивне донавчання
model/                     навчені моделі (pickle)
  anfis_b.pkl              базова модель (до редукції)
  anfis_f.pkl              фінальна модель (після редукції, з маскою)
data/                      бази правил (CSV) та результати дослідження впливу кількості правил
test/                      сценарії тестування (Jupyter)
  test_workflow.ipynb      повний цикл: генерація → Rete → навчання → редукція → збереження
  test_dynamic.ipynb       вплив кількості правил (64…3840), модель з редукцією vs базова
  test_scenario.ipynb      зміна пріоритетів експертів (інші ваги, скорочена база)
  test_adaptive.ipynb      адаптація до нових даних трьох ТЛЦ
  test_m3_m4.py            перевірка генератора та мережі Rete
science/                   аналіз глобального рівняння ризику
  test.ipynb               взаємодії факторів, чутливість, діаграма Парето
  prescriptive_a.ipynb     прескриптивний аналіз керованих факторів
```

## Встановлення

```
pip install -r requirements.txt
```

Для Jupyter-ноутбуків додатково потрібен Jupyter. Навчання автоматично використовує GPU (CUDA), якщо він доступний.

## Приклад використання

```python
import pandas as pd
import torch
from module.generator_mamdani import MamdaniRuleBaseGenerator
from module.rete_network import ReteNetwork
from module.anfis import ANFIS, device

# 1. «Вчитель»: повна база правил
gen = MamdaniRuleBaseGenerator()
rules = gen.generate_rules()                      # 3840 правил
df = pd.DataFrame(rules).sample(frac=1, random_state=42)
train, test = df.iloc[:3072], df.iloc[3072:]      # 80/20

# 2. «Учень»: ANFIS другого порядку, ініціалізація вагами Fuzzy AHP
anfis = ANFIS(ReteNetwork(train), poly_degree=2)
anfis.initialize_coeffs(gen.weights, gen.risk_reducing)
anfis.train_and_reduce(initial_epochs=50, batch_size=128,
                       reduction_epochs=30, significance_threshold=0.05)
print(anfis.check_model_adequacy(ReteNetwork(test)))     # MAE, RMSE, Correlation
print(anfis.get_global_polynomial_equation())
anfis.save_model("model/my_model.pkl")

# 3. Використання збереженої моделі
model = ANFIS(None, poly_degree=2)
model.load_model("model/anfis_f.pkl")
r = float(model.predict({"x1": 0.7, "x2": 0.8, "x3": 0.65,
                         "x4": 0.5, "x5": 0.42, "x6": 0.15}))
print(r, gen.classify_risk(r))                    # ≈ 0.697, VH

# 4. Адаптивне донавчання на нових спостереженнях
obs = gen.generate_observations(1024)
X = torch.tensor(obs[gen.factor_names].values, dtype=torch.float32, device=device)
y = torch.tensor(obs["R_index"].values, dtype=torch.float32, device=device)
model.adaptive_retrain(X, y, lr=5e-3, epochs=10, batch_size=64, threshold_pct=0.2)
```

## Основні результати

| Сценарій | Результат |
|---|---|
| Відтворення бази знань (768 тестових правил) | MAE 0,00045; RMSE 0,00067; r 0,99999 |
| Вплив кількості правил (13 конфігурацій, 64–3840) | модель з редукцією точніша за базову для всіх конфігурацій |
| Зміна ваг експертів | збіг класів 84,04 %; MAE нової моделі 0,00072 |
| Адаптація до даних трьох ТЛЦ | MAE 0,0879 → 0,0103; точність класу 63,7 % → 97,0 % |

## Обмеження

Набір із шести факторів у поточній реалізації фіксований: мережа Rete розрахована на x1–x6. Адаптація перевірялась на синтетичних спостереженнях, які генерує `generate_observations()`.
