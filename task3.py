# task3.py
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score
from perceptron import Perceptron, generate_and_prepare_data

# ------------------------------
# 1. Загрузка данных и обучение модели
# ------------------------------
X_train, X_test, y_train, y_test, X_val, y_val = generate_and_prepare_data(random_state=42)

model = Perceptron(n_features=2, learning_rate=0.1, n_epochs=100, batch_size=32)
model.fit(X_train, y_train, X_val, y_val)

# ------------------------------
# 2. Метрики качества (используем методы класса)
# ------------------------------
print("\n=== Метрики на тестовой выборке ===")
model.classification_report(X_test, y_test, "Тестовая выборка")

# ------------------------------
# 3. ROC-AUC и ROC-кривая
# ------------------------------
# Получаем вероятности принадлежности к классу 1
y_proba = model.forward(X_test)

auc = roc_auc_score(y_test, y_proba)
fpr, tpr, thresholds = roc_curve(y_test, y_proba)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, linewidth=2, label=f'ROC-кривая (AUC = {auc:.3f})')
plt.plot([0, 1], [0, 1], 'k--', label='Случайный классификатор')
plt.xlabel('False Positive Rate (1 - специфичность)')
plt.ylabel('True Positive Rate (чувствительность)')
plt.title('ROC-кривая перцептрона')
plt.legend()
plt.grid(True)
plt.show()

# ------------------------------
# 4. Анализ ошибок: визуализация неправильно классифицированных точек
# ------------------------------
y_pred = model.predict(X_test)
errors = (y_pred != y_test)
X_errors = X_test[errors]
y_true_errors = y_test[errors]

print(f"\nВсего ошибок на тестовой выборке: {np.sum(errors)} из {len(y_test)} ({100*np.sum(errors)/len(y_test):.1f}%)")

# График с разделяющей границей и подсветкой ошибок
plt.figure(figsize=(10, 8))

# Верно классифицированные точки (полупрозрачные)
plt.scatter(X_test[y_test==0, 0], X_test[y_test==0, 1],c='lightcoral', alpha=0.3, label='Класс 0 (верно)')
plt.scatter(X_test[y_test==1, 0], X_test[y_test==1, 1],c='lightblue', alpha=0.3, label='Класс 1 (верно)')

# Ошибочные точки (обводка)
# Ошибки: предсказан 1, а должен быть 0
mask_fp = errors & (y_test == 0)
plt.scatter(X_test[mask_fp, 0], X_test[mask_fp, 1],
            facecolors='none', edgecolors='red', s=120, linewidths=2,
            label='Ошибка: предсказан 1, но класс 0')

# Ошибки: предсказан 0, а должен быть 1
mask_fn = errors & (y_test == 1)
plt.scatter(X_test[mask_fn, 0], X_test[mask_fn, 1],
            facecolors='none', edgecolors='blue', s=120, linewidths=2,
            label='Ошибка: предсказан 0, но класс 1')

# Разделяющая граница (прямая w0*x1 + w1*x2 + b = 0)
x1_min, x1_max = X_test[:, 0].min() - 0.5, X_test[:, 0].max() + 0.5
x1_grid = np.linspace(x1_min, x1_max, 100)
if np.abs(model.w[1]) > 1e-6:
    x2_grid = -(model.w[0] * x1_grid + model.b) / model.w[1]
    plt.plot(x1_grid, x2_grid, 'k--', linewidth=2, label='Разделяющая граница')
else:
    x_const = -model.b / model.w[0] if model.w[0] != 0 else 0
    plt.axvline(x=x_const, color='k', linestyle='--', label='Разделяющая граница')

plt.xlabel('Признак 1 (стандартизованный)')
plt.ylabel('Признак 2 (стандартизованный)')
plt.title('Анализ ошибок классификации')
plt.legend()
plt.grid(True)
plt.show()