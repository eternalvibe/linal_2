import numpy as np
from sklearn.model_selection import StratifiedKFold
from perceptron import Perceptron, generate_and_prepare_data

# ------------------------------
# 1. Загрузка данных
# ------------------------------
X_train, X_test, y_train, y_test, X_val, y_val = generate_and_prepare_data(random_state=42)

# Только обучающая выборка для кросс-валидации
print(f"Размер обучающей выборки: {len(X_train)}")
print(f"Размер тестовой выборки: {len(X_test)}")

# ------------------------------
# 2. Параметры для перебора
# ------------------------------
learning_rates = [0.001, 0.01, 0.1, 0.5]
batch_sizes = [16, 32, 64, 128]

# Фиксированные параметры
n_epochs = 100

# Результаты будем хранить в списке
results = []

# ------------------------------
# 3. 5-кратная кросс-валидация
# ------------------------------
n_folds = 5
skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)

print("\n=== Кросс-валидация (5 folds) ===\n")
for lr in learning_rates:
    for batch_size in batch_sizes:
        fold_accuracies = []
        print(f"Параметры: lr={lr}, batch_size={batch_size}")
        
        for fold, (train_idx, val_idx) in enumerate(skf.split(X_train, y_train)):
            X_tr_fold = X_train[train_idx]
            y_tr_fold = y_train[train_idx]
            X_val_fold = X_train[val_idx]
            y_val_fold = y_train[val_idx]
            
            # Создаём и обучаем модель
            model = Perceptron(
                n_features=2,
                learning_rate=lr,
                n_epochs=n_epochs,
                batch_size=batch_size
            )
            model.fit(X_tr_fold, y_tr_fold, X_val_fold, y_val_fold)
            
            # Оцениваем на валидационном фолде (accuracy)
            acc = model.accuracy(X_val_fold, y_val_fold)
            fold_accuracies.append(acc)
        
        mean_acc = np.mean(fold_accuracies)
        std_acc = np.std(fold_accuracies)
        results.append({
            'lr': lr,
            'batch_size': batch_size,
            'mean_acc': mean_acc,
            'std_acc': std_acc,
            'fold_accuracies': fold_accuracies
        })
        print(f"  Средняя точность: {mean_acc:.4f} ± {std_acc:.4f}\n")

# ------------------------------
# 4. Выбор лучших гиперпараметров
# ------------------------------
best = max(results, key=lambda x: x['mean_acc'])
print("=== Лучшие гиперпараметры ===")
print(f"learning_rate = {best['lr']}")
print(f"batch_size = {best['batch_size']}")
print(f"Средняя точность (CV): {best['mean_acc']:.4f} ± {best['std_acc']:.4f}")

# ------------------------------
# 5. Обучение финальной модели на всех обучающих данных
# ------------------------------
print("\n=== Обучение финальной модели на всех обучающих данных ===")
final_model = Perceptron(
    n_features=2,
    learning_rate=best['lr'],
    n_epochs=n_epochs,
    batch_size=best['batch_size']
)
final_model.fit(X_train, y_train, X_test, y_test)  # используем тест как валидацию для мониторинга

# Оценка на тестовой выборке
test_acc = final_model.accuracy(X_test, y_test)
print(f"Точность на тестовой выборке: {test_acc:.4f}")

# Дополнительно: вывод всех результатов в виде таблицы
print("\n=== Полные результаты кросс-валидации ===")
print(f"{'lr':>8} | {'batch':>6} | {'mean_acc':>10} | {'std_acc':>8}")
print("-" * 42)
for res in results:
    print(f"{res['lr']:8.3f} | {res['batch_size']:6} | {res['mean_acc']:10.4f} | {res['std_acc']:8.4f}")