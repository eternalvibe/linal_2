import numpy as np
import matplotlib.pyplot as plt
from perceptron import Perceptron, generate_and_prepare_data

# -------------------------------------- Запуск -------------------------------------- #
# Данные
X_train, X_test, y_train, y_test, X_val, y_val = generate_and_prepare_data(random_state=42)
# Параметры
LEARNING_RATE = 0.1
EPOCHS = 100
BATCH_SIZE = 32
# Создание и обучение модели
model = Perceptron(n_features=2, learning_rate=LEARNING_RATE,n_epochs=EPOCHS, batch_size=BATCH_SIZE)
model.fit(X_train, y_train, X_val, y_val)
# Расчёт метрик
model.classification_report(X_train, y_train, "Обучающая выборка")
model.classification_report(X_test, y_test, "Тестовая выборка")

# -------------------------------------- Визуализация -------------------------------------- #
# График изменения функции потерь
plt.figure(figsize=(10, 5))
plt.plot(range(1, EPOCHS+1), model.train_loss_history, label='Train loss')
plt.plot(range(1, EPOCHS+1), model.val_loss_history, label='Validation loss')
plt.xlabel('Эпоха')
plt.ylabel('Потери (BCE)')
plt.title('Кривые обучения')
plt.legend()
plt.grid(True)
plt.show()
### Разделяющая граница: w0*x1 + w1*x2 + b = 0
plt.figure(figsize=(8, 6))
# Отрисовка точек обучающей выборки
plt.scatter(X_train[y_train==0, 0], X_train[y_train==0, 1], c='red', label='Класс 0', alpha=0.6)
plt.scatter(X_train[y_train==1, 0], X_train[y_train==1, 1], c='blue', label='Класс 1', alpha=0.6)
# Построение разделяющей прямой
x1_min, x1_max = X_train[:, 0].min() - 0.5, X_train[:, 0].max() + 0.5
x1_grid = np.linspace(x1_min, x1_max, 100)
# x2 = -(w[0]*x1 + b)/w[1] при w[1]!=0
if np.abs(model.w[1]) > 1e-6:
    x2_grid = -(model.w[0] * x1_grid + model.b) / model.w[1]
    plt.plot(x1_grid, x2_grid, 'k--', label='Разделяющая граница')
else:
    # Если w[1] почти ноль, граница вертикальна
    x_const = -model.b / model.w[0] if model.w[0] != 0 else 0
    plt.axvline(x=x_const, color='k', linestyle='--', label='Разделяющая граница')
plt.xlabel('Признак 1')
plt.ylabel('Признак 2')
plt.title('Разделяющая граница перцептрона')
plt.legend()
plt.grid(True)
plt.show()