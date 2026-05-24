import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

# -------------------------------------- Генерация и подготовка данных -------------------------------------- #
def generate_and_prepare_data(random_state=42):
    # Генерация данных
    X, y = make_classification(
        n_samples=500,              # всего точек
        n_features=2,               # два числовых признака
        n_redundant=0,              # без избыточных признаков
        n_informative=2,            # оба признака информативны
        random_state=random_state,  # фиксированный seed
        n_clusters_per_class=1      # по одному облаку на класс
    )
    # Стратифицированное разделение на обучающую (70%) и тестовую (30%) выборки
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=random_state, stratify=y
    )
    # Стандартизация признаков (Z-score)
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    X_train = (X_train - mean) / std
    X_test = (X_test - mean) / std   # используем параметры обучения
    # Тестовая выборка для валидации
    X_val, y_val = X_test, y_test
    return X_train, X_test, y_train, y_test, X_val, y_val

# -------------------------------------- Реализация перцептрона -------------------------------------- #
class Perceptron:
    def __init__(self, n_features, learning_rate=0.1, n_epochs=100, batch_size=32):
        # Инициализация параметров
        self.lr = learning_rate
        self.epochs = n_epochs
        self.batch_size = batch_size
        # Инициализация весов небольшими случайными числами (по умолчанию)
        self.w = np.random.randn(n_features) * 0.01
        self.b = 0.0
        # Хранение истории потерь
        self.train_loss_history = []
        self.val_loss_history = []

    # Сигмоида
    def _sigmoid(self, z):
        z = np.clip(z, -500, 500) # ограничение для избежания переполнения
        return 1 / (1 + np.exp(-z))
    
    # Прямой проход: вычисление предсказаний
    def forward(self, X):
        z = np.dot(X, self.w) + self.b   # линейная комбинация
        return self._sigmoid(z)          # вероятность
    
    # Предсказание класса по вероятности
    def predict(self, X):
        probs = self.forward(X)
        return (probs >= 0.5).astype(int)
    
    # Среднее значение бинарной кросс-энтропии
    def compute_loss(self, y_true, y_pred):
        eps = 1e-12 # малая константа для численной устойчивости
        y_pred = np.clip(y_pred, eps, 1 - eps)
        loss = -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))
        return loss
    
    ##### Метрики качества
    # Accuracy (доля правильных ответов)
    def accuracy(self, X, y):
        y_pred = self.predict(X)
        return np.mean(y_pred == y)
    # Precision (точность: штраф ложноположительных ответов)
    def precision(self, X, y):
        y_pred = self.predict(X)
        tp = np.sum((y_pred == 1) & (y == 1))
        fp = np.sum((y_pred == 1) & (y == 0))
        return tp / (tp + fp) if (tp + fp) > 0 else 0.0
    # Recall (полнота: штраф ложноотрицательных ответов)
    def recall(self, X, y):
        y_pred = self.predict(X)
        tp = np.sum((y_pred == 1) & (y == 1))
        fn = np.sum((y_pred == 0) & (y == 1))
        return tp / (tp + fn) if (tp + fn) > 0 else 0.0
    # F1-score (гармоническое среднее)
    def f1_score(self, X, y):
        p = self.precision(X, y)
        r = self.recall(X, y)
        return 2 * p * r / (p + r) if (p + r) > 0 else 0.0

    def classification_report(self, X, y, dataset_name="Выборка"):
        acc = self.accuracy(X, y)
        prec = self.precision(X, y)
        rec = self.recall(X, y)
        f1 = self.f1_score(X, y)
        print(f"\n--- {dataset_name} ---")
        print(f"Accuracy:  {acc:.4f}")
        print(f"Precision: {prec:.4f}")
        print(f"Recall:    {rec:.4f}")
        print(f"F1-score:  {f1:.4f}")
    
    # Обучение модели с мини-батчами
    def fit(self, X_train, y_train, X_val, y_val):
        n_samples = X_train.shape[0]
        
        for epoch in range(self.epochs):
            # Перемешивание данных перед каждой эпохой
            indices = np.random.permutation(n_samples)
            X_shuffled = X_train[indices]
            y_shuffled = y_train[indices]
            
            # mini-batch SGD
            for start in range(0, n_samples, self.batch_size):
                end = min(start + self.batch_size, n_samples)
                X_batch = X_shuffled[start:end]
                y_batch = y_shuffled[start:end]
                
                # Прямой проход
                y_pred = self.forward(X_batch)
                
                # Градиенты
                error = y_pred - y_batch
                dw = (1 / X_batch.shape[0]) * np.dot(X_batch.T, error)
                db = (1 / X_batch.shape[0]) * np.sum(error)
                
                # Обновление параметров
                self.w -= self.lr * dw
                self.b -= self.lr * db
            
            # ----- Сохранение потерь -----
            # Потери на обучающей выборке
            train_pred = self.forward(X_train)
            train_loss = self.compute_loss(y_train, train_pred)
            self.train_loss_history.append(train_loss)
            
            # Потери на валидационной выборке
            val_pred = self.forward(X_val)
            val_loss = self.compute_loss(y_val, val_pred)
            self.val_loss_history.append(val_loss)
        
        return self