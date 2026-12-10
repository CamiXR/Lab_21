# Шаг 1. Разделите данные на три части
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

df = pd.read_csv('robots.csv')
X = df.drop(columns='service')
y = df['service']
X_tmp, X_test, y_tmp, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(
    X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=42)
print('Размеры:', len(X_train), len(X_val), len(X_test))

# Шаг 2. Сравните кандидатов
models = {
    'tree': DecisionTreeClassifier(max_depth=3, random_state=42),
    'forest_20': RandomForestClassifier(n_estimators=20,
        max_depth=3, random_state=42),
    'forest_80': RandomForestClassifier(n_estimators=80,
        max_depth=6, random_state=42),
    'forest_10': RandomForestClassifier(n_estimators=10, #Задание 1
        max_depth=2, random_state=42)}
scores = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    scores[name] = accuracy_score(y_val, model.predict(X_val))
    print(name, round(scores[name], 3))
best = max(scores, key=scores.get)
print('Выбран:', best)
print('Test:', round(accuracy_score(y_test,
    models[best].predict(X_test)), 3))

# Задание 2
for depth in [2, None]:
    forest = RandomForestClassifier(n_estimators=50, max_depth=depth,
                                    random_state=42)
    forest.fit(X_train, y_train)

    train_acc = accuracy_score(y_train, forest.predict(X_train))
    val_acc = accuracy_score(y_val, forest.predict(X_val))

    print(f'depth={depth}: train={train_acc:.3f}  val={val_acc:.3f}  '
          f'разница={train_acc - val_acc:.3f}')


# Шаг 3. Посмотрите важность признаков
forest = models['forest_80']
importance = pd.Series(forest.feature_importances_, index=X.columns)
print(importance.sort_values(ascending=False))
print('Сумма:', round(importance.sum(), 3))
importance.sort_values().plot.barh(color='teal')
plt.xlabel('Importance')
plt.tight_layout()
plt.savefig('importance.png', dpi=140)
plt.close()

# Задание 3. Самый неважный признак
importances = pd.Series(forest.feature_importances_, index=X.columns)
worst = importances.idxmin()          # имя признака с наименьшей важностью
print('Удаляем признак:', worst)

X_train2 = X_train.drop(columns=[worst])
X_val2 = X_val.drop(columns=[worst])

forest_new = RandomForestClassifier(n_estimators=80, max_depth=6, random_state=42)
forest_new.fit(X_train2, y_train)

print('validation forest_80:',
      round(accuracy_score(y_val, forest.predict(X_val)), 3))
print('validation без признака', worst, ':',
      round(accuracy_score(y_val, forest_new.predict(X_val2)), 3))

# Мини-челлендж: лес из 1 дерева — вырожденный случай
print('\nМини-челлендж: n_estimators от 1 до 100, max_depth=None')
for n in [1, 2, 5, 10, 50, 100]:
    f = RandomForestClassifier(n_estimators=n, max_depth=None,
                               random_state=42)
    f.fit(X_train, y_train)
    tr = accuracy_score(y_train, f.predict(X_train))
    va = accuracy_score(y_val, f.predict(X_val))
    print(f'n={n:>3}: train={tr:.3f}  val={va:.3f}  gap={tr - va:.3f}')
