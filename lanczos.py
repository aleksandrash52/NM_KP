# Метод Ланцоша для вещественных симметричных разреженных матриц.
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
import csv
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
from scipy import sparse
from scipy.linalg import eigh_tridiagonal


def lanczos(A, k=3, limit=500, eps=1e-8, seed=42):
    # Ищем k наименьших значений. Столбцы X - собственные векторы.
    if np.iscomplexobj(A):
        raise ValueError("Матрица должна быть вещественной")
    A = sparse.csr_matrix(A, dtype=float)
    n = A.shape[0]
    if A.shape != (n, n) or (A != A.T).nnz or not np.isfinite(A.data).all():
        raise ValueError("Нужна симметричная матрица с конечными элементами")
    limit = min(limit, n)
    if not 1 <= k <= limit or not eps > 0:
        raise ValueError("Проверьте k, число шагов и точность")

    # Каждая строка Q хранит один вектор базиса Крылова
    Q = np.empty((limit, n))
    alpha = np.empty(limit)
    beta = np.empty(limit)
    q = np.random.default_rng(seed).normal(size=n)
    Q[0] = q / np.linalg.norm(q)
    history = []
    threshold = 50 * np.finfo(float).eps * sparse.linalg.norm(A, np.inf)

    for j in range(limit):
        m = j + 1
        z = A @ Q[j]
        if j > 0:
            z -= beta[j-1] * Q[j-1]
        alpha[j] = Q[j] @ z
        z -= alpha[j] * Q[j]

        # Повторно ортогонализуем относительно всех построенных векторов
        B = Q[:m]
        for _ in range(2):
            z -= (B @ z) @ B
        beta[j] = np.linalg.norm(z)
        stop = beta[j] <= threshold or m == limit

        if m < k and stop:
            raise RuntimeError("Размерность подпространства меньше k")
        if m >= k and (m == k or m % 5 == 0 or stop):
            # Решаем вспомогательную задачу для трехдиагональной T
            values, Y = eigh_tridiagonal(alpha[:m], beta[:j],
                                         select="i", select_range=(0, k-1))
            # Возвращаемся к исходному пространству и проверяем Ax = lambda*x
            X = B.T @ Y
            residuals = np.linalg.norm(A @ X - X * values, axis=0)
            history.append((m, *values, *residuals))
            if residuals.max() <= eps or stop:
                return values, X, residuals, np.array(history)
        Q[m] = z / beta[j]


def matrix(s):
    # Дискретный оператор -u_xx - sqrt(2)*u_yy при шаге 1.
    # На границе u = 0, внутри s*s узлов.
    D = sparse.diags([-1., 2., -1.], [-1, 0, 1], shape=(s, s))
    I = sparse.eye(s)
    return (sparse.kron(I, D, format="csr") +
            np.sqrt(2) * sparse.kron(D, I, format="csr"))


def exact(s, k):
    angles = np.arange(1, s+1) * np.pi / (s+1)
    d = 4 * np.sin(angles / 2)**2
    spectrum = d[None, :] + np.sqrt(2) * d[:, None]
    ids = np.argsort(spectrum.ravel())[:k]
    vectors = []
    for index in ids:
        y, x = divmod(index, s)
        v = np.outer(np.sin((y+1)*angles), np.sin((x+1)*angles))
        vectors.append(v.ravel() / np.linalg.norm(v))
    return spectrum.ravel()[ids], np.column_stack(vectors)


def table(path, header, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file, delimiter=";")
        writer.writerow(header)
        writer.writerows(rows)


def plots(folder, s, X, V, history):
    k = X.shape[1]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for i in range(k):
        axes[0].plot(history[:, 0], history[:, 1+i], label=f"λ{i+1}")
        axes[1].plot(history[:, 0], history[:, 1+k+i], label=f"Вектор {i+1}")
    for ax, title in zip(axes, ["Приближения собственных значений", "Невязка ‖Ax − λx‖₂"]):
        ax.set(title=title, xlabel="Шаг Ланцоша", yscale="log")
        ax.grid(alpha=0.25)
        ax.legend()
    fig.savefig(folder / "convergence.png", dpi=180)

    fig, axes = plt.subplots(k, 3, figsize=(10, 3*k), layout="constrained", squeeze=False)
    for i in range(k):
        v, x = V[:, i], X[:, i]
        bound = max(abs(v).max(), abs(x).max())
        for j, data in enumerate((v, x, abs(v-x))):
            ax = axes[i, j]
            options = dict(cmap="coolwarm", vmin=-bound, vmax=bound) if j < 2 else dict(cmap="viridis", vmin=0)
            pic = ax.imshow(data.reshape(s, s), origin="lower", **options)
            ax.set_title(["Точный", "Метод Ланцоша", "Модуль ошибки"][j] + f", №{i+1}")
            fig.colorbar(pic, ax=ax, shrink=0.8)
    fig.savefig(folder / "vectors.png", dpi=160)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", nargs="+", type=int, default=[16, 32, 64, 100])
    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument("--limit", type=int, default=650)
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()
    folder = Path("results")
    folder.mkdir(exist_ok=True)
    k = 3
    summary, pairs = [], []
    sizes = sorted(set(args.sizes))
    for s in sizes:
        if s < 2:
            parser.error("Размер сетки должен быть не меньше 2")
        A = matrix(s)
        start = perf_counter()
        values, X, r, history = lanczos(A, k, args.limit, args.eps)
        elapsed = perf_counter() - start
        ref, V = exact(s, k)
        # Векторы x и -x равноправны, согласуем знаки перед сравнением
        X[:, (X * V).sum(axis=0) < 0] *= -1
        errors = np.linalg.norm(X - V, axis=0)
        orth = np.linalg.norm(X.T @ X - np.eye(k))
        steps = int(history[-1, 0])
        status = "да" if r.max() <= args.eps else "нет"
        print(f"\nN={s*s}, ненулевых={A.nnz}, шагов={steps}, время={elapsed:.4f} с, точность достигнута: {status}")
        print(" i     Ланцош          Точное        Ошибка lambda  Ошибка x    Невязка")
        for i in range(k):
            row = [s*s, i+1, values[i], ref[i], abs(values[i]-ref[i]), errors[i], r[i]]
            pairs.append(row)
            print(f"{i+1:2}  {values[i]:14.10f}  {ref[i]:14.10f}  {row[4]:.3e}   {errors[i]:.3e}   {r[i]:.3e}")
        summary.append([s, s*s, A.nnz, steps, elapsed, r.max(), orth, args.eps, status])
        table(folder / f"history_{s}.csv", ["Шаг","λ1","λ2","λ3","r1","r2","r3"], history)
        np.savez(folder / f"pairs_{s}.npz", values=values, vectors=X)
        if s == sizes[-1]:
            plots(folder, s, X, V, history)

    table(folder / "summary.csv", ["Сторона","N","Ненулевых","Шаги","Время, с","Макс. невязка","Норма Фробениуса XᵀX-I","Допуск","Сходимость"], summary)
    table(folder / "pairs.csv", ["N","Номер","Ланцош","Точное","Ошибка λ","Ошибка вектора","Невязка"], pairs)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, col, label in zip(axes, [3, 4], ["Число шагов", "Время расчёта, с"]):
        ax.plot([row[1] for row in summary], [row[col] for row in summary], "o-")
        ax.set(xlabel="Размерность матрицы N", ylabel=label)
        ax.grid(alpha=0.3)
    fig.savefig(folder / "sizes.png", dpi=180)
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()

