"""Проверка чисел из таблиц 2 и 3 отчёта по тому же файлу KSP."""
import numpy as np
from numpy.linalg import norm
from flight_legend import data, parts, solve


# Формула (9). Среднеквадратичная ошибка в единицах исходной величины.
def rmse(model, ksp):
    return np.sqrt(np.mean((model - ksp) ** 2))


# Формула (10). По координатам и скорости находим большую полуось и период.
def orbit(y, mu):
    r = norm(y[:3])
    v = norm(y[3:6])
    a = 1 / (2/r - v**2/mu)
    period = 2*np.pi * np.sqrt(a**3 / mu)
    return a/1000, period


for n, (first, last) in enumerate(parts, 1):
    d = data.loc[first:last]
    mu, R = (6.513839752e10, 200000) if n == 3 else (3.5316e12, 600000)
    t, T, Y = solve(d, mu, R, 25 if n == 1 else 0)

    # Для каждого замера выбираем соответствующий момент из решения.
    idx = [np.argmin(abs(T - time)) for time in t]
    assert np.allclose(T[idx], t, atol=1e-6, rtol=0)
    height = norm(Y[idx, :3], axis=1) - R
    speed = norm(Y[idx, 3:6], axis=1)
    print(f"Этап {n}. Ошибка высоты {rmse(height, d.altitude_m)/1000:.2f} км, "
          f"скорости {rmse(speed, d.speed_m_s):.2f} м/с.")

    ksp = d.iloc[-1][["x", "y", "z", "vx", "vy", "vz"]].to_numpy(dtype=float)
    if n == 2:
        print(f"Расстояние между конечными положениями {norm(Y[-1,:3] - ksp[:3])/1000:.2f} км.")
    if n == 3:
        a1, p1 = orbit(ksp, mu)
        a2, p2 = orbit(Y[-1], mu)
        print(f"KSP. Большая полуось {a1:.2f} км, период {p1:.2f} с.")
        print(f"Модель. Большая полуось {a2:.2f} км, период {p2:.2f} с.")
        print(f"Разность периодов {abs(p2-p1):.2f} с ({100*abs(p2-p1)/p1:.2f} %).")
