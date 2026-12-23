from pathlib import Path
import numpy as np
from numpy.linalg import norm
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import PchipInterpolator

# Читаем запись KSP. Номера строк считаем с нуля, без заголовка.
folder = Path(__file__).parent
data = pd.read_csv(folder.parent / "data" / "flight_20261223_152808.csv", sep=";")
parts = [(9, 532), (738, 980), (981, 1623)]  # Взлёт, перелёт, орбита Муны.

def solve(d, mu, R, B):
    # Состояние ракеты Y = [x, y, z, vx, vy, vz, масса]. Единицы СИ.
    Y = d.iloc[0][["x","y","z","vx","vy","vz","mass_kg"]].to_numpy(dtype=float)
    t = d.met_s.to_numpy() - d.met_s.iloc[0]
    times, states = [0.0], [Y]

    # Тяга вдоль оси ракеты. Расход топлива q = F / (g₀ Isp).
    thrust = d.thrust_N.to_numpy()
    force = thrust[:, None] * d[["dir_x","dir_y","dir_z"]].to_numpy()
    flow = thrust / (9.80665 * d.isp_s.to_numpy())
    mass, stage = d.mass_kg.to_numpy(), d.stage.to_numpy()

    # Система ОДУ: dr/dt = v, dv/dt = a, dm/dt = -q.
    def rhs(y, F, q):
        r, v, m = y[:3], y[3:6], y[6]
        h = norm(r) - R
        a = -mu*r/norm(r)**3 + F/m  # Притяжение и тяга.
        if B and h < 70000:
            rho = 1.225 * np.exp(-h/5000)  # Плотность воздуха.
            a -= rho*B*norm(v)*v/(2*m)     # Сопротивление неподвижного воздуха.
        return np.r_[v, a, -q]

    for i, gap in enumerate(np.diff(t)):
        # Усредняем тягу и расход между соседними замерами.
        F = (force[i] + force[i+1])/2
        q = (flow[i] + flow[i+1])/2
        steps = int(np.ceil(gap/5))  # Шаг не больше 5 игровых секунд.
        dt = gap/steps
        for j in range(steps):
            # Метод Рунге — Кутты 4-го порядка.
            k1 = rhs(Y, F, q)
            k2 = rhs(Y + dt*k1/2, F, q)
            k3 = rhs(Y + dt*k2/2, F, q)
            k4 = rhs(Y + dt*k3, F, q)
            Y = Y + dt*(k1 + 2*k2 + 2*k3 + k4)/6
            times.append(t[i] + (j+1)*dt)
            states.append(Y)
        # Отделение ступени: из скачка массы вычитаем уже учтённое топливо.
        if stage[i] != stage[i+1]:
            Y[6] -= mass[i] - mass[i+1] - q*gap
    return t, np.array(times), np.array(states)

def plot(title, xlabel, ylabel, model, ksp, radius=0):
    fig, ax = plt.subplots()
    ax.plot(*model, label="Математическая модель")
    ax.plot(*ksp, "--", label="KSP")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2)
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    if radius:
        ax.add_patch(plt.Circle((0, 0), radius, color="lightgray"))
        ax.set_aspect("equal", adjustable="datalim")
    fig.savefig(folder.parent / "graphs" / (title + ".png"), dpi=160, bbox_inches="tight")
    plt.close(fig)

def draw(n, d):
    # μ = GM и радиус тела. B = Cx*S подобрано ранее по высоте взлёта.
    mu, R = (6.513839752e10, 200000) if n == 3 else (3.5316e12, 600000)
    t, T, Y = solve(d, mu, R, 25 if n == 1 else 0)

    # Между замерами KSP проводим плавную линию только для графиков.
    grid = np.linspace(0, t[-1], 5000)
    def series(title, label, model, obs):
        curve = PchipInterpolator(t, obs)(grid)
        plot(title, "Время, с", label, (T, model), (grid, curve))

    body = "Муны" if n == 3 else "Кербина"
    series(f"{n}.1 Высота над поверхностью {body}", "Высота, км",
           (norm(Y[:,:3], axis=1)-R)/1000, d.altitude_m/1000)
    series(f"{n}.2 Скорость относительно {body}", "Скорость, м/с",
           norm(Y[:,3:6], axis=1), d.speed_m_s)
    if n == 1:
        series("1.3 Масса ракеты", "Масса, т", Y[:,6]/1000, d.mass_kg/1000)
        return

    # Проекция траектории на плоскость орбиты. Ось X направлена вдоль радиуса.
    p = d[["x","y","z"]].to_numpy()
    v = d[["vx","vy","vz"]].to_numpy()
    j = 0 if n == 2 else -1
    x = p[j]/norm(p[j])
    y = v[j] - (v[j] @ x)*x  # Поперечная составляющая скорости.
    axes = np.column_stack((x, y/norm(y)))/1000
    obs, model = p @ axes, Y[:,:3] @ axes
    if n == 2:
        curve = PchipInterpolator(t, obs)(grid)
        plot("2.3 Перелёт к Муне", "X, км", "Y, км", model.T, curve.T, R/1000)
    else:
        # После торможения замыкаем орбиту KSP по полярному углу.
        k = np.flatnonzero(d.thrust_N.to_numpy() > 0)[-1] + 1
        obs, model = obs[k:], model[T >= t[k]]
        angle = np.arctan2(obs[:,1], obs[:,0])
        order = np.argsort(angle)
        a, r = angle[order], norm(obs, axis=1)[order]
        phi = np.linspace(-np.pi, np.pi, 1500)
        radius = PchipInterpolator(np.r_[a-2*np.pi,a,a+2*np.pi], np.tile(r,3))(phi)
        curve = (radius*np.cos(phi), radius*np.sin(phi))
        plot("3.3 Орбита вокруг Муны", "X, км", "Y, км", model.T, curve, R/1000)

if __name__ == "__main__":
    for n, (first, last) in enumerate(parts, 1):
        draw(n, data.loc[first:last])
