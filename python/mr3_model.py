"""Расчёт упрощённой модели MR-3 (исходные уравнения сохранены)."""
import argparse
import io
import json
import math
import os
import numpy as np
import pandas as pd

# Зависимости: стандартные модули отвечают за аргументы, файлы и математику;
# NumPy/Pandas используются для массивов, таблиц телеметрии и численных расчётов.
# ----------------------------- константы Кербина ------------------------------
G0 = 9.80665                 # м/с2, стандартное ускорение (для Isp)
MU = 3.5316e12               # м3/с2, гравитационный параметр Кербина
R_K = 600e3                  # м, радиус Кербина
T_ROT = 21549.425           # с, сидерический период вращения Кербина (KSP Wiki)
OMEGA = 2 * math.pi / T_ROT  # рад/с


# Геометрические и физические параметры Кербина. Все величины заданы в СИ;
# OMEGA переводит период вращения планеты в угловую скорость.
# ----------------------------- загрузка данных --------------------------------
# ЭТАП 1. Чтение телеметрии.
# Поддерживаются обычный CSV и Excel-файл, где CSV-текст помещён в первый столбец.
# Время приводится к единой шкале t: предпочтительно игровое UT относительно старта,
# иначе используется уже подготовленный столбец t_s.
def load_flight(path):
    """CSV от mr3_flight.py или xlsx, в котором CSV вставлен в один столбец."""
    if str(path).lower().endswith((".xlsx", ".xls")):
        raw = pd.read_excel(path, header=None)
        text = "\n".join(raw.iloc[:, 0].astype(str).str.strip())
        df = pd.read_csv(io.StringIO(text))
    else:
        df = pd.read_csv(path)
    # ось времени по игровому UT: MET при ускорении времени отстаёт до 8 с
    df["t"] = (df["ut"] - df["ut"].iloc[0]) if "ut" in df.columns else df["t_s"]
    return df


# ----------------------------- события полёта ---------------------------------
# ЭТАП 2. Извлечение опорных событий полёта из телеметрии.
# По тяге определяется отсечка двигателя, по скачкам массы — отделения,
# максимуму высоты — апогей, а по позднему участку тяги — работа ТДУ.
# Результат ev содержит времена, массы и параметры, которыми управляет симуляция.
def find_events(df):
    t = df["t"].values
    thr = df["thrust_N"].values
    i = 0
    while i < len(df) and thr[i] > 1000:
        i += 1
    ib = i - 1                                   # индекс последней записи, где двигатель ещё работал
    ev = {"t_beco": float(t[i]) if i < len(t) else float(t[ib])}
    # скачки массы: отделение ступени и сброс башни
    dm = df["mass_kg"].diff()                   # изменение массы между соседними отсчётами, кг
    after = df[(df.t > t[ib]) & (df.t < t[ib] + 30) & (dm < -100)]
    ev["t_sep"] = float(after.t.iloc[0]) - 0.15
    ev["m_sep"] = float(after.mass_kg.iloc[0])
    ev["t_tower"] = float(after.t.iloc[1]) - 0.14
    ev["m_tower"] = float(after.mass_kg.iloc[1])
    ev["m_beco"] = float(df.mass_kg[ib + 1]) if ib + 1 < len(df) else float(df.mass_kg[ib])
    # апогей по данным
    ia = int(df.altitude_m.idxmax())             # индекс отсчёта с максимальной высотой (апогей)
    ev["t_apo"] = float(t[ia]); ev["h_apo"] = float(df.altitude_m[ia]); ev["dr_apo"] = float(df.downrange_m[ia])
    # ТДУ
    late = df[(df.t > t[ib] + 10) & (df.thrust_N > 1000)]
    ev["t_r0"], ev["t_r1"] = float(late.t.iloc[0]), float(late.t.iloc[-1])
    ev["F_retro"] = float(late.thrust_N.median())
    ev["isp_retro"] = float(late.isp_s.median())
    j0 = late.index[0] - 1
    j1 = late.index[-1] + 1
    ev["m_r0"], ev["m_r1"] = float(df.mass_kg[j0]), float(df.mass_kg[j1])
    jet = df[(df.t > ev["t_r1"]) & (df.t < ev["t_r1"] + 30) & (dm < -30)]
    ev["t_rjet"] = float(jet.t.iloc[0]) - 0.1
    ev["m_cap"] = float(df.mass_kg.iloc[-1])
    ev["t_end"] = float(t[-1]); ev["h_end"] = float(df.altitude_m.iloc[-1]); ev["dr_end"] = float(df.downrange_m.iloc[-1])
    return ev


# ----------------------------- идентификация среды ----------------------------
# Численная аппроксимация табличной зависимости кусочно-линейными базисными функциями.
# Для каждого узла строится «шапочная» функция; коэффициенты находятся методом МНК.
def _hat_fit(x, y, nodes):
    """МНК по кусочно-линейному базису (по узлам nodes)."""
    nodes = np.asarray(nodes, float)
    A = np.zeros((len(x), len(nodes)))
    for k in range(len(nodes)):
        e = np.zeros(len(nodes)); e[k] = 1.0
        A[:, k] = np.interp(x, nodes, e)
    sol, *_ = np.linalg.lstsq(A, y, rcond=None)
    return sol


# ЭТАП 3. Восстановление свойств атмосферы и аэродинамики по измерениям.
# Здесь телеметрия преобразуется в зависимости плотности, давления, скорости звука
# и произведения CdA от числа Маха. Это эмпирическая модель среды именно данного полёта.
def identify_environment(df, ev):
    """Таблицы ρ(h), p(h), a(h) и CdA(M) ракеты и капсулы по телеметрии KSP."""
    env = {}
    # 3.1. Плотность: из q = ρv²/2 выражаем ρ. Отбрасываются точки с малыми
    # скоростью/скоростным напором и точки выше выбранного диапазона высот.
    # плотность по скоростному напору: rho = 2 q / v^2 (v - скорость относительно воздуха)
    s = df[(df.speed_ms > 40) & (df.dynp_Pa > 50) & (df.altitude_m < 45000)]
    rho = 2 * s.dynp_Pa / s.speed_ms ** 2       # плотность воздуха ρ, кг/м³; q = ρv²/2
    nodes = np.array([0, 2500, 5000, 7500, 10000, 15000, 20000, 30000, 40000])
    ln_rho = _hat_fit(s.altitude_m.values, np.log(rho.values), nodes)  # ln(ρ) в узлах высоты; логарифм удобен для положительной плотности
    # выше 40 км экстраполируем по наклону последнего участка 30-40 км
    slope = (ln_rho[-1] - ln_rho[-2]) / (nodes[-1] - nodes[-2])  # наклон ln(ρ) по высоте на последнем участке, 1/м
    nodes_r = np.append(nodes, [50000, 60000, 70000, 80000])
    ln_r = np.append(ln_rho, [ln_rho[-1] + slope * 1e4, ln_rho[-1] + slope * 2e4,
                              ln_rho[-1] + slope * 3e4, ln_rho[-1] + slope * 4e4])
    env["rho_h"], env["rho_ln"] = nodes_r, ln_r
    env["rho_nodes_fit"] = (nodes, np.exp(ln_rho))
    # 3.2. Давление: изменение удельного импульса двигателя связывается
    # с атмосферным давлением между заданными вакуумным и наземным Isp.
    # давление через Isp: p = (Isp_vac - Isp)/(Isp_vac - Isp_sl), атм
    a = df[(df.t < ev["t_beco"]) & (df.altitude_m < 32000)]
    p_obs = (310.0 - a.isp_s) / 45.0           # относительное давление p/p₀ из линейной зависимости Isp от давления
    pn = np.array([0, 2500, 5000, 7500, 10000, 15000, 20000, 30000])
    ln_p = np.log(np.clip(_hat_fit(a.altitude_m.values, p_obs.values, pn), 1e-4, None))  # логарифм аппроксимированного относительного давления
    pn_ext = np.append(pn, [50000, 80000])
    ln_p_ext = np.append(ln_p, [ln_p[-1] - 20000 / 5600.0, ln_p[-1] - 50000 / 5600.0])
    env["p_h"], env["p_ln"] = pn_ext, ln_p_ext
    # 3.3. Скорость звука: определяется как отношение скорости к числу Маха,
    # затем аппроксимируется по высоте.
    # скорость звука a = v / M
    m = df[(df.mach > 0.1) & (df.altitude_m < 60000)]
    an = np.array([0, 5000, 10000, 15000, 20000, 30000, 40000, 60000], float)
    a_fit = _hat_fit(m.altitude_m.values, (m.speed_ms / m.mach).values, an)  # скорость звука a = V/M, затем аппроксимация по высоте
    env["a_h"], env["a_v"] = an, a_fit
    # 3.4. Аэродинамика: CdA оценивается как сопротивление, делённое на q.
    # Отдельные выборки формируются для ракеты и возвращаемой капсулы.
    # CdA = F_drag / q по числу Маха: ракета (до отделения) и капсула (после сброса башни)
    mach_nodes = np.array([0.0, 0.3, 0.5, 0.7, 0.85, 0.95, 1.05, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0])
    def table(sel):
        sel = sel[(sel.dynp_Pa > 300)].copy()
        sel["CdA"] = sel.drag_N / sel.dynp_Pa  # эффективная площадь сопротивления Cd·A, м²: Fсопр = q·CdA
        edges = np.concatenate([[0], (mach_nodes[1:] + mach_nodes[:-1]) / 2, [10]])
        vals = []
        for k in range(len(mach_nodes)):
            b = sel[(sel.mach >= edges[k]) & (sel.mach < edges[k + 1])]
            vals.append(b.CdA.median() if len(b) >= 8 else np.nan)
        vals = pd.Series(vals).interpolate(limit_direction="both").values
        return vals
    rocket = df[(df.t < ev["t_sep"] - 0.3)]
    cap_desc = df[(df.t > ev["t_apo"]) & (df.altitude_m > 5300) & (df.speed_ms > 150)]   # до раскрытия парашютов
    env["mach_nodes"] = mach_nodes
    env["cda_rocket"] = table(rocket)
    cap = np.array(table(cap_desc), dtype=float)
    # узлы 0,85 и 0,95 в области торможения при входе дают выбросы (быстро меняется q): заменяем интерполяцией соседних
    bad = [int(np.argmin(np.abs(mach_nodes - 0.85))), int(np.argmin(np.abs(mach_nodes - 0.95)))]
    good = [k for k in range(len(mach_nodes)) if k not in bad]
    cap[bad] = np.interp(mach_nodes[bad], mach_nodes[good], cap[good])
    env["cda_cap"] = cap
    # капсула с башней и без неё в первые секунды после отделения (почти вакуум, влияние мало)
    tw = df[(df.t > ev["t_sep"] + 0.3) & (df.t < ev["t_tower"] - 0.2) & (df.dynp_Pa > 100)]
    env["cda_tower"] = float((tw.drag_N / tw.dynp_Pa).median()) if len(tw) else 1.0
    return env


# Класс-обёртка над восстановленной средой. Методы возвращают атмосферные
# параметры и CdA в текущей точке полёта. Режим simple заменяет таблицы
# экспоненциальной моделью плотности/давления и постоянными CdA.
class Env:
    """Вычислимая среда: ρ, p, a, CdA как функции высоты и числа Маха."""
    def __init__(self, env, simple=False, H=5600.0, rho0=1.225, cda_r=None, cda_c=None):
        self.e, self.simple = env, simple
        self.H, self.rho0 = H, rho0
        self.cda_r_const, self.cda_c_const = cda_r, cda_c

    def rho(self, h):
        if self.simple:
            return self.rho0 * math.exp(-max(h, 0.0) / self.H)
        e = self.e
        if h >= e["rho_h"][-1]:
            return 0.0
        return math.exp(float(np.interp(max(h, 0.0), e["rho_h"], e["rho_ln"])))

    def p(self, h):
        if self.simple:
            return math.exp(-max(h, 0.0) / self.H)
        e = self.e
        return math.exp(float(np.interp(max(h, 0.0), e["p_h"], e["p_ln"])))

    def sound(self, h):
        e = self.e
        return float(np.interp(max(h, 0.0), e["a_h"], e["a_v"]))

    def cda_rocket(self, mach):
        if self.simple:
            return self.cda_r_const
        return float(np.interp(mach, self.e["mach_nodes"], self.e["cda_rocket"]))

    def cda_cap(self, mach):
        if self.simple:
            return self.cda_c_const
        return float(np.interp(mach, self.e["mach_nodes"], self.e["cda_cap"]))


# ----------------------------- динамика полёта --------------------------------
# Параметры ракеты и двигателя. После отсечки массы и события берутся из ev,
# поэтому здесь хранятся прежде всего стартовые характеристики силовой установки.
class Craft:
    """Параметры аппарата KSP (из ангара и телеметрии)."""
    m0 = 12676.1          # кг, стартовая масса
    F_vac = 240e3         # Н, тяга Reliant в вакууме при 100% (макс. тяга двигателя)
    isp_vac = 310.0       # с
    isp_sl = 265.0        # с
    limiter = 0.85        # лимитер тяги, заданный в ангаре
    # масса и события после отсечки берутся из телеметрии (ev)


# Плавная функция перехода 0→1. Используется, чтобы сопротивление купола
# нарастало за конечное время, а не включалось скачком.
def smoothstep(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


# Определение стартовой массы и фактического лимитера тяги из первых
# телеметрических измерений. Лимитер восстанавливается с учётом текущего Isp.
def make_craft(df):
    """Параметры аппарата из телеметрии: стартовая масса и лимитер тяги (по тяге на старте)."""
    import types
    i = int(np.argmax(df.thrust_N.values > 1000))
    lim = float(df.thrust_N.iloc[i] * Craft.isp_vac / (Craft.F_vac * df.isp_s.iloc[i]))
    return types.SimpleNamespace(m0=float(df.mass_kg.iloc[0]), F_vac=Craft.F_vac, isp_vac=Craft.isp_vac,
                                 isp_sl=Craft.isp_sl, limiter=round(lim, 3))


# ЭТАП 4. Численное моделирование всей траектории.
# Состояние интегрирования включает координаты, скорость, массу и интегралы
# проекций ускорений (для разложения потерь скорости). Управление фазами полёта
# синхронизируется с событиями, извлечёнными из реальной телеметрии.
def simulate(df, ev, env, craft=Craft, simple=False, method="rk4", dt=0.02,
             chute=(2850.0, 7.0, 600.0), cda_simple=(1.7, 1.45), out_dt=0.1, h_sea=-4.5,
             lift_K=0.0, stop_at_beco=False):
    """
    Плоское движение в инерциальной системе с центром в центре Кербина.
    Состояние: x, y, vx, vy, m и накопители потерь скорости (до отсечки).
    Запуск на восток из точки (0, R), атмосфера вращается вместе с планетой.
    chute = (высота раскрытия, м; время раскрытия, с; CdA купола, м2).
    """
    E = Env(env, simple=simple, cda_r=cda_simple[0], cda_c=cda_simple[1])
    tp = df[df.t <= ev["t_beco"]]
    pt_t, pt_v = tp.t.values, tp.pitch_deg.values.copy()
    pt_v[0] = 90.0
    t_beco_model = None
    m_dry = ev["m_beco"]

    # Правая часть системы ОДУ: по текущему состоянию и фазе вычисляет
    # производные координат, скорости, массы и накопителей потерь.
    # Сначала учитываются гравитация и аэродинамика, затем тяга/подъёмная сила.
    def accel(t, s, ph):
        x, y, vx, vy, m = s[:5]
        r = math.hypot(x, y)
        ux, uy = x / r, y / r                      # вверх
        ex, ey = uy, -ux                           # на восток
        h = r - R_K
        vax, vay = OMEGA * y, -OMEGA * x           # скорость воздуха (вращение)
        wx, wy = vx - vax, vy - vay                # скорость относительно воздуха
        w = math.hypot(wx, wy)
        g = MU / r ** 2
        ax, ay = -g * ux, -g * uy
        rho = E.rho(h)                           # плотность атмосферы на текущей высоте, кг/м³
        mach = w / E.sound(h) if w > 0 else 0.0 # число Маха: скорость относительно воздуха / скорость звука
        if ph in ("ascent", "coast1"):
            cda = E.cda_rocket(mach)
        elif ph == "coast2":
            cda = env["cda_tower"] if not simple else cda_simple[1]
        else:
            cda = E.cda_cap(mach)
        if ph == "chute":
            if len(chute) == 3:       # один купол: C_xS плавно растёт от сопротивления капсулы до C_xS купола
                cda = cda + (chute[2] - cda) * smoothstep((t - t_dep[0]) / chute[1])
            else:                     # два купола (тормозной и основной): площади складываются
                cda = cda + chute[2] * smoothstep((t - t_dep[0]) / chute[1])
                if t_dep[1] is not None:
                    cda = cda + chute[5] * smoothstep((t - t_dep[1]) / chute[4])
        # Аэродинамическое сопротивление направлено против скорости относительно воздуха;
        # деление силы на массу даёт соответствующее ускорение.
        D = 0.5 * rho * cda * w * w                # сила сопротивления D = ½ρ(CdA)w², Н
        if w > 0:
            adx, ady = -D * wx / w / m, -D * wy / w / m
        else:
            adx = ady = 0.0
        ax += adx; ay += ady
        dm = 0.0; thr_a = 0.0; alx = aly = 0.0
        # На активном участке тяга зависит от атмосферного Isp и направляется
        # по заданному телеметрическому профилю тангажа. Опционально добавляется
        # нормальная подъёмная сила корпуса.
        if ph == "ascent":
            p = E.p(h)
            isp = craft.isp_vac - (craft.isp_vac - craft.isp_sl) * p  # текущий удельный импульс между вакуумным и наземным
            F = craft.limiter * craft.F_vac * isp / craft.isp_vac  # текущая тяга с учётом лимитера и падения Isp из-за давления, Н
            dm = -craft.limiter * craft.F_vac / (craft.isp_vac * G0)  # расход массы ṁ = −F/(Isp·g₀), кг/с
            th = math.radians(float(np.interp(t, pt_t, pt_v)))  # угол тангажа из телеметрии, переведённый из градусов в радианы
            dx, dy = math.sin(th) * ux + math.cos(th) * ex, math.sin(th) * uy + math.cos(th) * ey
            ax += F / m * dx; ay += F / m * dy
            thr_a = F / m
            if lift_K and w > 1.0:
                # нормальная (подъёмная) сила корпуса: L = q * K * alpha, перпендикулярно скорости
                wxh, wyh = wx / w, wy / w
                cosa = max(-1.0, min(1.0, dx * wxh + dy * wyh))
                alpha = math.acos(cosa)
                nx, ny = dx - cosa * wxh, dy - cosa * wyh
                nn = math.hypot(nx, ny)
                if nn > 1e-9:
                    Lf = 0.5 * rho * w * w * lift_K * alpha  # приближённая подъёмная сила L = q·K·α, Н
                    alx, aly = Lf / m * nx / nn, Lf / m * ny / nn
                    ax += alx; ay += aly
        # На участке тормозного двигателя ТДУ тяга направлена против
        # скорости относительно атмосферы; одновременно уменьшается масса.
        elif ph == "retro":
            F = ev["F_retro"]
            dm = -F / (ev["isp_retro"] * G0)     # массовый расход ТДУ по формуле ṁ = −F/(Isp·g₀), кг/с
            if w > 0:
                ax += -F / m * wx / w; ay += -F / m * wy / w
            thr_a = F / m
        # Проекции ускорений на направление инерциальной скорости интегрируются
        # отдельно: тяга, её полезная проекция, гравитация, сопротивление и подъёмная сила.
        # накопители потерь скорости: d|v|/dt = a . v_hat (инерциальная скорость)
        vv = math.hypot(vx, vy)                  # модуль инерциальной скорости аппарата, м/с
        vhx, vhy = vx / vv, vy / vv              # компоненты единичного вектора вдоль инерциальной скорости
        i_T = i_Tp = i_g = i_D = i_L = 0.0      # проекции ускорений: тяга, полезная тяга, гравитация, сопротивление, подъёмная сила
        if ph == "ascent":
            i_T = thr_a
            i_Tp = (F / m) * ((dx * vhx + dy * vhy))
        i_g = (-g * ux) * vhx + (-g * uy) * vhy
        i_D = adx * vhx + ady * vhy
        i_L = alx * vhx + aly * vhy
        ang = math.hypot(ax + g * ux, ay + g * uy)      # модуль негравитационного ускорения (перегрузка в м/с²)
        return np.array([vx, vy, ax, ay, dm, i_T, i_Tp, i_g, i_D, i_L]), dict(h=h, w=w, rho=rho, D=D, mach=mach, cda=cda, g=g, ang=ang)

    # Начальное состояние: старт с поверхности на восток; начальная скорость
    # равна скорости вращения поверхности. Далее задаются часы, фаза и таймеры событий.
    s = np.array([0.0, R_K, OMEGA * R_K, 0.0, craft.m0, 0, 0, 0, 0, 0], float)
    t = 0.0
    ph = "ascent"
    rows = []
    next_out = 0.0
    t_apo_model = None
    t_dep = [0.0, None]
    retro_started = False
    t_r_start = None
    dt_sep = ev["t_sep"] - ev["t_beco"]         # задержка отделения ступени после отсечки двигателя, с
    dt_tower = ev["t_tower"] - ev["t_beco"]     # время от отсечки до сброса башни, с
    dt_retro_after_apo = ev["t_r0"] - ev["t_apo"]  # задержка включения ТДУ относительно апогея, с
    retro_len = ev["t_r1"] - ev["t_r0"]         # длительность работы ТДУ, с
    dt_rjet = ev["t_rjet"] - ev["t_r1"]         # задержка сброса ТДУ после окончания её работы, с
    max_g = (0.0, 0.0); max_q = (0.0, 0.0, 0.0); max_gd = (0.0, 0.0, 0.0)
    events = {}
    t_end = 4000.0
    # Главный цикл: на каждом шаге рассчитывается ускорение, записывается
    # диагностическая строка, проверяются события и выполняется шаг интегрирования.
    while t < t_end:
        a1, info = accel(t, s, ph)
        # Съём выходной телеметрии с интервалом out_dt. Скорости раскладываются
        # на вертикальную и восточную составляющие относительно вращающейся атмосферы.
        # запись
        if t >= next_out - 1e-9:
            x, y, vx, vy, m = s[:5]
            r = math.hypot(x, y); h = r - R_K
            vax, vay = OMEGA * y, -OMEGA * x
            wx, wy = vx - vax, vy - vay
            up = (x / r, y / r); east = (up[1], -up[0])
            vs_ = wx * up[0] + wy * up[1]       # вертикальная составляющая скорости относительно воздуха, м/с
            hs_ = wx * east[0] + wy * east[1]   # восточная/горизонтальная составляющая скорости относительно воздуха, м/с
            ang = math.atan2(x, y) - OMEGA * t # угловое смещение от стартового меридиана с поправкой на вращение Кербина, рад
            thrust_now = 0.0
            if ph == "ascent":
                p = E.p(h); isp = craft.isp_vac - (craft.isp_vac - craft.isp_sl) * p
                thrust_now = craft.limiter * craft.F_vac * isp / craft.isp_vac
            elif ph == "retro":
                thrust_now = ev["F_retro"]
            rows.append((t, h, info["w"], math.hypot(vx, vy), vs_, hs_, m, R_K * ang, thrust_now, info["D"],
                         info["ang"] / G0, 0.5 * info["rho"] * info["w"] ** 2, info["mach"], ph))
            next_out += out_dt
        # Конечный автомат фаз полёта: отсечка, отделение ступени/башни,
        # апогей, включение и выключение ТДУ, сброс защитного оборудования,
        # раскрытие куполов и касание поверхности.
        # события по времени / состоянию
        x, y, vx, vy, m = s[:5]
        h = math.hypot(x, y) - R_K
        if ph == "ascent" and m <= m_dry:
            if stop_at_beco:
                break
            s[4] = m_dry; ph = "coast1"; t_beco_model = t
            events["beco"] = dict(t=t, h=h, v_in=math.hypot(vx, vy),
                                  v_surf=math.hypot(vx - OMEGA * y, vy + OMEGA * x), m=s[4])
        if ph == "coast1" and t_beco_model is not None and t >= t_beco_model + dt_sep:
            s[4] = ev["m_sep"]; ph = "coast2"
        if ph == "coast2" and t >= t_beco_model + dt_tower:
            s[4] = ev["m_tower"]; ph = "coast3"
        if ph in ("coast3",) and t_apo_model is None and (x * vx + y * vy) < 0:
            t_apo_model = t
            events["apogee"] = dict(t=t, h=h, dr=R_K * (math.atan2(x, y) - OMEGA * t), v_in=math.hypot(vx, vy),
                                    v_surf=math.hypot(vx - OMEGA * y, vy + OMEGA * x))
        if ph == "coast3" and t_apo_model is not None and t >= t_apo_model + dt_retro_after_apo:
            ph = "retro"; t_r_start = t
            events["retro_start"] = dict(t=t, v_surf=math.hypot(vx - OMEGA * y, vy + OMEGA * x))
        if ph == "retro" and t >= t_r_start + retro_len:
            ph = "after_retro"; t_r_end = t
            events["retro_end"] = dict(t=t, v_surf=math.hypot(vx - OMEGA * y, vy + OMEGA * x), m=s[4])
        if ph == "after_retro" and t >= t_r_end + dt_rjet:
            s[4] = ev["m_cap"]; ph = "descent"
        if ph == "descent" and h <= chute[0] and (x * vx + y * vy) < 0:
            ph = "chute"; t_dep[0] = t
            events["chute"] = dict(t=t, h=h, v=math.hypot(vx - OMEGA * y, vy + OMEGA * x))
        if ph == "chute" and len(chute) > 3 and t_dep[1] is None and h <= chute[3]:
            t_dep[1] = t
            events["chute2"] = dict(t=t, h=h, v=math.hypot(vx - OMEGA * y, vy + OMEGA * x))
        if h <= h_sea and t > 5 and ph in ("descent", "chute"):
            events["splash"] = dict(t=t, h=h, dr=R_K * (math.atan2(x, y) - OMEGA * t),
                                    v=math.hypot(vx - OMEGA * y, vy + OMEGA * x))
            break
        # Интегрирование системы ОДУ: явный Эйлер для отладки либо классический
        # метод Рунге—Кутты 4-го порядка (RK4) для основного расчёта.
        # шаг
        if method == "euler":
            s = s + dt * a1
        else:
            k1 = a1
            k2, _ = accel(t + dt / 2, s + dt / 2 * k1, ph)
            k3, _ = accel(t + dt / 2, s + dt / 2 * k2, ph)
            k4, _ = accel(t + dt, s + dt * k3, ph)
            s = s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        t += dt
        if ph == "ascent":
            pass
        if ph == "coast1" and "losses" not in events:
            # накопители фиксируем сразу после отсечки
            events["losses"] = dict(ideal=s[5], thrust_proj=s[6], grav=s[7], drag=s[8], lift=s[9])
    # Упаковка сохранённых отсчётов в DataFrame с фиксированными именами столбцов.
    cols = ["t", "h", "v_surf", "v_in", "vs", "hs", "m", "downrange", "thrust", "drag_N", "g_load", "q", "mach", "phase"]
    res = pd.DataFrame(rows, columns=cols)
    return res, events


# ЭТАП 5. Запуск из командной строки и сравнение модели с телеметрией.
# Загружаются входные данные и калибровка куполов, рассчитываются простые
# аэродинамические коэффициенты, запускается симуляция и формируются результаты.
def main():
    ap = argparse.ArgumentParser(description="Упрощённая модель полёта MR-3")
    ap.add_argument("flight", help="CSV с телеметрией")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    # Подготовка всех исходных данных: телеметрия, события, среда и параметры аппарата.
    df = load_flight(args.flight); ev = find_events(df); env = identify_environment(df, ev)
    craft = make_craft(df); hs = float(df.altitude_m.iloc[-1])
    # Параметры парашютов из ранее выполненной калибровки по телеметрии.
    from pathlib import Path
    chute = json.loads(Path(__file__).with_name("calibration.json").read_text())["chute"]
    sel_r = df[(df.t < ev["t_beco"] - 1) & (df.dynp_Pa > 3000)]
    sel_c = df[(df.t > ev["t_apo"]) & (df.altitude_m > 5300) & (df.dynp_Pa > 3000)]
    cda_simple = (float((sel_r.drag_N / sel_r.dynp_Pa).median()), float((sel_c.drag_N / sel_c.dynp_Pa).median()))
    # Локальная функция запуска одной конфигурации модели; здесь выбрана
    # упрощённая атмосфера и постоянные CdA, откалиброванные по телеметрии.
    def run(method="rk4", dt=0.02):
        return simulate(df, ev, env, craft=craft, h_sea=hs, simple=True, cda_simple=cda_simple, lift_K=0.0, chute=chute, method=method, dt=dt)
    A, eA = run()
    # Оценка качества: модельные ряды интерполируются в моменты телеметрии,
    # после чего вычисляются RMSE и ошибка относительно максимального масштаба сигнала.
    metrics = {"A": {}}
    for lab, ck, cm in (("h", "altitude_m", "h"), ("v_surf", "speed_ms", "v_surf"), ("v_in", "orbital_speed_ms", "v_in"), ("m", "mass_kg", "m"), ("downrange", "downrange_m", "downrange")):
        k = df[ck].values                       # измеренные значения выбранной величины из телеметрии\n        mm = np.interp(df.t, A.t, A[cm])       # значения модели, интерполированные на те же моменты времени\n        rm = float(np.sqrt(np.mean((mm - k) ** 2)))  # RMSE: корень из среднего квадрата разности модели и измерений
        metrics["A"][lab] = dict(rmse=rm, rel_percent=100 * rm / float(np.max(np.abs(k))))  # относительная RMSE, % от максимума |измерений|
    # Сохранение выходов: временной ряд модели — в CSV, сводка событий,
    # параметры калибровки и метрики — в JSON.
    out = dict(events_ksp=ev, chute=chute, cda_simple=cda_simple, model_A=eA, metrics=metrics)
    A.to_csv(os.path.join(args.out, "model_A.csv"), index=False)
    with open(os.path.join(args.out, "results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=float)

if __name__ == "__main__":
    main()
