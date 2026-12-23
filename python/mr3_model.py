import argparse
import io
import json
import math
import os
import types
from pathlib import Path
import numpy as np
import pandas as pd



# ----------------------------- константы Кербина ------------------------------
G0 = 9.80665
MU = 3.5316e12
R_K = 600e3
T_ROT = 21549.425
OMEGA = 2 * math.pi / T_ROT


# ----------------------------- загрузка данных --------------------------------
def load_flight(path):
    """Читает CSV в котором CSV текст помещён в первый столбец."""
    if str(path).lower().endswith((".xlsx", ".xls")):
        raw = pd.read_excel(path, header=None)
        text = "\n".join(raw.iloc[:, 0].astype(str).str.strip())
        df = pd.read_csv(io.StringIO(text))
    else:
        df = pd.read_csv(path)

    df["t"] = (
        df["ut"] - df["ut"].iloc[0]
        if "ut" in df.columns
        else df["t_s"]
    )
    return df


# Извлечение опорных событий полёта из телеметрии.
# По тяге определяется отсечка двигателя, по скачкам массы — отделения,
# максимуму высоты — апогей, по позднему участку тяги — работа ТДУ.
def find_events(df):
    """Извлекает опорные события полёта из телеметрии."""

    t = df["t"].values
    thr = df["thrust_N"].values

    i = 0
    while i < len(df) and thr[i] > 1000:
        i += 1
    ib = i - 1

    ev = {
        "t_beco": float(t[i]) if i < len(t) else float(t[ib])# Время отключения основного двигателя
    }
    dm = df["mass_kg"].diff()
    after = df[(df.t > t[ib]) & (df.t < t[ib] + 30) & (dm < -100)]
    ev["t_sep"] = float(after.t.iloc[0]) - 0.15    # Время отделения первой ступени
    ev["m_sep"] = float(after.mass_kg.iloc[0])    # Масса после отделения первой ступени
    ev["t_tower"] = float(after.t.iloc[1]) - 0.14    # Время отделения спасательной башни
    ev["m_tower"] = float(after.mass_kg.iloc[1])    # Масса после отделения спасательной башни
    ev["m_beco"] = (
        float(df.mass_kg.iloc[ib + 1])
        if ib + 1 < len(df)
        else float(df.mass_kg.iloc[ib])
    )
    # Масса в момент отключения основного двигателя (BECO)
    ia = int(df["altitude_m"].idxmax())
    ev["t_apo"] = float(t[ia])# Время достижения апогея
    ev["h_apo"] = float(df.altitude_m.iloc[ia])    # Максимальная высота полёта
    ev["dr_apo"] = float(df.downrange_m.iloc[ia])    # Дальность в апогее
    late = df[(df.t > t[ib] + 10) & (df.thrust_N > 1000)]
    ev["t_r0"] = float(late.t.iloc[0])    # Время начала торможения
    ev["t_r1"] = float(late.t.iloc[-1])    # Время окончания торможения
    ev["F_retro"] = float(late.thrust_N.median())     # Медианная тяга тормозных двигателей
    ev["isp_retro"] = float(late.isp_s.median())     # Медианный удельный импульс тормозных двигателей
    j0 = late.index[0] - 1
    j1 = late.index[-1] + 1
    ev["m_r0"] = float(df.mass_kg.iloc[j0])    # Масса до начала торможения
    ev["m_r1"] = float(df.mass_kg.iloc[j1])    # Масса после окончания торможения
    jet = df[(df.t > ev["t_r1"]) & (df.t < ev["t_r1"] + 30) & (dm < -30)]
    ev["t_rjet"] = float(jet.t.iloc[0]) - 0.1    # Время отделения тормозного модуля
    ev["m_cap"] = float(df.mass_kg.iloc[-1])    # Конечная масса
    ev["t_end"] = float(t[-1])    # Время окончания телеметриb
    ev["h_end"] = float(df.altitude_m.iloc[-1]) # Высота в конце телеметрии
    ev["dr_end"] = float(df.downrange_m.iloc[-1]) # Дальность в конце телеметрии
    return ev


# Подбираем значения в заданных узлах (nodes) чтобы построенная по ним кусочно-линейная кривая как можно лучше приближалась к исходным данным (y)
def _hat_fit(x, y, nodes):
    """МНК по кусочно-линейному базису с узлами nodes."""
    nodes = np.asarray(nodes, float)
    A = np.zeros((len(x), len(nodes)))
    for k in range(len(nodes)):
        e = np.zeros(len(nodes))
        e[k] = 1.0
        A[:, k] = np.interp(x, nodes, e)
    sol, *_ = np.linalg.lstsq(A, y, rcond=None)
    return sol


# Восстановление свойств атмосферы по измерениям
# идентифицируются только плотность и относительное давление
def identify_environment(df, ev):
    env = {}

    # Плотность: q = rho*w^2/2, где speed_ms — скорость относительно воздуха.
    s = df[
        (df.speed_ms > 40)
        & (df.dynp_Pa > 50)
        & (df.altitude_m < 45000)
    ]
    rho = 2 * s.dynp_Pa / s.speed_ms**2

    nodes = np.array(
        [0, 2500, 5000, 7500, 10000, 15000, 20000, 30000, 40000],
        dtype=float,
    )
    ln_rho = _hat_fit(
        s.altitude_m.values,
        np.log(rho.values),
        nodes,
    )

    # Выше 40 км экстраполируем по наклону последнего участка 30–40 км.
    slope = (ln_rho[-1] - ln_rho[-2]) / (nodes[-1] - nodes[-2])
    nodes_r = np.append(nodes, [50000, 60000, 70000, 80000])
    ln_r = np.append(
        ln_rho,
        [
            ln_rho[-1] + slope * 1e4,
            ln_rho[-1] + slope * 2e4,
            ln_rho[-1] + slope * 3e4,
            ln_rho[-1] + slope * 4e4,
        ],
    )
    env["rho_h"] = nodes_r
    env["rho_ln"] = ln_r

    # Относительное давление восстанавливается по изменению Isp двигателя.
    a = df[(df.t < ev["t_beco"]) & (df.altitude_m < 32000)]
    p_obs = (310.0 - a.isp_s) / 45.0
    pn = np.array([0, 2500, 5000, 7500, 10000, 15000, 20000, 30000])
    p_fit = _hat_fit(a.altitude_m.values, p_obs.values, pn)
    ln_p = np.log(np.clip(p_fit, 1e-4, None))

    pn_ext = np.append(pn, [50000, 80000])
    ln_p_ext = np.append(
        ln_p,
        [
            ln_p[-1] - 20000 / 5600.0,
            ln_p[-1] - 50000 / 5600.0,
        ],
    )
    env["p_h"] = pn_ext
    env["p_ln"] = ln_p_ext

    return env


# Класс-обёртка над атмосферой. Методы возвращают плотность и давление
# на текущей высоте.
class Env:

    def __init__(self, env, simple=False, H=5600.0, rho0=1.225):
        self.e = env
        self.simple = simple
        self.H = H
        self.rho0 = rho0

    def rho(self, h):
        if self.simple:
            return self.rho0 * math.exp(-max(h, 0.0) / self.H)

        if h >= self.e["rho_h"][-1]:
            return 0.0
        return math.exp(
            float(
                np.interp(
                    max(h, 0.0),
                    self.e["rho_h"],
                    self.e["rho_ln"],
                )
            )
        )

    def p(self, h):
        if self.simple:
            return math.exp(-max(h, 0.0) / self.H)

        return math.exp(
            float(
                np.interp(
                    max(h, 0.0),
                    self.e["p_h"],
                    self.e["p_ln"],
                )
            )
        )


# Параметры ракеты и двигателя. После отсечки, массы и события
# берутся из телеметрии поэтому здесь хранятся стартовые характеристики
class Craft:
    """Параметры аппарата KSP."""
    m0 = 12676.1
    F_vac = 240e3
    isp_vac = 310.0
    isp_sl = 265.0
    limiter = 0.85



def smoothstep(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


# Стартовая масса и фактический лимитер тяги восстанавливаются
# по первым телеметрическим измерениям
def make_craft(df):
    i = int(np.argmax(df.thrust_N.values > 1000))
    lim = (
        df.thrust_N.iloc[i]
        * Craft.isp_vac
        / (Craft.F_vac * df.isp_s.iloc[i])
    )
    return types.SimpleNamespace(
        m0=float(df.mass_kg.iloc[0]),
        F_vac=Craft.F_vac,
        isp_vac=Craft.isp_vac,
        isp_sl=Craft.isp_sl,
        limiter=round(float(lim), 3),
    )


#Численное моделирование всей траектории
# Состояние интегрирования включает координаты скорость массу
# и интегралы проекций ускорений для разложения потерь скорости
def simulate(
    df,
    ev,
    env,
    craft=Craft,
    simple=False,
    dt=0.02,
    chute=(2850.0, 7.0, 600.0),
    cda_simple=(1.7, 1.45),
    out_dt=0.1,
    h_sea=-4.5,
    lift_K=0.0,
    stop_at_beco=False,
):

    E = Env(env, simple=simple)

    tp = df[df.t <= ev["t_beco"]]
    pt_t = tp.t.values
    pt_v = tp.pitch_deg.values.copy()
    pt_v[0] = 90.0

    t_beco_model = None
    m_dry = ev["m_beco"]

    # Правая часть системы ОДУ по текущему состоянию и фазе полёта
    # вычисляет ускорения, расход массы и производные накопителей потерь
    def accel(t, s, ph):
        x, y, vx, vy, m = s[:5]
        r = math.hypot(x, y)
        ux, uy = x / r, y / r    #вверх
        ex, ey = uy, -ux         #на восток
        h = r - R_K
        vax, vay = OMEGA * y, -OMEGA * x  # скорость фоздуха (вращение)
        wx, wy = vx - vax, vy - vay       # скорость относительно воздуха
        w = math.hypot(wx, wy) # модуль скорости ракеты
        g = MU / r**2
        ax, ay = -g * ux, -g * uy
        rho = E.rho(h)
        if ph in ("ascent", "coast1"):
            cda = cda_simple[0]
        elif ph == "coast2":
            cda = cda_simple[1]
        else:
            cda = cda_simple[1]

        if ph == "chute":
            if len(chute) == 3:
                cda = cda + (chute[2] - cda) * smoothstep(
                    (t - t_dep[0]) / chute[1]
                )
            else:
                cda = cda + chute[2] * smoothstep(
                    (t - t_dep[0]) / chute[1]
                )
                if t_dep[1] is not None:
                    cda = cda + chute[5] * smoothstep(
                        (t - t_dep[1]) / chute[4]
                    )

        # Сила сопротивления D = 1/2·rho·CdA·w² направлена против
        # скорости относительно воздуха
        D = 0.5 * rho * cda * w * w
        if w > 0:
            adx = -D * wx / w / m
            ady = -D * wy / w / m
        else:
            adx = ady = 0.0

        ax += adx
        ay += ady

        dm = 0.0
        thr_a = 0.0
        alx = aly = 0.0
        F = 0.0
        dx = dy = 0.0

        # На активном участке тяга зависит от атмосферного давления через Isp
        # Направление тяги задаётся телеметрическим профилем тангажа
        if ph == "ascent":
            p = E.p(h)
            isp = craft.isp_vac - (craft.isp_vac - craft.isp_sl) * p
            F = craft.limiter * craft.F_vac * isp / craft.isp_vac
            dm = -craft.limiter * craft.F_vac / (
                craft.isp_vac * G0
            )

            th = math.radians(float(np.interp(t, pt_t, pt_v)))
            dx = math.sin(th) * ux + math.cos(th) * ex
            dy = math.sin(th) * uy + math.cos(th) * ey

            ax += F / m * dx
            ay += F / m * dy
            thr_a = F / m

            if lift_K and w > 1.0:
                wxh, wyh = wx / w, wy / w
                cosa = max(
                    -1.0,
                    min(1.0, dx * wxh + dy * wyh),
                )
                alpha = math.acos(cosa)
                nx = dx - cosa * wxh
                ny = dy - cosa * wyh
                nn = math.hypot(nx, ny)

                if nn > 1e-9:
                    Lf = 0.5 * rho * w * w * lift_K * alpha
                    alx = Lf / m * nx / nn
                    aly = Lf / m * ny / nn
                    ax += alx
                    ay += aly

        # На участке ТДУ тяга направлена против скорости относительно воздуха
        # одновременно учитывается расход массы тормозного двигателя
        elif ph == "retro":
            F = ev["F_retro"]
            dm = -F / (ev["isp_retro"] * G0)
            if w > 0:
                ax += -F / m * wx / w
                ay += -F / m * wy / w
            thr_a = F / m

        # Проекции ускорений на направление инерциальной скорости интегрируются
        # отдельно тяга, полезная проекция тяги, гравитация, сопротивление,
        # подъёмная сила
        vv = math.hypot(vx, vy)
        if vv > 0:
            vhx, vhy = vx / vv, vy / vv
        else:
            vhx = vhy = 0.0

        i_T = i_Tp = i_g = i_D = i_L = 0.0
        if ph == "ascent":
            i_T = thr_a
            i_Tp = (F / m) * (dx * vhx + dy * vhy)

        i_g = (-g * ux) * vhx + (-g * uy) * vhy
        i_D = adx * vhx + ady * vhy
        i_L = alx * vhx + aly * vhy

        ang = math.hypot(ax + g * ux, ay + g * uy)

        return (
            np.array(
                [vx, vy, ax, ay, dm, i_T, i_Tp, i_g, i_D, i_L]
            ),
            dict(h=h, w=w, rho=rho, D=D, cda=cda, g=g, ang=ang),
        )

    # Начальное состояние: старт с поверхности на восток; начальная скорость
    # равна скорости вращения поверхности. Далее задаются фаза и таймеры событий.
    # Старт на восток со скоростью вращения поверхности
    s = np.array(
        [0.0, R_K, OMEGA * R_K, 0.0, craft.m0, 0, 0, 0, 0, 0],
        dtype=float,
    )
    t = 0.0
    ph = "ascent"
    rows = []
    next_out = 0.0
    t_apo_model = None
    t_dep = [0.0, None]
    t_r_start = None
    dt_sep = ev["t_sep"] - ev["t_beco"]
    dt_tower = ev["t_tower"] - ev["t_beco"]
    dt_retro_after_apo = ev["t_r0"] - ev["t_apo"]
    retro_len = ev["t_r1"] - ev["t_r0"]
    dt_rjet = ev["t_rjet"] - ev["t_r1"]

    events = {}
    t_end = 4000.0

    # Главный цикл - рассчитывается ускорение, записывается телеметрия,
    # проверяются события и выполняется очередной шаг интегрирования.
    while t < t_end:
        a1, info = accel(t, s, ph)

        if t >= next_out - 1e-9:
            x, y, vx, vy, m = s[:5]
            r = math.hypot(x, y)
            h = r - R_K

            vax, vay = OMEGA * y, -OMEGA * x
            wx, wy = vx - vax, vy - vay
            up = (x / r, y / r)
            east = (up[1], -up[0])

            vs_ = wx * up[0] + wy * up[1]
            hs_ = wx * east[0] + wy * east[1]
            ang = math.atan2(x, y) - OMEGA * t

            thrust_now = 0.0
            if ph == "ascent":
                p = E.p(h)
                isp = craft.isp_vac - (craft.isp_vac - craft.isp_sl) * p
                thrust_now = (
                    craft.limiter * craft.F_vac * isp / craft.isp_vac
                )
            elif ph == "retro":
                thrust_now = ev["F_retro"]

            rows.append(
                (
                    t,
                    h,
                    info["w"],
                    math.hypot(vx, vy),
                    vs_,
                    hs_,
                    m,
                    R_K * ang,
                    thrust_now,
                    info["D"],
                    info["ang"] / G0,
                    0.5 * info["rho"] * info["w"] ** 2,
                    ph,
                )
            )
            next_out += out_dt

        # Конечный автомат фаз полёта: отсечка, отделение ступени и башни,
        # апогей, включение/выключение ТДУ, сброс оборудования и посадка
        x, y, vx, vy, m = s[:5]
        h = math.hypot(x, y) - R_K

        if ph == "ascent" and m <= m_dry:
            if stop_at_beco:
                break
            s[4] = m_dry
            ph = "coast1"
            t_beco_model = t
            events["beco"] = dict(
                t=t,
                h=h,
                v_in=math.hypot(vx, vy),
                v_surf=math.hypot(
                    vx - OMEGA * y,
                    vy + OMEGA * x,
                ),
                m=s[4],
            )

        if (
            ph == "coast1"
            and t_beco_model is not None
            and t >= t_beco_model + dt_sep
        ):
            s[4] = ev["m_sep"]
            ph = "coast2"

        if (
            ph == "coast2"
            and t_beco_model is not None
            and t >= t_beco_model + dt_tower
        ):
            s[4] = ev["m_tower"]
            ph = "coast3"

        if (
            ph == "coast3"
            and t_apo_model is None
            and (x * vx + y * vy) < 0
        ):
            t_apo_model = t
            events["apogee"] = dict(
                t=t,
                h=h,
                dr=R_K * (math.atan2(x, y) - OMEGA * t),
                v_in=math.hypot(vx, vy),
                v_surf=math.hypot(
                    vx - OMEGA * y,
                    vy + OMEGA * x,
                ),
            )

        if (
            ph == "coast3"
            and t_apo_model is not None
            and t >= t_apo_model + dt_retro_after_apo
        ):
            ph = "retro"
            t_r_start = t
            events["retro_start"] = dict(
                t=t,
                v_surf=math.hypot(
                    vx - OMEGA * y,
                    vy + OMEGA * x,
                ),
            )

        if ph == "retro" and t >= t_r_start + retro_len:
            ph = "after_retro"
            t_r_end = t
            events["retro_end"] = dict(
                t=t,
                v_surf=math.hypot(
                    vx - OMEGA * y,
                    vy + OMEGA * x,
                ),
                m=s[4],
            )

        if ph == "after_retro" and t >= t_r_end + dt_rjet:
            s[4] = ev["m_cap"]
            ph = "descent"

        if (
            ph == "descent"
            and h <= chute[0]
            and (x * vx + y * vy) < 0
        ):
            ph = "chute"
            t_dep[0] = t
            events["chute"] = dict(
                t=t,
                h=h,
                v=math.hypot(
                    vx - OMEGA * y,
                    vy + OMEGA * x,
                ),
            )

        if (
            ph == "chute"
            and len(chute) > 3
            and t_dep[1] is None
            and h <= chute[3]
        ):
            t_dep[1] = t
            events["chute2"] = dict(
                t=t,
                h=h,
                v=math.hypot(
                    vx - OMEGA * y,
                    vy + OMEGA * x,
                ),
            )

        if h <= h_sea and t > 5 and ph in ("descent", "chute"):
            events["splash"] = dict(
                t=t,
                h=h,
                dr=R_K * (math.atan2(x, y) - OMEGA * t),
                v=math.hypot(
                    vx - OMEGA * y,
                    vy + OMEGA * x,
                ),
            )
            break

        # Интегрирование системы ОДУ
        #  метод Рунге—Кутты 4-го порядка
        k1 = a1
        k2, _ = accel(t + dt / 2, s + dt / 2 * k1, ph)
        k3, _ = accel(t + dt / 2, s + dt / 2 * k2, ph)
        k4, _ = accel(t + dt, s + dt * k3, ph)
        s = s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

        t += dt

        if ph == "coast1" and "losses" not in events:
            events["losses"] = dict(
                ideal=s[5],
                thrust_proj=s[6],
                grav=s[7],
                drag=s[8],
                lift=s[9],
            )

    cols = [
        "t", "h", "v_surf", "v_in", "vs", "hs", "m",
        "downrange", "thrust", "drag_N", "g_load", "q", "phase",
    ]
    res = pd.DataFrame(rows, columns=cols)
    return res, events


# Запуск
# Загружаются исходные данные, рассчитываются постоянные
# аэродинамические коэффициенты, запускается симуляция и формируются результаты.
def main():
    ap = argparse.ArgumentParser(
        description="MR-3"
    )
    ap.add_argument("flight", help="CSV с телеметрией")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)

    df = load_flight(args.flight)
    ev = find_events(df)
    env = identify_environment(df, ev)
    craft = make_craft(df)
    hs = float(df.altitude_m.iloc[-1])

    chute = json.loads(
        Path(__file__).with_name("calibration.json").read_text(
            encoding="utf-8"
        )
    )["chute"]

    # Постоянные CdA определяются по телеметрии как медиана drag/q
    sel_r = df[
        (df.t < ev["t_beco"] - 1)
        & (df.dynp_Pa > 3000)
    ]
    sel_c = df[
        (df.t > ev["t_apo"])
        & (df.altitude_m > 5300)
        & (df.dynp_Pa > 3000)
    ]
    cda_simple = (
        float((sel_r.drag_N / sel_r.dynp_Pa).median()),
        float((sel_c.drag_N / sel_c.dynp_Pa).median()),
    )

    def run(dt=0.02):
        return simulate(
            df,
            ev,
            env,
            craft=craft,
            h_sea=hs,
            simple=True,
            cda_simple=cda_simple,
            lift_K=0.0,
            chute=chute,
            dt=dt,
        )

    MR3, eMR3 = run()

    # Для оценки качества модельные ряды интерполируются в моменты
    # телеметрии, после чего вычисляются RMSE и относительная ошибка.
    metrics = {"MR3": {}}
    for lab, ck, cm in (
            ("h", "altitude_m", "h"),
            ("v_surf", "speed_ms", "v_surf"),
            ("v_in", "orbital_speed_ms", "v_in"),
            ("m", "mass_kg", "m"),
            ("downrange", "downrange_m", "downrange"),
    ):
        measured = df[ck].values
        model = np.interp(df.t, MR3.t, MR3[cm])
        rmse = float(np.sqrt(np.mean((model - measured) ** 2)))
        metrics["A"][lab] = dict(
            rmse=rmse,
            rel_percent=100 * rmse / float(np.max(np.abs(measured))),
        )

    # Сохранение полученных данных
    out = dict(
        events_ksp=ev,
        chute=chute,
        cda_simple=cda_simple,
        model_A=eMR3,
    )

    MR3.to_csv(
        os.path.join(args.out, "mr3_telemetry.csv"),
        index=False,
    )
    with open(
        os.path.join(args.out, "mr3_summary.json"),
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=float)


if __name__ == "__main__":
    main()
