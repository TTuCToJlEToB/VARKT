"""Расчёт упрощённой модели MR-3 (исходные уравнения сохранены)."""
import argparse
import io
import json
import math
import os
import numpy as np
import pandas as pd

# ----------------------------- константы Кербина ------------------------------
G0 = 9.80665                 # м/с2, стандартное ускорение (для Isp)
MU = 3.5316e12               # м3/с2, гравитационный параметр Кербина
R_K = 600e3                  # м, радиус Кербина
T_ROT = 21549.425           # с, сидерический период вращения Кербина (KSP Wiki)
OMEGA = 2 * math.pi / T_ROT  # рад/с


# ----------------------------- загрузка данных --------------------------------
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
def find_events(df):
    t = df["t"].values
    thr = df["thrust_N"].values
    i = 0
    while i < len(df) and thr[i] > 1000:
        i += 1
    ib = i - 1                                   # последняя запись с тягой
    ev = {"t_beco": float(t[i]) if i < len(t) else float(t[ib])}
    # скачки массы: отделение ступени и сброс башни
    dm = df["mass_kg"].diff()
    after = df[(df.t > t[ib]) & (df.t < t[ib] + 30) & (dm < -100)]
    ev["t_sep"] = float(after.t.iloc[0]) - 0.15
    ev["m_sep"] = float(after.mass_kg.iloc[0])
    ev["t_tower"] = float(after.t.iloc[1]) - 0.14
    ev["m_tower"] = float(after.mass_kg.iloc[1])
    ev["m_beco"] = float(df.mass_kg[ib + 1]) if ib + 1 < len(df) else float(df.mass_kg[ib])
    # апогей по данным
    ia = int(df.altitude_m.idxmax())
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
def _hat_fit(x, y, nodes):
    """МНК по кусочно-линейному базису (по узлам nodes)."""
    nodes = np.asarray(nodes, float)
    A = np.zeros((len(x), len(nodes)))
    for k in range(len(nodes)):
        e = np.zeros(len(nodes)); e[k] = 1.0
        A[:, k] = np.interp(x, nodes, e)
    sol, *_ = np.linalg.lstsq(A, y, rcond=None)
    return sol


def identify_environment(df, ev):
    """Таблицы ρ(h), p(h), a(h) и CdA(M) ракеты и капсулы по телеметрии KSP."""
    env = {}
    # плотность по скоростному напору: rho = 2 q / v^2 (v - скорость относительно воздуха)
    s = df[(df.speed_ms > 40) & (df.dynp_Pa > 50) & (df.altitude_m < 45000)]
    rho = 2 * s.dynp_Pa / s.speed_ms ** 2
    nodes = np.array([0, 2500, 5000, 7500, 10000, 15000, 20000, 30000, 40000])
    ln_rho = _hat_fit(s.altitude_m.values, np.log(rho.values), nodes)
    # выше 40 км экстраполируем по наклону последнего участка 30-40 км
    slope = (ln_rho[-1] - ln_rho[-2]) / (nodes[-1] - nodes[-2])
    nodes_r = np.append(nodes, [50000, 60000, 70000, 80000])
    ln_r = np.append(ln_rho, [ln_rho[-1] + slope * 1e4, ln_rho[-1] + slope * 2e4,
                              ln_rho[-1] + slope * 3e4, ln_rho[-1] + slope * 4e4])
    env["rho_h"], env["rho_ln"] = nodes_r, ln_r
    env["rho_nodes_fit"] = (nodes, np.exp(ln_rho))
    # давление через Isp: p = (Isp_vac - Isp)/(Isp_vac - Isp_sl), атм
    a = df[(df.t < ev["t_beco"]) & (df.altitude_m < 32000)]
    p_obs = (310.0 - a.isp_s) / 45.0
    pn = np.array([0, 2500, 5000, 7500, 10000, 15000, 20000, 30000])
    ln_p = np.log(np.clip(_hat_fit(a.altitude_m.values, p_obs.values, pn), 1e-4, None))
    pn_ext = np.append(pn, [50000, 80000])
    ln_p_ext = np.append(ln_p, [ln_p[-1] - 20000 / 5600.0, ln_p[-1] - 50000 / 5600.0])
    env["p_h"], env["p_ln"] = pn_ext, ln_p_ext
    # скорость звука a = v / M
    m = df[(df.mach > 0.1) & (df.altitude_m < 60000)]
    an = np.array([0, 5000, 10000, 15000, 20000, 30000, 40000, 60000], float)
    a_fit = _hat_fit(m.altitude_m.values, (m.speed_ms / m.mach).values, an)
    env["a_h"], env["a_v"] = an, a_fit
    # CdA = F_drag / q по числу Маха: ракета (до отделения) и капсула (после сброса башни)
    mach_nodes = np.array([0.0, 0.3, 0.5, 0.7, 0.85, 0.95, 1.05, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0])
    def table(sel):
        sel = sel[(sel.dynp_Pa > 300)].copy()
        sel["CdA"] = sel.drag_N / sel.dynp_Pa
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
class Craft:
    """Параметры аппарата KSP (из ангара и телеметрии)."""
    m0 = 12676.1          # кг, стартовая масса
    F_vac = 240e3         # Н, тяга Reliant в вакууме при 100% (макс. тяга двигателя)
    isp_vac = 310.0       # с
    isp_sl = 265.0        # с
    limiter = 0.85        # лимитер тяги, заданный в ангаре
    # масса и события после отсечки берутся из телеметрии (ev)


def smoothstep(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def make_craft(df):
    """Параметры аппарата из телеметрии: стартовая масса и лимитер тяги (по тяге на старте)."""
    import types
    i = int(np.argmax(df.thrust_N.values > 1000))
    lim = float(df.thrust_N.iloc[i] * Craft.isp_vac / (Craft.F_vac * df.isp_s.iloc[i]))
    return types.SimpleNamespace(m0=float(df.mass_kg.iloc[0]), F_vac=Craft.F_vac, isp_vac=Craft.isp_vac,
                                 isp_sl=Craft.isp_sl, limiter=round(lim, 3))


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
        rho = E.rho(h)
        mach = w / E.sound(h) if w > 0 else 0.0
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
        D = 0.5 * rho * cda * w * w                # сила сопротивления, Н
        if w > 0:
            adx, ady = -D * wx / w / m, -D * wy / w / m
        else:
            adx = ady = 0.0
        ax += adx; ay += ady
        dm = 0.0; thr_a = 0.0; alx = aly = 0.0
        if ph == "ascent":
            p = E.p(h)
            isp = craft.isp_vac - (craft.isp_vac - craft.isp_sl) * p
            F = craft.limiter * craft.F_vac * isp / craft.isp_vac
            dm = -craft.limiter * craft.F_vac / (craft.isp_vac * G0)
            th = math.radians(float(np.interp(t, pt_t, pt_v)))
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
                    Lf = 0.5 * rho * w * w * lift_K * alpha
                    alx, aly = Lf / m * nx / nn, Lf / m * ny / nn
                    ax += alx; ay += aly
        elif ph == "retro":
            F = ev["F_retro"]
            dm = -F / (ev["isp_retro"] * G0)
            if w > 0:
                ax += -F / m * wx / w; ay += -F / m * wy / w
            thr_a = F / m
        # накопители потерь скорости: d|v|/dt = a . v_hat (инерциальная скорость)
        vv = math.hypot(vx, vy)
        vhx, vhy = vx / vv, vy / vv
        i_T = i_Tp = i_g = i_D = i_L = 0.0
        if ph == "ascent":
            i_T = thr_a
            i_Tp = (F / m) * ((dx * vhx + dy * vhy))
        i_g = (-g * ux) * vhx + (-g * uy) * vhy
        i_D = adx * vhx + ady * vhy
        i_L = alx * vhx + aly * vhy
        ang = math.hypot(ax + g * ux, ay + g * uy)      # ускорение без гравитации (то, что "чувствует" аппарат)
        return np.array([vx, vy, ax, ay, dm, i_T, i_Tp, i_g, i_D, i_L]), dict(h=h, w=w, rho=rho, D=D, mach=mach, cda=cda, g=g, ang=ang)

    s = np.array([0.0, R_K, OMEGA * R_K, 0.0, craft.m0, 0, 0, 0, 0, 0], float)
    t = 0.0
    ph = "ascent"
    rows = []
    next_out = 0.0
    t_apo_model = None
    t_dep = [0.0, None]
    retro_started = False
    t_r_start = None
    dt_sep = ev["t_sep"] - ev["t_beco"]
    dt_tower = ev["t_tower"] - ev["t_beco"]
    dt_retro_after_apo = ev["t_r0"] - ev["t_apo"]
    retro_len = ev["t_r1"] - ev["t_r0"]
    dt_rjet = ev["t_rjet"] - ev["t_r1"]
    max_g = (0.0, 0.0); max_q = (0.0, 0.0, 0.0); max_gd = (0.0, 0.0, 0.0)
    events = {}
    t_end = 4000.0
    while t < t_end:
        a1, info = accel(t, s, ph)
        # запись
        if t >= next_out - 1e-9:
            x, y, vx, vy, m = s[:5]
            r = math.hypot(x, y); h = r - R_K
            vax, vay = OMEGA * y, -OMEGA * x
            wx, wy = vx - vax, vy - vay
            up = (x / r, y / r); east = (up[1], -up[0])
            vs_ = wx * up[0] + wy * up[1]
            hs_ = wx * east[0] + wy * east[1]
            ang = math.atan2(x, y) - OMEGA * t
            thrust_now = 0.0
            if ph == "ascent":
                p = E.p(h); isp = craft.isp_vac - (craft.isp_vac - craft.isp_sl) * p
                thrust_now = craft.limiter * craft.F_vac * isp / craft.isp_vac
            elif ph == "retro":
                thrust_now = ev["F_retro"]
            rows.append((t, h, info["w"], math.hypot(vx, vy), vs_, hs_, m, R_K * ang, thrust_now, info["D"],
                         info["ang"] / G0, 0.5 * info["rho"] * info["w"] ** 2, info["mach"], ph))
            next_out += out_dt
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
    cols = ["t", "h", "v_surf", "v_in", "vs", "hs", "m", "downrange", "thrust", "drag_N", "g_load", "q", "mach", "phase"]
    res = pd.DataFrame(rows, columns=cols)
    return res, events


def main():
    ap = argparse.ArgumentParser(description="Упрощённая модель полёта MR-3")
    ap.add_argument("flight", help="CSV с телеметрией")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    df = load_flight(args.flight); ev = find_events(df); env = identify_environment(df, ev)
    craft = make_craft(df); hs = float(df.altitude_m.iloc[-1])
    # Параметры парашютов из ранее выполненной калибровки по телеметрии.
    from pathlib import Path
    chute = json.loads(Path(__file__).with_name("calibration.json").read_text())["chute"]
    sel_r = df[(df.t < ev["t_beco"] - 1) & (df.dynp_Pa > 3000)]
    sel_c = df[(df.t > ev["t_apo"]) & (df.altitude_m > 5300) & (df.dynp_Pa > 3000)]
    cda_simple = (float((sel_r.drag_N / sel_r.dynp_Pa).median()), float((sel_c.drag_N / sel_c.dynp_Pa).median()))
    def run(method="rk4", dt=0.02):
        return simulate(df, ev, env, craft=craft, h_sea=hs, simple=True, cda_simple=cda_simple, lift_K=0.0, chute=chute, method=method, dt=dt)
    A, eA = run()
    metrics = {"A": {}}
    for lab, ck, cm in (("h", "altitude_m", "h"), ("v_surf", "speed_ms", "v_surf"), ("v_in", "orbital_speed_ms", "v_in"), ("m", "mass_kg", "m"), ("downrange", "downrange_m", "downrange")):
        k = df[ck].values; mm = np.interp(df.t, A.t, A[cm]); rm = float(np.sqrt(np.mean((mm - k) ** 2)))
        metrics["A"][lab] = dict(rmse=rm, rel_percent=100 * rm / float(np.max(np.abs(k))))
    out = dict(events_ksp=ev, chute=chute, cda_simple=cda_simple, model_A=eA, metrics=metrics)
    A.to_csv(os.path.join(args.out, "model_A.csv"), index=False)
    with open(os.path.join(args.out, "results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=float)

if __name__ == "__main__":
    main()
