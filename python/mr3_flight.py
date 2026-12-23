import csv
import math
import time
import krpc

# Интервал записи телеметрии: 0.1 секунды.
DT = 0.1

# Имя CSV-файла, в который будет записываться телеметрия.
OUT = "mr3_telemetry.csv"

# Подключение к KSP через kRPC.
conn = krpc.connect(name="MR3 telemetry")
sc = conn.space_center

# Тело, относительно которого считываются параметры полёта.
body = sc.bodies["Kerbin"]

# Начальные условия старта. Заполняются ниже после создания объекта Bind.
H0 = None                  # Высота стартовой площадки над уровнем моря.
LAT0 = LON0 = None         # Начальные широта и долгота.


def downrange(lat, lon):
    """Вычисляет дальность по поверхности от точки старта до текущей точки"""

    # Перевод начальной и текущей широты из градусов в радианы.
    p1, p2 = math.radians(LAT0), math.radians(lat)

    # Разность долгот также переводится в радианы.
    dl = math.radians(lon - LON0)

    # Вычисление haversine — промежуточной величины для центрального угла
    # между двумя точками на сфере.
    a = (
        math.sin((p2 - p1) / 2) ** 2
        + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    )

    # Длина дуги большого круга: R * центральный угол.
    # Формула haversine: d = 2R * asin(sqrt(a)).
    return 2 * body.equatorial_radius * math.asin(math.sqrt(a))


class Bind:
    """Собирает потоки телеметрии активного корабля и формирует строку данных."""

    def __init__(self):
        self.ves = None           # Объект текущего активного корабля.
        self.rebind()             # Создать потоки для текущего корабля.

    def rebind(self):
        # Получить активный корабль и сохранить ссылку на него.
        v = sc.active_vessel
        self.ves = v

        # Объекты доступа к параметрам полёта и орбиты.
        fr = v.flight(body.reference_frame)  # Параметры в системе отсчёта поверхности Кербина.
        fs = v.flight()                      # Параметры полёта в стандартной системе kRPC.
        o = v.orbit                         # Орбитальные параметры корабля.

        # Вспомогательная функция: создать поток чтения указанного свойства.
        # Поток позволяет получать обновляемое значение без повторного вызова getattr.
        S = lambda obj, name: conn.add_stream(getattr, obj, name)

        # Создание потоков телеметрии. Ключ словаря — имя параметра,
        # значение — функция-поток, возвращающая его текущее значение.
        self.s = dict(
            met=S(v, "met"),                       # Mission Elapsed Time — время миссии
            mass=S(v, "mass"),                     # Текущая масса корабля
            thrust=S(v, "thrust"),                 # Суммарная тяга двигателей
            isp=S(v, "specific_impulse"),          # Удельный импульс двигателей
            situation=S(v, "situation"),           # Состояние корабля

            alt=S(fr, "surface_altitude"),         # Высота над поверхностью
            speed=S(fr, "speed"),                  # Модуль скорости относительно поверхности
            vs=S(fr, "vertical_speed"),            # Вертикальная составляющая скорости
            hs=S(fr, "horizontal_speed"),          # Горизонтальная составляющая скорости
            lat=S(fr, "latitude"),                 # Широта,
            lon=S(fr, "longitude"),                # Долгота

            pitch=S(fs, "pitch"),                  # Угол тангажа
            heading=S(fs, "heading"),              # Курс/азимут
            aoa=S(fs, "angle_of_attack"),          # Угол атаки
            g=S(fs, "g_force"),                    # Перегрузка в единицах
            q=S(fs, "dynamic_pressure"),           # Динамическое давление
            drag=S(fs, "drag"),                    # Вектор аэродинамического сопротивления

            apo=S(o, "apoapsis_altitude"),         # Высота апоцентра орбиты
            ospeed=S(o, "speed"),                  # Орбитальная скорость
        )

    def check(self):
        # Если активный корабль изменился (например, после отделения ступени),
        # пересоздать потоки, чтобы они ссылались на новый активный корабль.
        if sc.active_vessel != self.ves:
            self.rebind()

    def snap(self):
        # Считать текущие значения всех потоков в один словарь.
        g = {k: s() for k, s in self.s.items()}

        # drag — вектор сопротивления. Евклидова норма вектора даёт
        # модуль силы сопротивления: sqrt(Dx² + Dy² + Dz²), Н.
        drag = math.sqrt(sum(c * c for c in g["drag"]))

        # Собрать одну строку телеметрии. Названия полей согласованы
        # с форматом данных, используемым моделью MR-3.
        return {
            "ut": round(sc.ut, 2),                # Universal Time — универсальное время KSP
            "t_s": 0.0,                            # Время от обнаружения начала тяги (в цикле досчитаем)
            "met_s": round(g["met"], 2),           # Время миссии по данным KSP


            "altitude_m": round(g["alt"] - H0, 1),  # Высота относительно стартовой площадки
            "speed_ms": round(g["speed"], 2),      # Модуль скорости
            "orbital_speed_ms": round(g["ospeed"], 2),  # Орбитальная скорость
            "vspeed_ms": round(g["vs"], 2),        # Вертикальная скорость
            "hspeed_ms": round(g["hs"], 2),        # Горизонтальная скорость

            "mass_kg": round(g["mass"], 1),        # Масса корабля
            "thrust_N": round(g["thrust"], 1),    # Текущая суммарная тяга

            "pitch_deg": round(g["pitch"], 2),    # Тангаж
            "heading_deg": round(g["heading"], 1),# Курс
            "aoa_deg": round(g["aoa"], 2),        # Угол атаки

            "g_force": round(g["g"], 3),          # Перегрузка
            "dynp_Pa": round(g["q"], 1),          # Динамическое давление
            "drag_N": round(drag, 1),             # Модуль силы сопротивления

            "apoapsis_m": round(g["apo"], 1),     # Высота апоцентра
            "isp_s": round(g["isp"], 1),          # Удельный импульс

            # Дальность по поверхности от старта до текущего положения
            "downrange_m": round(
                downrange(g["lat"], g["lon"]), 1
            ),

            # Текущий коэффициент ускорения времени: сначала rail warp,
            # если он равен нулю — используется physics warp.
            "warp": sc.rails_warp_factor or sc.physics_warp_factor,

            # Состояния корабля
            "situation": str(g["situation"]).split(".")[-1],

            # Состояния парашютов
            "chutes": self.chute_states(g),
        }

    def chute_states(self, g):
        # Не опрашивать парашюты на большой высоте или во время набора высоты.
        # При снижении ниже 15 км вернуть состояния всех парашютов.
        if g["alt"] > 15000 or g["vs"] >= 0:
            return ""

        try:
            # Для каждого парашюта записать номер ступени и состояние.
            # Например: "0:DEPLOYED|1:ACTIVE".
            return "|".join(
                "%d:%s" % (
                    p.part.stage,                       # Номер ступени, к которой относится парашют.
                    str(p.state).split(".")[-1]        # Текстовое состояние парашюта.
                )
                for p in self.ves.parts.parachutes
            )
        except Exception:
            # "?" означает, что получить список/состояния парашютов не удалось.
            return "?"


# Создать сборщик телеметрии для текущего активного корабля.
b = Bind()

# Считать координаты и высоту стартовой точки.
# Эти значения используются для расчёта дальности и относительной высоты.
fl0 = b.ves.flight(body.reference_frame)

LAT0 = fl0.latitude                    # Широта старта
LON0 = fl0.longitude                   # Долгота старта
H0 = fl0.surface_altitude              # Высота стартовой площадки


next_ut = 0.0                           # Момент UT
T0 = None                               # UT момента обнаружения начала работы двигателя.
launched = False                        # Флаг: тяга выше порога уже была обнаружена.

try:
    # Открыть CSV для записи
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = None

        while True:
            # Проверить, не сменился ли активный корабль.
            b.check()

            # Получить текущий снимок телеметрии.
            row = b.snap()

            # Если тяга превысила 1 Н и начало отсчёта ещё не задано,
            # запомнить UT как время начала записи полёта T0.
            if row["thrust_N"] > 1 and T0 is None:
                T0 = sc.ut

            # Время от начала тяги: t = UT_текущий - UT_начала_тяги.
            row["t_s"] = (
                round(sc.ut - T0, 2)
                if T0 is not None else 0.0
            )

            # Установить флаг старта, когда тяга стала больше 1 Н.
            if row["thrust_N"] > 1:
                launched = True

            # Записывать данные только после начала работы двигателя
            # и не чаще одного раза за интервал DT.
            if launched and sc.ut >= next_ut:
                # Следующая запись разрешена через DT секунд UT.
                next_ut = sc.ut + DT

                # При первой записи создать CSV DictWriter и заголовок.
                if w is None:
                    w = csv.DictWriter(
                        f,
                        fieldnames=list(row.keys())
                    )
                    w.writeheader()

                # Записать текущую строку в CSV и сбросить буфер на диск.
                w.writerow(row)
                f.flush()



            # Завершить сбор если прошло более 60 секунд после начала тяги
            # и корабль приземлился
            if row["t_s"] > 60 and row["situation"] in (
                "splashed", "landed"
            ):
                break

            time.sleep(0.02)

except KeyboardInterrupt:
    print("Сбор телеметрии остановлен.")

print("Телеметрия сохранена:", OUT)
