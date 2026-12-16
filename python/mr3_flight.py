import csv
import math
import time
import krpc

DT = 0.1
OUT = "mr3_telemetry.csv"

conn = krpc.connect(name="MR3 telemetry")
sc = conn.space_center
body = sc.bodies["Kerbin"]

H0 = None
LAT0 = LON0 = None


def downrange(lat, lon):
    p1, p2 = math.radians(LAT0), math.radians(lat)
    dl = math.radians(lon - LON0)

    a = (
        math.sin((p2 - p1) / 2) ** 2
        + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    )

    return 2 * body.equatorial_radius * math.asin(math.sqrt(a))


class Bind:
    def __init__(self):
        self.ves = None
        self.rebind()

    def rebind(self):
        v = sc.active_vessel
        self.ves = v

        fr = v.flight(body.reference_frame)
        fs = v.flight()
        o = v.orbit

        S = lambda obj, name: conn.add_stream(getattr, obj, name)

        self.s = dict(
            met=S(v, "met"),
            mass=S(v, "mass"),
            thrust=S(v, "thrust"),
            isp=S(v, "specific_impulse"),
            situation=S(v, "situation"),

            alt=S(fr, "surface_altitude"),
            speed=S(fr, "speed"),
            vs=S(fr, "vertical_speed"),
            hs=S(fr, "horizontal_speed"),
            lat=S(fr, "latitude"),
            lon=S(fr, "longitude"),

            pitch=S(fs, "pitch"),
            heading=S(fs, "heading"),
            aoa=S(fs, "angle_of_attack"),
            g=S(fs, "g_force"),
            q=S(fs, "dynamic_pressure"),
            mach=S(fs, "mach"),
            drag=S(fs, "drag"),

            apo=S(o, "apoapsis_altitude"),
            ospeed=S(o, "speed"),
        )

    def check(self):
        if sc.active_vessel != self.ves:
            self.rebind()

    def snap(self):
        g = {k: s() for k, s in self.s.items()}

        drag = math.sqrt(sum(c * c for c in g["drag"]))

        return {
            "ut": round(sc.ut, 2),
            "t_s": 0.0,
            "met_s": round(g["met"], 2),

            "altitude_m": round(g["alt"] - H0, 1),
            "speed_ms": round(g["speed"], 2),
            "orbital_speed_ms": round(g["ospeed"], 2),
            "vspeed_ms": round(g["vs"], 2),
            "hspeed_ms": round(g["hs"], 2),

            "mass_kg": round(g["mass"], 1),
            "thrust_N": round(g["thrust"], 1),

            "pitch_deg": round(g["pitch"], 2),
            "heading_deg": round(g["heading"], 1),
            "aoa_deg": round(g["aoa"], 2),

            "g_force": round(g["g"], 3),
            "dynp_Pa": round(g["q"], 1),
            "mach": round(g["mach"], 3),
            "drag_N": round(drag, 1),

            "apoapsis_m": round(g["apo"], 1),
            "isp_s": round(g["isp"], 1),

            "downrange_m": round(
                downrange(g["lat"], g["lon"]), 1
            ),

            "warp": sc.rails_warp_factor or sc.physics_warp_factor,
            "situation": str(g["situation"]).split(".")[-1],
            "chutes": self.chute_states(g),
        }

    def chute_states(self, g):
        if g["alt"] > 15000 or g["vs"] >= 0:
            return ""

        try:
            return "|".join(
                "%d:%s" % (
                    p.part.stage,
                    str(p.state).split(".")[-1]
                )
                for p in self.ves.parts.parachutes
            )
        except Exception:
            return "?"


b = Bind()

fl0 = b.ves.flight(body.reference_frame)

LAT0 = fl0.latitude
LON0 = fl0.longitude
H0 = fl0.surface_altitude


rows = []
next_ut = 0.0
T0 = None
launched = False

try:
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = None

        while True:
            b.check()

            row = b.snap()

            if row["thrust_N"] > 1 and T0 is None:
                T0 = sc.ut

            row["t_s"] = (
                round(sc.ut - T0, 2)
                if T0 is not None else 0.0
            )

            if row["thrust_N"] > 1:
                launched = True

            if launched and sc.ut >= next_ut:
                next_ut = sc.ut + DT

                if w is None:
                    w = csv.DictWriter(
                        f,
                        fieldnames=list(row.keys())
                    )
                    w.writeheader()

                w.writerow(row)
                f.flush()

                rows.append(row)

            if row["t_s"] > 60 and row["situation"] in (
                "splashed", "landed"
            ):
                break

            time.sleep(0.02)

except KeyboardInterrupt:
    print("Сбор телеметрии остановлен.")

print("Телеметрия сохранена:", OUT)