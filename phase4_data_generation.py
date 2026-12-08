# %% [markdown]
# # Phase 4 (v2): Multi-day, multi-user data generation and anomaly injection
#
# **What changed from v1 and why**
#
# | v1 problem | v2 fix |
# |---|---|
# | One synthetic day (96 windows) | 42 days per user, with day-to-day variation (timing jitter, weekends, visitors, skipped walks) |
# | Four users = Gopi's day + noise | Five users with genuinely different routines, physiology and mobility |
# | `np.clip(X, 0, 1)` turned minute_of_day, motion, door and plug counts into 0/1 | Data kept in raw units here; scaling happens later, fitted on training days only, never clipped |
# | minute_of_day linear | sin/cos encoding (23:45 and 00:00 are neighbours) |
# | Anomalies placed at the wrong times and erased by clipping | Six clinically motivated anomaly types written in raw units at the right time of day, lasting 45 min-3 h |
# | One sequence labelled per anomaly | Window-level labels; every sequence that overlaps an anomalous window is labelled anomalous |
# | Anomalies drawn from the training period | Anomalies only on test days (days 28-41); train/early-stop/calibration days are normal |
#
# The generator is driven by the per-activity statistics of the Objective 1
# template day (`DS/fused_dataset_raw.csv`). Two template rates were changed
# because the template used uniform noise: door openings during sleep
# (1.2 -> 0.1 per window) and smart-plug minutes during sleep (2.3 -> 0.5),
# and Exercise heart rate (capped at 93.45 bpm with zero variance in the
# template) is modelled as 102 +/- 4 bpm. State these in the paper.

# %%
import numpy as np
import pandas as pd
from prabe_common import (DS_PATH, DATA_PATH, USERS, WINDOWS_PER_DAY, N_DAYS, SPLITS,
                          DATA_SEED, save_json)

rng = np.random.default_rng(DATA_SEED)
tpl = pd.read_csv(DS_PATH / "fused_dataset_raw.csv")
print("Template:", tpl.shape, "activities:", sorted(tpl.activity.unique()))

RAW_FEATURES = ["heart_rate_mean", "heart_rate_std", "heart_rate_min", "heart_rate_max",
                "accel_x_mean", "accel_y_mean", "accel_z_mean", "step_count_sum",
                "motion_detected_sum", "motion_detected_mean", "door_open_sum",
                "smart_plug_on_sum", "temperature_sensor_mean", "ambient_light_mean",
                "ambient_light_max", "env_temperature_mean", "humidity_mean"]

# %% [markdown]
# ## 1. Per-activity statistics from the template day

# %%
def activity_stats(df):
    st = {}
    for a, g in df.groupby("activity"):
        st[a] = dict(
            hr=g.heart_rate_mean.mean(), hr_sd=max(g.heart_rate_mean.std(ddof=0), 1.5),
            hr_std=g.heart_rate_std.mean(),
            gap_lo=(g.heart_rate_mean - g.heart_rate_min).mean(),
            gap_hi=(g.heart_rate_max - g.heart_rate_mean).mean(),
            ax=g.accel_x_mean.mean(), ax_sd=max(g.accel_x_mean.std(ddof=0), 0.01),
            ay=g.accel_y_mean.mean(), ay_sd=max(g.accel_y_mean.std(ddof=0), 0.01),
            az=g.accel_z_mean.mean(), az_sd=max(g.accel_z_mean.std(ddof=0), 0.01),
            steps=g.step_count_sum.mean(), steps_sd=g.step_count_sum.std(ddof=0),
            motion_p=g.motion_detected_mean.mean(),
            door=g.door_open_sum.mean(), plug_p=g.smart_plug_on_sum.mean() / 15)
    # documented corrections to the template (see markdown above)
    st["Exercise"].update(hr=102.0, hr_sd=4.0, hr_std=5.0, gap_lo=8.0, gap_hi=8.0)
    st["Sleep"].update(door=0.1, plug_p=0.5 / 15)
    return st

ACT = activity_stats(tpl)
pd.DataFrame(ACT).T.round(3)

# %%
# Environment follows the clock (sun, ambient temperature), so we use the
# template value at the same time of day, circularly smoothed over 45 min.
def circ_smooth(x, k=3):
    pad = np.concatenate([x[-k:], x, x[:k]])
    return np.convolve(pad, np.ones(2 * k + 1) / (2 * k + 1), mode="same")[k:-k]

ENV = dict(light=circ_smooth(tpl.ambient_light_mean.values, 1),
           light_ratio=circ_smooth((tpl.ambient_light_max / tpl.ambient_light_mean).values, 1),
           tsens=circ_smooth(tpl.temperature_sensor_mean.values),
           tenv=circ_smooth(tpl.env_temperature_mean.values),
           hum=circ_smooth(tpl.humidity_mean.values))

# %% [markdown]
# ## 2. Five users with different routines
# Routine = list of (activity, start window). Window 24 = 06:00.

# %%
GOPI = [("Sleep", 0), ("Prayer", 24), ("Hygiene", 26), ("Outdoor", 28), ("Exercise", 30),
        ("Cooking", 34), ("Eating", 36), ("Rest", 38), ("TV", 44), ("Cooking", 48),
        ("Eating", 52), ("Rest", 54), ("TV", 62), ("Eating", 66), ("Outdoor", 68),
        ("Rest", 70), ("Prayer", 74), ("Cooking", 76), ("Eating", 80), ("TV", 82), ("Sleep", 88)]

PROFILES = {
    "User_Gopi": dict(sex="M", age=68, desc="moderate mobility, morning exercise, afternoon rest",
                      hr=0, step=1.0, door=1.0, routine=GOPI, meds=[]),
    "User_Rajan": dict(sex="M", age=72, desc="restricted mobility, long cooking/appliance use",
                       hr=3, step=0.6, door=0.8, meds=[],
                       routine=[("Sleep", 0), ("Prayer", 26), ("Hygiene", 28), ("Rest", 30),
                                ("Cooking", 34), ("Eating", 37), ("Rest", 39), ("TV", 44),
                                ("Cooking", 47), ("Eating", 52), ("Rest", 54), ("TV", 62),
                                ("Cooking", 65), ("Eating", 67), ("Rest", 69), ("Prayer", 74),
                                ("Cooking", 75), ("Eating", 80), ("TV", 82), ("Sleep", 87)]),
    "User_Lakshmi": dict(sex="F", age=65, desc="high mobility, frequent outings and visitors",
                         hr=-5, step=1.2, door=2.0, meds=[],
                         routine=[("Sleep", 0), ("Prayer", 22), ("Hygiene", 24), ("Outdoor", 26),
                                  ("Exercise", 30), ("Cooking", 32), ("Eating", 35), ("Outdoor", 37),
                                  ("Rest", 40), ("TV", 44), ("Cooking", 48), ("Eating", 52),
                                  ("Rest", 54), ("Outdoor", 60), ("TV", 64), ("Eating", 66),
                                  ("Outdoor", 68), ("Prayer", 74), ("Cooking", 76), ("Eating", 80),
                                  ("TV", 82), ("Sleep", 90)]),
    "User_Murugan": dict(sex="M", age=75, desc="low step count, long resting periods, early bed",
                         hr=7, step=0.4, door=0.7, meds=[],
                         routine=[("Sleep", 0), ("Prayer", 26), ("Hygiene", 28), ("Rest", 30),
                                  ("Eating", 36), ("Rest", 38), ("TV", 46), ("Eating", 52),
                                  ("Rest", 54), ("TV", 62), ("Eating", 66), ("Rest", 68),
                                  ("Prayer", 74), ("Eating", 78), ("TV", 80), ("Sleep", 86)]),
    "User_Savitha": dict(sex="F", age=70, desc="04:30 prayer, yoga, medication at 08:00/14:00/20:00",
                         hr=-2, step=0.9, door=1.0, meds=[32, 56, 80],
                         routine=[("Sleep", 0), ("Prayer", 18), ("Hygiene", 20), ("Rest", 22),
                                  ("Outdoor", 26), ("Exercise", 28), ("Cooking", 30), ("Eating", 33),
                                  ("Rest", 35), ("TV", 44), ("Cooking", 48), ("Eating", 52),
                                  ("Rest", 54), ("TV", 62), ("Eating", 66), ("Outdoor", 68),
                                  ("Rest", 70), ("Prayer", 74), ("Cooking", 76), ("Eating", 80),
                                  ("TV", 82), ("Sleep", 88)]),
}
ROOM = {"Sleep": "Bedroom", "Prayer": "Bedroom", "Hygiene": "Bathroom", "Outdoor": "Balcony",
        "Exercise": "Living Room", "Rest": "Living Room", "TV": "Living Room",
        "Cooking": "Kitchen", "Eating": "Kitchen"}

# %% [markdown]
# ## 3. One normal day = jittered schedule + sampled sensor values

# %%
def day_schedule(routine, weekend, rng):
    acts = [a for a, _ in routine]
    starts = np.array([s for _, s in routine], dtype=int)
    if weekend:                                   # sleep in ~30 min, morning shifts
        starts[(starts > 0) & (starts < 40)] += 2
    jit = rng.choice([-1, 0, 1], size=len(starts), p=[0.25, 0.5, 0.25])
    jit[0] = 0
    starts = starts + jit
    for i in range(1, len(starts)):               # keep order, >= 1 window each
        starts[i] = max(starts[i], starts[i - 1] + 1)
    starts = np.minimum(starts, WINDOWS_PER_DAY - 1)
    sched = np.empty(WINDOWS_PER_DAY, dtype=object)
    for i, a in enumerate(acts):
        end = starts[i + 1] if i + 1 < len(starts) else WINDOWS_PER_DAY
        sched[starts[i]:end] = a
    # normal variability
    if weekend and rng.random() < 0.5:
        sched[sched == "Exercise"] = "Rest"
    if rng.random() < 0.1:
        morning_out = np.where(sched == "Outdoor")[0]
        sched[morning_out[morning_out < 48]] = "Rest"
    return sched


def sample_window(a, w, prof, day_fx, rng, door_extra=0.0, motion_extra=0.0):
    s = ACT[a]
    hr = rng.normal(s["hr"] + prof["hr"] + day_fx["hr"], s["hr_sd"])
    hr_std = max(0.5, rng.normal(s["hr_std"], 0.5))
    v = dict(heart_rate_mean=hr, heart_rate_std=hr_std,
             heart_rate_min=hr - s["gap_lo"] * rng.uniform(0.8, 1.2),
             heart_rate_max=hr + s["gap_hi"] * rng.uniform(0.8, 1.2),
             accel_x_mean=rng.normal(s["ax"], s["ax_sd"]),
             accel_y_mean=rng.normal(s["ay"], s["ay_sd"]),
             accel_z_mean=rng.normal(s["az"], s["az_sd"]))
    mu = s["steps"] * prof["step"] * day_fx["step"]
    v["step_count_sum"] = 0.0 if mu == 0 else max(0.0, round(rng.normal(mu, s["steps_sd"] * prof["step"])))
    p = min(1.0, s["motion_p"] + motion_extra)
    v["motion_detected_sum"] = float(rng.binomial(15, p))
    v["motion_detected_mean"] = v["motion_detected_sum"] / 15
    v["door_open_sum"] = float(rng.poisson(s["door"] * prof["door"] + door_extra))
    v["smart_plug_on_sum"] = float(rng.binomial(15, s["plug_p"]))
    if w in prof["meds"]:
        v["smart_plug_on_sum"] = min(15.0, v["smart_plug_on_sum"] + 3)   # pill dispenser
    # environment
    light = ENV["light"][w] * day_fx["light"]
    if a != "Sleep" and ENV["light"][w] < 80:
        light = max(light, rng.normal(170, 25))      # lights switched on at night
    if a == "Sleep" and ENV["light"][w] > 80:
        light = light * 0.25                         # curtains / sleeping in
    if a == "Outdoor":
        light *= 1.3
    light = max(1.0, light * rng.lognormal(0, 0.08))
    v["ambient_light_mean"] = light
    v["ambient_light_max"] = light * max(1.0, ENV["light_ratio"][w] * rng.uniform(0.95, 1.05))
    v["env_temperature_mean"] = ENV["tenv"][w] + day_fx["temp"] + rng.normal(0, 0.25)
    v["temperature_sensor_mean"] = (ENV["tsens"][w] + day_fx["temp"] + rng.normal(0, 0.25)
                                    + (1.0 if a == "Outdoor" else 0.0))
    v["humidity_mean"] = ENV["hum"][w] + rng.normal(0, 1.2) + (8.0 if a == "Hygiene" else 0.0)
    return v


def normal_day(prof, d, rng):
    weekend = d % 7 in (5, 6)
    sched = day_schedule(prof["routine"], weekend, rng)
    day_fx = dict(hr=rng.normal(0, 1.5), step=rng.lognormal(0, 0.12),
                  temp=rng.normal(0, 0.8), light=rng.lognormal(0, 0.15))
    visitor = weekend and rng.random() < 0.4
    rows = []
    for w in range(WINDOWS_PER_DAY):
        extra = visitor and 56 <= w <= 64
        rows.append(sample_window(sched[w], w, prof, day_fx, rng,
                                  door_extra=1.5 if extra else 0.0,
                                  motion_extra=0.3 if extra else 0.0))
    df = pd.DataFrame(rows)[RAW_FEATURES]
    df["activity"] = sched
    df["minute"] = np.arange(WINDOWS_PER_DAY) * 15
    df["day"] = d
    df["label"] = 0
    df["anomaly_type"] = ""
    return df, day_fx

# %% [markdown]
# ## 4. Anomaly injection (test days only, raw units, correct time of day)
#
# | Type | When | Duration | Signature |
# |---|---|---|---|
# | prolonged_bathroom | 01:00-04:00 | 45-90 min | bathroom light on, humidity up, almost no motion/steps, lying wrist posture, HR +10-20 |
# | night_wandering | 01:00-04:00 | 1-2 h | steps, motion, lights, doors at night, HR +8-15 |
# | missed_morning_routine | first 2 h after usual wake | 2 h | stays in bed: sleep-like signals, lights low |
# | elevated_resting_hr | during Rest/TV, 10:00-21:00 | 1-2 h | HR +20-30 bpm, HR variability up, activity unchanged |
# | extended_inactivity | 10:00-17:00 | 2-3 h | no steps, no motion, no doors, no appliance use |
# | skipped_meal | lunch or dinner cooking+eating | that block | appliance off, resting signals instead of cooking |

# %%
def rest_hr(prof, day_fx):
    return ACT["Rest"]["hr"] + prof["hr"] + day_fx["hr"]


def inject(df, kind, prof, day_fx, rng):
    """Modify one day in place; return (start_window, end_window) or None."""
    act = df.activity.values
    if kind in ("prolonged_bathroom", "night_wandering"):
        dur = rng.integers(3, 7) if kind == "prolonged_bathroom" else rng.integers(4, 9)
        s = int(rng.integers(4, 16 - dur + 1))
        if not (act[s:s + dur] == "Sleep").all():
            return None
    elif kind == "missed_morning_routine":
        awake = np.where((act != "Sleep") & (np.arange(WINDOWS_PER_DAY) >= 16))[0]
        s, dur = int(awake[0]), 8
    elif kind == "elevated_resting_hr":
        cand = np.where(np.isin(act, ["Rest", "TV"]) & (df.minute.values >= 600)
                        & (df.minute.values <= 1200))[0]
        if len(cand) < 4:
            return None
        dur = int(rng.integers(4, 9))
        s = int(rng.choice(cand))
        dur = min(dur, WINDOWS_PER_DAY - s)
    elif kind == "extended_inactivity":
        dur = int(rng.integers(8, 13))
        s = int(rng.integers(40, 68 - dur + 1))
    elif kind == "skipped_meal":
        meal_start = 44 if rng.random() < 0.5 else 72
        blk = np.where(np.isin(act, ["Cooking", "Eating"]) &
                       (np.arange(WINDOWS_PER_DAY) >= meal_start) &
                       (np.arange(WINDOWS_PER_DAY) < meal_start + 12))[0]
        if len(blk) == 0:
            return None
        s, dur = int(blk[0]), int(blk[-1] - blk[0] + 1)
    e = s + dur - 1
    if df.label.values[max(0, s - 8):e + 9].any():    # keep events apart
        return None
    rhr = rest_hr(prof, day_fx)
    for w in range(s, e + 1):
        v = df.loc[w]
        if kind == "prolonged_bathroom":
            hr = rhr + rng.uniform(10, 20)
            upd = dict(heart_rate_mean=hr, heart_rate_std=rng.uniform(5, 7),
                       accel_x_mean=rng.normal(0.6, 0.1), accel_y_mean=rng.normal(0.0, 0.1),
                       accel_z_mean=rng.normal(0.5, 0.1), step_count_sum=float(rng.integers(0, 20)),
                       motion_detected_sum=float(rng.binomial(15, 0.15)),
                       door_open_sum=1.0 if w == s else 0.0,
                       ambient_light_mean=rng.normal(180, 30),
                       humidity_mean=v.humidity_mean + 6)
        elif kind == "night_wandering":
            hr = rhr + rng.uniform(8, 15)
            upd = dict(heart_rate_mean=hr, heart_rate_std=rng.uniform(3, 5),
                       step_count_sum=max(0.0, round(rng.normal(250, 80) * prof["step"])),
                       accel_x_mean=rng.normal(ACT["Hygiene"]["ax"], 0.1),
                       accel_y_mean=rng.normal(ACT["Hygiene"]["ay"], 0.1),
                       accel_z_mean=rng.normal(ACT["Hygiene"]["az"], 0.05),
                       motion_detected_sum=float(rng.binomial(15, 0.7)),
                       door_open_sum=float(rng.poisson(2)),
                       ambient_light_mean=rng.normal(120, 30))
        elif kind == "missed_morning_routine":
            sw = sample_window("Sleep", w, prof, day_fx, rng)
            sw["ambient_light_mean"] = v.ambient_light_mean * 0.4
            upd = sw
        elif kind == "elevated_resting_hr":
            add = rng.uniform(20, 30)
            upd = dict(heart_rate_mean=v.heart_rate_mean + add,
                       heart_rate_std=v.heart_rate_std + 3,
                       heart_rate_min=v.heart_rate_min + add - 3,
                       heart_rate_max=v.heart_rate_max + add + 5)
        elif kind == "extended_inactivity":
            sw = sample_window("Sleep", w, prof, day_fx, rng)
            upd = {k: sw[k] for k in ["heart_rate_mean", "heart_rate_std", "heart_rate_min",
                                      "heart_rate_max", "accel_x_mean", "accel_y_mean",
                                      "accel_z_mean"]}
            upd.update(step_count_sum=0.0, motion_detected_sum=float(rng.binomial(15, 0.03)),
                       door_open_sum=0.0, smart_plug_on_sum=0.0)
        elif kind == "skipped_meal":
            sw = sample_window("Rest", w, prof, day_fx, rng)
            upd = {k: sw[k] for k in ["heart_rate_mean", "heart_rate_std", "heart_rate_min",
                                      "heart_rate_max", "accel_x_mean", "accel_y_mean",
                                      "accel_z_mean", "step_count_sum", "motion_detected_sum",
                                      "smart_plug_on_sum"]}
        if "heart_rate_mean" in upd and kind in ("prolonged_bathroom", "night_wandering"):
            upd["heart_rate_min"] = upd["heart_rate_mean"] - 6
            upd["heart_rate_max"] = upd["heart_rate_mean"] + 8
        for k, val in upd.items():
            if k in RAW_FEATURES:
                df.at[w, k] = float(val)
        df.at[w, "motion_detected_mean"] = df.at[w, "motion_detected_sum"] / 15
        if "ambient_light_mean" in upd:
            df.at[w, "ambient_light_max"] = df.at[w, "ambient_light_mean"] * 1.1
        df.at[w, "label"] = 1
        df.at[w, "anomaly_type"] = kind
    return (s, e)


ANOMALY_TYPES = ["prolonged_bathroom", "night_wandering", "missed_morning_routine",
                 "elevated_resting_hr", "extended_inactivity", "skipped_meal"]

# %% [markdown]
# ## 5. Generate 42 days x 5 users and save

# %%
all_events, summary = [], []
for user in USERS:
    prof = PROFILES[user]
    days, events = [], []
    for d in range(N_DAYS):
        df, day_fx = normal_day(prof, d, rng)
        if SPLITS["test"][0] <= d <= SPLITS["test"][1]:
            n_ev = rng.choice([0, 1, 2], p=[0.30, 0.55, 0.15])
            kinds = rng.choice(ANOMALY_TYPES, size=n_ev, replace=False)
            for k in kinds:
                for _ in range(10):                   # retry until it fits the day
                    se = inject(df, k, prof, day_fx, rng)
                    if se:
                        off = d * WINDOWS_PER_DAY
                        events.append((se[0] + off, se[1] + off, k, d))
                        break
        days.append(df)
    full = pd.concat(days, ignore_index=True)
    full.to_csv(DATA_PATH / f"{user}_windows.csv", index=False)
    X = full[RAW_FEATURES].values.astype(float)
    tsin = np.sin(2 * np.pi * full.minute.values / 1440)
    tcos = np.cos(2 * np.pi * full.minute.values / 1440)
    X = np.column_stack([X, tsin, tcos])
    np.savez(DATA_PATH / f"{user}.npz", X=X, y=full.label.values, day=full.day.values,
             minute=full.minute.values, activity=full.activity.values.astype(str),
             feature_names=np.array(RAW_FEATURES + ["time_sin", "time_cos"]),
             events=np.array([(s, e) for s, e, _, _ in events], dtype=int).reshape(-1, 2),
             event_types=np.array([k for _, _, k, _ in events]))
    for s, e, k, d in events:
        all_events.append(dict(user=user, day=d, start_time=f"{(s % 96) * 15 // 60:02d}:{(s % 96) * 15 % 60:02d}",
                               duration_min=(e - s + 1) * 15, type=k, start_idx=s, end_idx=e))
    summary.append(dict(user=user, sex=prof["sex"], age=prof["age"], profile=prof["desc"],
                        days=N_DAYS, windows=len(full), anomalous_windows=int(full.label.sum()),
                        events=len(events)))
    print(f"{user:14s} windows={len(full)}  events={len(events)}  "
          f"anomalous windows={int(full.label.sum())}")

pd.DataFrame(all_events).to_csv(DATA_PATH / "events.csv", index=False)
pd.DataFrame(summary).to_csv(DATA_PATH / "data_summary.csv", index=False)
save_json(dict(splits=SPLITS, n_days=N_DAYS, seed=DATA_SEED,
               anomaly_types=ANOMALY_TYPES,
               template_corrections=["Sleep door rate 0.1/window", "Sleep plug 0.5 min/window",
                                     "Exercise HR 102+/-4 bpm"]),
          DATA_PATH / "data_card.json")
print(pd.DataFrame(all_events).type.value_counts())
