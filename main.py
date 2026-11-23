from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SOURCE = Path("data/raw/410255/410255 20221102_1139.xlsx")
CONFIG_PATH = Path(__file__).with_name("config.json")
SPEED = "Скорость (км/ч)"
HEIGHT = "Высота (м)"
COURSE = "Курс"
SEGMENT = "Участок"
ACC = "Ускорение (м/с²)"


def load_report(path, max_gap):
    data = pd.read_excel(path, sheet_name="Сообщения")
    for column in ("Широта", "Долгота", SPEED, HEIGHT, COURSE, "Спутники"):
        data[column] = pd.to_numeric(data[column], errors="coerce")
    for key in ("hdop", "mdas9_err", "p25"):
        values = data["Параметры"].str.extract(
            rf"(?:^|;)\s*{key}:\s*([^;]+)", expand=False
        )
        data[key] = pd.to_numeric(values, errors="coerce")

    data["Время"] = pd.to_datetime(
        data["Время"], format="mixed", dayfirst=True, errors="coerce"
    )
    print(f"Исходных записей: {len(data)}")
    print("Пропуски в исходных столбцах:")
    print(data.drop(columns=["hdop", "mdas9_err", "p25"]).isna().sum().to_string())
    print("Данные датчиков (минимум, медиана, максимум):")
    print(data.select_dtypes("number").describe().loc[["min", "50%", "max"]].T)
    error = data["mdas9_err"]
    print(f"Доля записей с ненулевым кодом ошибки: {error.fillna(0).ne(0).mean():.1%}")
    print(f"Код ошибки отсутствует: {error.isna().sum()}")

    data = data.dropna(subset=["Время"]).sort_values("Время", kind="stable")
    print(f"Повторных отметок времени: {data['Время'].duplicated().sum()}")
    data = data.drop_duplicates("Время").set_index("Время")
    gaps = data.index.to_series().diff()
    interval_counts = gaps.dt.total_seconds().value_counts().head()
    print("Частые интервалы (с):", interval_counts.to_dict())
    return data, gaps.gt(max_gap).cumsum()


def acceleration_outside_limits(acceleration, config):
    return acceleration.lt(config["min_acceleration"]) | acceleration.gt(
        config["max_acceleration"]
    )


def interpolate_short(series, grid, max_gap):
    """Интерполирует только между опорными точками в пределах заданного интервала."""
    anchors = series.dropna()
    combined = anchors.reindex(anchors.index.union(grid))
    times = combined.index.to_series().where(combined.notna())
    short_gap = times.bfill() - times.ffill() <= max_gap
    return combined.interpolate(method="time", limit_area="inside").where(
        short_gap
    ).reindex(grid)


def angle_difference(course):
    return ((course.diff() + 180) % 360 - 180).abs()


def remove_jump_ends(series, jumps):
    return series.mask(jumps | jumps.shift(-1, fill_value=False))


def clean_segment(raw, config, step, max_gap):
    dt = raw.index.to_series().diff().dt.total_seconds()
    gps_bad = ~(
        raw["Спутники"].ge(config["min_satellites"])
        & raw["hdop"].gt(0)
        & raw["hdop"].le(config["max_hdop"])
    )
    # В отчёте код передаётся не в каждой строке. Исключаем ненулевые коды.
    device_error = raw["mdas9_err"].fillna(0).ne(0)
    valid_gps = ~(gps_bad | device_error)
    latitude, longitude = raw["Широта"], raw["Долгота"]
    valid_coordinates = (
        latitude.abs().le(90) & longitude.abs().le(180)
        & ~(latitude.eq(0) & longitude.eq(0))
    )
    latitude = np.radians(latitude.where(valid_gps & valid_coordinates))
    longitude = np.radians(longitude.where(valid_gps & valid_coordinates))
    haversine = (
        np.sin(latitude.diff() / 2) ** 2
        + np.cos(latitude.shift()) * np.cos(latitude)
        * np.sin(longitude.diff() / 2) ** 2
    )
    distance_m = 2 * 6_371_000 * np.arcsin(np.sqrt(haversine.clip(0, 1)))
    coordinate_speed = distance_m / dt * 3.6

    speed = raw[SPEED]
    speed_difference = (coordinate_speed - speed).abs()
    # На малой скорости относительная ошибка слишком чувствительна к шуму GPS.
    speed_tolerance = speed.mul(config["speed_difference_fraction"]).where(
        speed.ge(config["low_speed_threshold_kmh"]), config["low_speed_difference_kmh"]
    )
    speed_mismatch = speed_difference.gt(speed_tolerance)
    previous_change = speed - speed.shift()
    next_change = speed - speed.shift(-1)
    spike_threshold = config["speed_spike_kmh"]
    speed_spike = (
        ~speed.between(0, config["max_speed_kmh"], inclusive="left")
        | (previous_change.gt(spike_threshold) & next_change.gt(spike_threshold))
        | (previous_change.lt(-spike_threshold) & next_change.lt(-spike_threshold))
    )
    speed = speed.mask(~valid_gps | speed_spike | speed_mismatch)
    speed_window = pd.Timedelta(seconds=config["speed_window_seconds"])
    smoothed = speed.rolling(speed_window, center=True).median()
    acceleration_bad = acceleration_outside_limits(smoothed.diff() / 3.6 / dt, config)
    speed = smoothed.where(speed.notna() & ~acceleration_bad)

    height_outside_range = ~raw[HEIGHT].between(
        config["height_min_m"], config["height_max_m"]
    )
    height = raw[HEIGHT].where(valid_gps & ~height_outside_range)
    window = height.rolling(config["height_window_points"], center=True, min_periods=3)
    median = window.median()
    mad = window.apply(
        lambda values: np.nanmedian(np.abs(values - np.nanmedian(values))),
        raw=True,
    )
    # Высота в Excel округлена до метра. Защищаемся от нулевого MAD.
    height_tolerance = config["hampel_factor"] * mad.clip(lower=config["min_hampel_mad_m"])
    hampel = (height - median).abs().gt(height_tolerance)
    height = height.mask(hampel)
    vertical_jump = height.diff().abs().div(dt).gt(config["vertical_limit_mps"])
    height = remove_jump_ends(height, vertical_jump)

    course = raw[COURSE].where(valid_gps & raw[COURSE].between(0, 360)) % 360
    course_jump = (
        angle_difference(course).gt(config["max_course_jump_deg"])
        & raw[SPEED].lt(config["course_low_speed_kmh"])
    )
    course = course.mask(course_jump).dropna()
    # Разворачиваем углы перед интерполяцией через 0°.
    course = pd.Series(np.unwrap(course.to_numpy(), period=360), index=course.index)

    grid = pd.date_range(raw.index[0], raw.index[-1], freq=step, name="Время")
    cleaned = pd.DataFrame({
        SPEED: interpolate_short(speed, grid, max_gap),
        HEIGHT: interpolate_short(height, grid, max_gap),
        COURSE: interpolate_short(course, grid, max_gap) % 360,
    }).dropna(subset=[SPEED])
    counts = {
        "Низкое качество GPS": gps_bad.sum(),
        "Ненулевой код ошибки": device_error.sum(),
        "Расхождение скорости с координатами": speed_mismatch.sum(),
        "Выброс скорости": speed_spike.sum(),
        "Недопустимое ускорение после сглаживания": acceleration_bad.sum(),
        "Высота вне диапазона или отсутствует": height_outside_range.sum(),
        "Выброс высоты по Хэмпелю": hampel.sum(),
        "Скачок вертикальной скорости": vertical_jump.sum(),
        "Скачок курса": course_jump.sum(),
    }
    restored = cleaned.index.difference(speed.dropna().index).size
    return cleaned, counts, restored


def save_comparison(raw, cleaned, output, max_gap):
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    raw_gaps = raw.index.to_series().diff().gt(max_gap)
    clean_gaps = cleaned["Участок"].diff().gt(0)
    for ax, column in zip(axes, (SPEED, HEIGHT)):
        ax.plot(raw.index, raw[column].mask(raw_gaps), color="0.65", label="До очистки")
        ax.plot(cleaned.index, cleaned[column].mask(clean_gaps), label="После очистки")
        ax.set_ylabel(column)
        ax.grid(alpha=0.3)
        ax.legend()
    axes[-1].set_xlabel("Время")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(output / "cleaning.png", dpi=150)
    plt.close(fig)


# Генерация и верификация ездового цикла.
MODES = ("Стоянка", "Разгон", "Установившееся движение", "Торможение")


def runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return edges.reshape(-1, 2)


def split_trips(speed, step, stop_seconds):
    start = 0
    for left, right in runs(speed == 0):
        if (right - left - 1) * step >= stop_seconds:
            part = speed[start:left + 1]
            if np.any(part > 0):
                yield part
            start = right - 1
    if np.any(speed[start:] > 0):
        yield speed[start:]


def microtrips(trips):
    for trip in trips:
        for first, stop in runs(trip > 0):
            if first > 0 and stop < len(trip):
                yield trip[first - 1:stop + 1]


def intervals(speed, step, threshold):
    average = (speed[1:] + speed[:-1]) / 2 / 3.6
    a = np.diff(speed) / (3.6 * step)
    mode = np.select(
        [average == 0, a > threshold, a < -threshold], [0, 1, 3], default=2
    )
    return average, a, mode


def features(speed, step, threshold):
    average, a, mode = intervals(speed, step, threshold)
    seconds = np.bincount(mode, minlength=4) * step
    distance_m = average.sum() * step
    positive_acceleration = (average * np.maximum(a, 0)).sum() * step
    return np.r_[seconds, distance_m, positive_acceleration, speed.max()]


def metric_values(summary):
    seconds = summary[:4].sum()
    distance, weighted_acceleration, peak = summary[4:]
    return np.r_[
        distance / seconds * 3.6,
        peak,
        summary[:4] / seconds * 100,
        weighted_acceleration / distance if distance else 0.0,
    ]


def errors(observed, target):
    delta = np.abs(observed - target)
    percent = np.full(delta.shape, np.inf)
    np.divide(delta * 100, np.abs(target), out=percent, where=target != 0)
    return np.where(delta == 0, 0.0, percent)


def select_microtrips(parts, reference, config):
    step = config["step_seconds"]
    duration = config["duration_seconds"]
    threshold = config["mode_acceleration_threshold"]
    if duration <= 0 or duration % step:
        raise ValueError(f"Длительность цикла должна быть кратна {step} с.")
    # Микросъезд начинается и заканчивается нулём, поэтому его интервалы
    # можно добавить к другим микросъездам без скачка скорости на стыке.
    parts = [v for v in parts if (len(v) - 1) * step <= duration]
    if not parts:
        raise ValueError("Нет полных микросъездов нужной длительности.")
    table = np.array([features(v, step, threshold) for v in parts])
    lengths = table[:, :4].sum(axis=1)
    moving_target = duration * reference[1:4].sum() / reference[:4].sum()
    target = metric_values(reference)
    min_peak = target[1] * (1 - config["max_error_pct"] / 100)
    peaks = np.flatnonzero(table[:, 6] >= min(table[:, 6].max(), min_peak))
    rng = np.random.default_rng(config["seed"])
    best = None
    for _ in range(config["trials"]):
        peak = rng.choice(peaks)
        order = rng.permutation(len(parts))
        order = np.r_[peak, order[order != peak]]
        cumulative = np.cumsum(lengths[order])
        nearest = int(np.searchsorted(cumulative, moving_target))
        for end in range(max(0, nearest - 1), min(len(order), nearest + 2)):
            picked = order[:end + 1]
            stationary_seconds = duration - cumulative[end]
            if stationary_seconds < 0:
                continue
            summary = table[picked].sum(axis=0)
            summary[0] += stationary_seconds
            summary[6] = table[picked, 6].max()
            deviation = errors(metric_values(summary), target)
            score = (deviation.max(), deviation.mean())
            if best is None or score < best[0]:
                best = score, picked, int(stationary_seconds // step)
    if best is None:
        raise ValueError("Для выбранной длительности не получилось собрать цикл.")

    _, picked, idle_steps = best
    # Нулевые интервалы распределяются между микросъездами равномерно.
    idle, extra = divmod(idle_steps, len(picked) + 1)
    result = [np.zeros(1 + idle + (extra > 0))]
    for i, index in enumerate(picked, start=1):
        result.append(parts[index][1:])
        result.append(np.zeros(idle + (i < extra)))
    return np.concatenate(result), len(picked)


def generate(clean, config):
    step = config["step_seconds"]
    threshold = config["mode_acceleration_threshold"]
    blocks = [
        part[SPEED].to_numpy() for _, part in clean.groupby(SEGMENT)
        if len(part) > 1
    ]
    if not blocks:
        raise ValueError("Нужен хотя бы один непрерывный участок с двумя точками.")
    summaries = np.array([features(v, step, threshold) for v in blocks])
    reference = summaries.sum(axis=0)
    reference[6] = summaries[:, 6].max()
    if not reference[4]:
        raise ValueError("В отчёте нет подтверждённого движения.")
    trips = [
        trip for v in blocks
        for trip in split_trips(v, step, config["trip_stop_seconds"])
    ]
    parts = list(microtrips(trips))
    speed, chosen = select_microtrips(parts, reference, config)
    comparison = verification(reference, features(speed, step, threshold), config)
    cycle = pd.DataFrame({
        "Время (с)": np.arange(len(speed)) * step,
        SPEED: speed,
        ACC: np.r_[0.0, np.diff(speed) / (3.6 * step)],
    })
    info = {
        "Длительность очищенных данных (с)": int(reference[:4].sum()),
        "Полный пробег очищенных данных (км)": reference[4] / 1000,
        "Поездок": len(trips),
        "Полных микросъездов": len(parts),
        "Микросъездов в цикле": chosen,
    }
    return cycle, comparison, info


def verification(reference, cycle, config):
    # При сравнении короткого цикла с полной записью пробег и время режимов
    # пересчитываются на длительность цикла.
    factor = cycle[:4].sum() / reference[:4].sum()
    target = np.r_[
        metric_values(reference), reference[:4] * factor, reference[4] * factor / 1000
    ]
    actual = np.r_[metric_values(cycle), cycle[:4], cycle[4] / 1000]
    deviation = errors(actual, target)
    labels = (
        "Средняя скорость, км/ч", "Максимальная скорость, км/ч",
        *(f"{name}, %" for name in MODES),
        "RPA, м/с²",
        *(f"{name}, с" for name in MODES),
        "Пробег, км",
    )
    return pd.DataFrame({
        "Показатель": labels,
        "Очищенные данные": target,
        "Цикл": actual,
        "Отклонение, %": deviation,
        "В допуске": np.where(deviation <= config["max_error_pct"], "Да", "Нет"),
    })


def verification_plots(clean, cycle, folder):
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(cycle["Время (с)"], cycle[SPEED], linewidth=1)
    ax.set(xlabel="Время, с", ylabel=SPEED)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(folder / "cycle.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    cap = max(clean[SPEED].max(), cycle[SPEED].max())
    bins = np.linspace(0, cap, 22)
    # Каждой точке соответствует одинаковое время внутри участков.
    for frame, label in ((clean.dropna(subset=[ACC]), "Очистка"), (cycle.iloc[1:], "Цикл")):
        axes[0].hist(frame[SPEED], bins=bins, density=True, histtype="step", label=label)
        axes[1].scatter(frame[SPEED], frame[ACC], s=5, alpha=0.20, label=label)
    axes[0].set(xlabel=SPEED, ylabel="Плотность")
    axes[1].set(xlabel=SPEED, ylabel=ACC)
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend()
    fig.tight_layout()
    fig.savefig(folder / "comparison.png", dpi=150)
    plt.close(fig)


def main():
    parser = ArgumentParser(description="Очистка GPS-отчёта и генерация цикла")
    parser.add_argument("file", type=Path, nargs="?", default=SOURCE)
    parser.add_argument("--output", type=Path, default=Path("output"))
    parser.add_argument("--duration", type=int, help="Длительность цикла в секундах")
    args = parser.parse_args()

    try:
        config = json.loads(CONFIG_PATH.read_text(encoding="utf-8-sig"))
        if not isinstance(config, dict):
            raise ValueError("В config.json должен быть объект с настройками.")
        step_seconds = config["step_seconds"]
        if type(step_seconds) is not int or step_seconds <= 0:
            raise ValueError("step_seconds должен быть положительным целым числом.")
        step = pd.Timedelta(seconds=step_seconds)
        max_gap = pd.Timedelta(seconds=config["max_gap_seconds"])
    except (OSError, TypeError, ValueError, KeyError) as error:
        parser.error(f"Ошибка в config.json: {error}")

    if args.duration is not None:
        config["duration_seconds"] = args.duration

    raw, segments = load_report(args.file, max_gap)
    if raw.empty:
        parser.error("В отчёте нет записей с корректным временем.")

    results = [
        clean_segment(part, config, step, max_gap) for _, part in raw.groupby(segments)
    ]
    cleaned = pd.concat([table for table, _, _ in results])
    if cleaned.empty:
        parser.error("После очистки не осталось данных о скорости.")

    intervals = cleaned.index.to_series().diff()
    acceleration = cleaned[SPEED].diff() / 3.6 / intervals.dt.total_seconds()
    # После восстановления разрываем участки, если на стыке остался скачок.
    jump = intervals.eq(step) & acceleration_outside_limits(acceleration, config)
    new_segment = intervals.ne(step) | jump
    cleaned[SEGMENT] = new_segment.cumsum()
    cleaned[ACC] = acceleration.mask(new_segment)

    # После перехода на равномерную сетку проверяем соседние точки ещё раз.
    dt = intervals.dt.total_seconds()
    height_jump = (
        ~new_segment
        & cleaned[HEIGHT].diff().abs().div(dt).gt(config["vertical_limit_mps"])
    )
    course_jump = (
        ~new_segment
        & angle_difference(cleaned[COURSE]).gt(config["max_course_jump_deg"])
        & cleaned[SPEED].lt(config["course_low_speed_kmh"])
    )
    cleaned[HEIGHT] = remove_jump_ends(cleaned[HEIGHT], height_jump)
    cleaned[COURSE] = remove_jump_ends(cleaned[COURSE], course_jump)
    print(f"Повторная проверка высоты на сетке: {height_jump.sum()} скачков")
    print(f"Повторная проверка курса на сетке: {course_jump.sum()} скачков")
    counts = pd.DataFrame([counts for _, counts, _ in results]).sum()
    restored = sum(restored for _, _, restored in results)
    print("Отмечено исходных записей по правилам (причины могут пересекаться):")
    print(counts.to_string())
    print(
        f"Доля записей с низким качеством GPS: "
        f"{counts['Низкое качество GPS'] / len(raw):.1%}"
    )
    print(f"Исходных разрывов больше {max_gap.total_seconds():g} с: {segments.iloc[-1]}")
    print(f"Скоростей восстановлено на сетке {step_seconds} с: {restored}")
    print(f"Разрывов по ускорению после восстановления: {jump.sum()}")
    print(f"Очищенных точек: {len(cleaned)}, участков: {new_segment.sum()}")

    args.output.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(args.output / "cleaned.csv", encoding="utf-8-sig", float_format="%.6f")
    plt.switch_backend("Agg")
    save_comparison(raw, cleaned, args.output, max_gap)
    try:
        cycle, metrics, info = generate(cleaned, config)
    except ValueError as error:
        parser.error(str(error))
    cycle.to_csv(
        args.output / "cycle.csv", index=False, encoding="utf-8-sig", float_format="%.6f"
    )
    metrics.to_csv(
        args.output / "verification.csv", index=False, encoding="utf-8-sig",
        float_format="%.6f",
    )
    verification_plots(cleaned, cycle, args.output)
    print(f"Поездок: {info['Поездок']}, полных микросъездов: {info['Полных микросъездов']}")
    print(f"Микросъездов в цикле: {info['Микросъездов в цикле']}")
    print(metrics.round(3).to_string(index=False))
    worst = metrics["Отклонение, %"].max()
    print(f"Максимальное отклонение: {worst:.2f}%. Допуск: {config['max_error_pct']}%.")
    return 0 if worst <= config["max_error_pct"] else 1


if __name__ == "__main__":
    raise SystemExit(main())