#!/home/kuzuhara/v/bin/python3
import argparse
import hashlib
import io
import json
import math
import sqlite3
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


# 既存プロジェクトの配置に合わせたデータベースの既定パス。
DEFAULT_KAISEKI_DB = Path(__file__).resolve().with_name("kaiseki.db")
DEFAULT_NUM_DB = Path(__file__).resolve().with_name("num.db")
DEFAULT_MODEL_CACHE_DB = Path(__file__).resolve().with_name("angle_model_cache.db")

# 7つの盤を扱う。1〜3は NUMBERS3、4〜7は NUMBERS4。
DISK_KEYS = (
    ("num3", 1),
    ("num3", 2),
    ("num3", 3),
    ("num4", 4),
    ("num4", 5),
    ("num4", 6),
    ("num4", 7),
)

# これは OCR / 解析コード側で使っている数字の並び順と同じ。
# 0 の位置を基準として、最終ポインタ角度がどのステップに最も近いかを見て
# 当たり数字を決める。
NUMBER_ORDERS_CLOCKWISE = (
    "0123456789",
    "0741852963",
    "0987654321",
    "0369258147",
    "0123456789",
    "0741852963",
    "0987654321",
)


MODEL_CACHE_VERSION = "pytorch-mlp-v4"


@dataclass(frozen=True)
class SampleRow:
    no: int
    draw_date: date
    game: str
    disk_index: int
    witness1_name: Optional[str]
    witness2_name: Optional[str]
    initial_angle: float
    final_angle: float
    delta_angle: float
    hit_angle: float


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_angle(angle: float) -> float:
    return angle % 360.0


def signed_angle_diff(a: float, b: float) -> float:
    # 角度差は 0〜360 の循環値なので、符号付きの円周差を使う。
    return ((a - b + 180.0) % 360.0) - 180.0


def unsigned_angle_diff(a: float, b: float) -> float:
    return abs(signed_angle_diff(a, b))


def forward_angle_diff(start: float, end: float) -> float:
    # 角度の回転量は 0〜360° の円周上で計算する。
    return (end - start) % 360.0


def angle_to_vector(angle: float) -> Tuple[float, float]:
    rad = math.radians(angle)
    return (math.sin(rad), math.cos(rad))


def vector_to_angle(sin_value: float, cos_value: float) -> float:
    return normalize_angle(math.degrees(math.atan2(sin_value, cos_value)))


def circular_mean(angles: Sequence[float]) -> float:
    if not angles:
        return 0.0
    sin_sum = sum(math.sin(math.radians(a)) for a in angles)
    cos_sum = sum(math.cos(math.radians(a)) for a in angles)
    return vector_to_angle(sin_sum, cos_sum)


def circular_std_deg(angles: Sequence[float]) -> float:
    # 円周上の分散なので、結果ベクトルの長さから標準偏差を近似的に求める。
    if not angles:
        return 180.0
    n = float(len(angles))
    sin_sum = sum(math.sin(math.radians(a)) for a in angles)
    cos_sum = sum(math.cos(math.radians(a)) for a in angles)
    r = math.sqrt(sin_sum * sin_sum + cos_sum * cos_sum) / n
    r = min(max(r, 1e-9), 1.0)
    return math.degrees(math.sqrt(-2.0 * math.log(r)))


def parse_draw_date(value: str) -> date:
    return datetime.strptime(value, "%Y/%m/%d").date()


def estimate_draw_date(last_known_date: date, draw_count_gap: int) -> date:
    # NUMBERS は平日開催を想定しているので、土日を飛ばして日付を進める。
    current = last_known_date
    remaining = draw_count_gap
    while remaining > 0:
        current += timedelta(days=1)
        if current.weekday() < 5:
            remaining -= 1
    return current


def load_actual_winning_numbers(num_db_path: Path, target_no: int) -> Tuple[Optional[str], Optional[str]]:
    """指定Noの実当選番号を返す。存在しない場合は None を返す。"""
    connection = sqlite3.connect(num_db_path)
    try:
        n3 = connection.execute('SELECT "当選数字" FROM num3 WHERE No = ?', (target_no,)).fetchone()
        n4 = connection.execute('SELECT "当選数字" FROM num4 WHERE No = ?', (target_no,)).fetchone()
    finally:
        connection.close()
    return (n3[0] if n3 else None, n4[0] if n4 else None)


def ensure_model_cache_database(cache_db_path: Path) -> None:
    """モデル学習のキャッシュDBを初期化し、モデル変更時は古い結果を破棄する。"""
    connection = sqlite3.connect(cache_db_path)
    try:
        with connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS model_cache_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS model_training_cache (
                    model_key TEXT NOT NULL,
                    target_no INTEGER NOT NULL,
                    state_blob BLOB NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (model_key, target_no)
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS model_training_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    model_version TEXT NOT NULL,
                    model_key TEXT NOT NULL,
                    target_no INTEGER NOT NULL,
                    train_rows INTEGER NOT NULL,
                    hidden_size INTEGER NOT NULL,
                    learning_rate REAL NOT NULL,
                    epochs INTEGER NOT NULL,
                    used_warm_start INTEGER NOT NULL,
                    validation_mae_degrees REAL,
                    next_hidden_size INTEGER NOT NULL,
                    next_learning_rate REAL NOT NULL,
                    next_epochs INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS model_policy_decisions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    model_version TEXT NOT NULL,
                    target_no INTEGER NOT NULL,
                    policy_mode TEXT NOT NULL,
                    decision TEXT NOT NULL,
                    previous_validation_mae_degrees REAL,
                    current_validation_mae_degrees REAL,
                    recommended_hidden_size INTEGER NOT NULL,
                    recommended_learning_rate REAL NOT NULL,
                    recommended_epochs INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            row = connection.execute(
                'SELECT value FROM model_cache_meta WHERE key = "model_version"'
            ).fetchone()
            current_version = row[0] if row else None
            if current_version != MODEL_CACHE_VERSION:
                connection.execute('DELETE FROM model_training_cache')
                connection.execute('DELETE FROM model_training_runs')
                connection.execute('DELETE FROM model_policy_decisions')
                connection.execute(
                    'INSERT OR REPLACE INTO model_cache_meta(key, value) VALUES("model_version", ?)',
                    (MODEL_CACHE_VERSION,),
                )
    finally:
        connection.close()


def training_hidden_target(train_rows: int) -> int:
    """学習データ量に応じた推奨 hidden の下限を返す。"""
    if train_rows < 120:
        return 64
    if train_rows < 250:
        return 96
    if train_rows < 500:
        return 128
    if train_rows < 900:
        return 160
    return 192


def default_hyperparameters_by_data(train_rows: int) -> Tuple[int, float, int]:
    """履歴が無いときの初期デフォルトを、データ量に応じて決める。"""
    hidden = training_hidden_target(train_rows)
    if hidden <= 64:
        return hidden, 0.010, 500
    if hidden <= 96:
        return hidden, 0.009, 650
    if hidden <= 128:
        return hidden, 0.008, 800
    return hidden, 0.007, 950


def recent_training_history(cache_db_path: Path, limit: int = 5) -> List[Tuple[int, float, int, Optional[float]]]:
    """直近の学習履歴を取得して、改善傾向を判定できるようにする。"""
    connection = sqlite3.connect(cache_db_path)
    try:
        rows = connection.execute(
            """
            SELECT hidden_size, learning_rate, epochs, validation_mae_degrees
            FROM model_training_runs
            WHERE model_version = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (MODEL_CACHE_VERSION, limit),
        ).fetchall()
    finally:
        connection.close()
    return [
        (int(hidden), float(lr), int(epochs), validation_mae)
        for hidden, lr, epochs, validation_mae in rows
    ]


def history_based_hyperparameter_hint(
    cache_db_path: Path,
    train_rows: int,
) -> Optional[Tuple[int, float, int]]:
    """履歴の改善傾向を見て、次回の hidde/lr/epochs を緩やかに調整する。"""
    history = recent_training_history(cache_db_path, limit=8)
    if not history:
        return None

    valid_mae = [mae for _, _, _, mae in history if mae is not None]
    if not valid_mae:
        return None

    recent = history[:3]
    prev = history[3:6]
    recent_mae = [mae for _, _, _, mae in recent if mae is not None]
    prev_mae = [mae for _, _, _, mae in prev if mae is not None]

    last_hidden, last_lr, last_epochs, last_mae = history[0]
    base_hidden, base_lr, base_epochs = default_hyperparameters_by_data(train_rows)
    default_candidate = (max(base_hidden, last_hidden), last_lr, max(300, last_epochs))

    if len(recent_mae) >= 2 and len(prev_mae) >= 2:
        recent_avg = sum(recent_mae) / len(recent_mae)
        prev_avg = sum(prev_mae) / len(prev_mae)
        if recent_avg < prev_avg * 0.92:
            # 改善継続中なので、過学習を避けるため epochs を少し減らしつつ、hidden は維持する。
            return (
                max(base_hidden, last_hidden),
                max(0.0035, min(last_lr * 0.92, 0.01)),
                max(300, int(last_epochs * 0.9)),
            )
        if recent_avg > prev_avg * 1.08:
            # 改善が止まっているため、モデルを少し大きくして学習量を増やす。
            return (
                min(256, max(base_hidden, int(last_hidden * 1.25))),
                max(0.003, min(last_lr * 0.9, 0.01)),
                min(2200, max(400, int(last_epochs * 1.15))),
            )

    if last_mae is not None and last_mae > 80.0:
        return (
            min(256, max(base_hidden, last_hidden + 16)),
            max(0.003, min(last_lr * 0.9, 0.01)),
            min(2200, max(400, int(last_epochs * 1.15))),
        )

    return default_candidate


def propose_next_hyperparameters(
    train_rows: int,
    hidden_size: int,
    learning_rate: float,
    epochs: int,
    validation_mae: Optional[float],
    used_warm_start: bool,
) -> Tuple[int, float, int]:
    """今回の結果から、次回の hidden/lr/epochs を提案する。

    単発の結果だけでなく、過去の改善傾向を見て、学習の自動調整を安定化させる。
    学習が改善していれば、epochs をやや減らして計算量を抑え、改善が止まれば
    hidden を少し増やして表現力を上げる。
    """
    base_hidden = max(hidden_size, training_hidden_target(train_rows))
    next_hidden = base_hidden
    next_lr = learning_rate
    next_epochs = epochs

    if validation_mae is None:
        next_epochs = min(max(350, int(epochs * 0.9) if used_warm_start else int(epochs * 1.1)), 2200)
        return next_hidden, round(max(0.003, min(next_lr, 0.02)), 6), next_epochs

    if validation_mae > 100.0:
        next_hidden = min(max(base_hidden, hidden_size * 2), 256)
        next_epochs = min(int(epochs * 1.25), 2200)
        next_lr = max(0.003, learning_rate * 0.85)
    elif validation_mae > 75.0:
        next_hidden = min(max(base_hidden, hidden_size + 16), 224)
        next_epochs = min(int(epochs * 1.10), 2000)
        next_lr = max(0.0035, learning_rate * 0.92)
    elif validation_mae > 55.0:
        next_hidden = max(base_hidden, hidden_size)
        next_epochs = max(300, int(epochs * (0.95 if used_warm_start else 1.0)))
        next_lr = max(0.004, min(learning_rate, 0.01))
    else:
        next_hidden = max(base_hidden, hidden_size)
        next_epochs = max(240, int(epochs * (0.80 if used_warm_start else 0.90)))
        next_lr = max(0.0045, min(learning_rate * 1.02, 0.01))

    return next_hidden, round(next_lr, 6), next_epochs


def load_latest_hyperparameter_recommendation(cache_db_path: Path) -> Optional[Tuple[int, float, int]]:
    """過去実行から、次回推奨の hidden/lr/epochs を取得する。"""
    connection = sqlite3.connect(cache_db_path)
    try:
        row = connection.execute(
            """
            SELECT next_hidden_size, next_learning_rate, next_epochs
            FROM model_training_runs
            WHERE model_version = ?
            ORDER BY id DESC
            LIMIT 1
            """,
            (MODEL_CACHE_VERSION,),
        ).fetchone()
    finally:
        connection.close()
    if row is None:
        return None
    return int(row[0]), float(row[1]), int(row[2])


def load_latest_training_run(cache_db_path: Path) -> Optional[Dict[str, object]]:
    """直近の学習実行を1件返す。"""
    connection = sqlite3.connect(cache_db_path)
    try:
        row = connection.execute(
            """
            SELECT
                id, target_no, hidden_size, learning_rate, epochs,
                validation_mae_degrees, next_hidden_size, next_learning_rate, next_epochs
            FROM model_training_runs
            WHERE model_version = ?
            ORDER BY id DESC
            LIMIT 1
            """,
            (MODEL_CACHE_VERSION,),
        ).fetchone()
    finally:
        connection.close()
    if row is None:
        return None
    return {
        "id": int(row[0]),
        "target_no": int(row[1]),
        "hidden_size": int(row[2]),
        "learning_rate": float(row[3]),
        "epochs": int(row[4]),
        "validation_mae": (float(row[5]) if row[5] is not None else None),
        "next_hidden_size": int(row[6]),
        "next_learning_rate": float(row[7]),
        "next_epochs": int(row[8]),
    }


def clear_cached_training_state(cache_db_path: Path) -> None:
    """学習済み重みキャッシュだけをクリアする。"""
    connection = sqlite3.connect(cache_db_path)
    try:
        with connection:
            connection.execute("DELETE FROM model_training_cache")
    finally:
        connection.close()


def resolve_hyperparameters(
    cache_db_path: Path,
    target_no: int,
    train_rows: int,
    requested_hidden: Optional[int],
    requested_lr: Optional[float],
    requested_epochs: Optional[int],
) -> Tuple[int, float, int, Dict[str, object]]:
    """引数と直近実行履歴から、今回の学習条件を決める。

    自動時のルール:
      - target_no が前回より古い: 初期値へ戻す
      - target_no が前回より新しい: 前回と同じ条件を使う
      - target_no が前回と同じ: 前回が記録した次回条件を使う
    """
    default_hidden, default_lr, default_epochs = default_hyperparameters_by_data(train_rows)
    latest_run = load_latest_training_run(cache_db_path)
    selection = {
        "policy_mode": "default_initial",
        "clear_cached_state": False,
        "previous_target_no": None,
        "previous_validation_mae": None,
        "previous_hidden_size": None,
        "previous_learning_rate": None,
        "previous_epochs": None,
    }

    if requested_hidden is not None or requested_lr is not None or requested_epochs is not None:
        hidden = requested_hidden if requested_hidden is not None else default_hidden
        lr = requested_lr if requested_lr is not None else default_lr
        epochs = requested_epochs if requested_epochs is not None else default_epochs
        selection["policy_mode"] = "manual_override"
    elif latest_run is None:
        hidden, lr, epochs = default_hidden, default_lr, default_epochs
        selection["policy_mode"] = "default_initial"
    else:
        prev_no = int(latest_run["target_no"])
        selection["previous_target_no"] = prev_no
        selection["previous_validation_mae"] = latest_run["validation_mae"]
        selection["previous_hidden_size"] = int(latest_run["hidden_size"])
        selection["previous_learning_rate"] = float(latest_run["learning_rate"])
        selection["previous_epochs"] = int(latest_run["epochs"])
        if target_no < prev_no:
            hidden, lr, epochs = default_hidden, default_lr, default_epochs
            selection["policy_mode"] = "older_no_reset_default"
        elif target_no > prev_no:
            hidden = int(latest_run["hidden_size"])
            lr = float(latest_run["learning_rate"])
            epochs = int(latest_run["epochs"])
            selection["policy_mode"] = "newer_no_reuse_previous"
        else:
            hidden = int(latest_run["next_hidden_size"])
            lr = float(latest_run["next_learning_rate"])
            epochs = int(latest_run["next_epochs"])
            selection["policy_mode"] = "same_no_use_next"
            selection["clear_cached_state"] = True

    if hidden <= 0:
        raise ValueError("hidden must be positive")
    if lr <= 0:
        raise ValueError("lr must be positive")
    if epochs <= 0:
        raise ValueError("epochs must be positive")

    return int(hidden), float(lr), int(epochs), selection


def record_training_run(
    cache_db_path: Path,
    model_key: str,
    target_no: int,
    train_rows: int,
    hidden_size: int,
    learning_rate: float,
    epochs: int,
    used_warm_start: bool,
    validation_mae: Optional[float],
    selection_info: Optional[Dict[str, object]] = None,
) -> Tuple[int, float, int, str]:
    """今回の学習結果を保存し、次回推奨パラメータと方針を記録する。"""
    next_hidden, next_lr, next_epochs = propose_next_hyperparameters(
        train_rows=train_rows,
        hidden_size=hidden_size,
        learning_rate=learning_rate,
        epochs=epochs,
        validation_mae=validation_mae,
        used_warm_start=used_warm_start,
    )
    policy_mode = str((selection_info or {}).get("policy_mode", "default_initial"))
    decision = "keep_explore_next"
    previous_mae = (selection_info or {}).get("previous_validation_mae")

    # 同一 No の繰り返しで悪化したときは、次回条件を戻すか探索継続かを自動判定する。
    if policy_mode == "same_no_use_next" and previous_mae is not None and validation_mae is not None:
        previous_hidden = int((selection_info or {}).get("previous_hidden_size", hidden_size))
        previous_lr = float((selection_info or {}).get("previous_learning_rate", learning_rate))
        previous_epochs = int((selection_info or {}).get("previous_epochs", epochs))
        if validation_mae > float(previous_mae) + 1.0:
            # 悪化した場合は一旦戻す（再現性優先）。
            decision = "rollback_previous_params"
            next_hidden, next_lr, next_epochs = previous_hidden, previous_lr, previous_epochs
        elif validation_mae < float(previous_mae) - 1.0:
            # 明確に改善した場合は、探索を継続する。
            decision = "continue_exploration"
        else:
            # 横ばいの場合は別条件を少し探索する。
            decision = "try_alternative_nearby"
            next_hidden = min(256, max(previous_hidden, hidden_size + 8))
            next_lr = round(max(0.003, min(learning_rate * 0.96, 0.01)), 6)
            next_epochs = min(2200, max(320, int(epochs * 1.05)))

    connection = sqlite3.connect(cache_db_path)
    try:
        with connection:
            cursor = connection.execute(
                """
                INSERT INTO model_training_runs (
                    model_version, model_key, target_no, train_rows,
                    hidden_size, learning_rate, epochs, used_warm_start,
                    validation_mae_degrees, next_hidden_size, next_learning_rate,
                    next_epochs, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    MODEL_CACHE_VERSION,
                    model_key,
                    target_no,
                    train_rows,
                    hidden_size,
                    learning_rate,
                    epochs,
                    1 if used_warm_start else 0,
                    validation_mae,
                    next_hidden,
                    next_lr,
                    next_epochs,
                    now_iso(),
                ),
            )
            connection.execute(
                """
                INSERT INTO model_policy_decisions (
                    model_version, target_no, policy_mode, decision,
                    previous_validation_mae_degrees, current_validation_mae_degrees,
                    recommended_hidden_size, recommended_learning_rate, recommended_epochs, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    MODEL_CACHE_VERSION,
                    target_no,
                    policy_mode,
                    decision,
                    previous_mae,
                    validation_mae,
                    next_hidden,
                    next_lr,
                    next_epochs,
                    now_iso(),
                ),
            )
    finally:
        connection.close()

    return next_hidden, next_lr, next_epochs, decision


def load_cached_model_state(cache_db_path: Path, model_key: str, target_no: int) -> Optional[bytes]:
    connection = sqlite3.connect(cache_db_path)
    try:
        row = connection.execute(
            'SELECT state_blob FROM model_training_cache WHERE model_key = ? AND target_no <= ? ORDER BY target_no DESC LIMIT 1',
            (model_key, target_no),
        ).fetchone()
        return row[0] if row else None
    finally:
        connection.close()


def save_cached_model_state(cache_db_path: Path, model_key: str, target_no: int, state_blob: bytes) -> None:
    connection = sqlite3.connect(cache_db_path)
    try:
        with connection:
            connection.execute(
                'INSERT OR REPLACE INTO model_training_cache(model_key, target_no, state_blob, created_at) VALUES (?, ?, ?, ?)',
                (model_key, target_no, state_blob, now_iso()),
            )
    finally:
        connection.close()


def ensure_learning_tables(connection: sqlite3.Connection) -> None:
    with connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS angle_learning_samples (
                No INTEGER NOT NULL,
                draw_date TEXT NOT NULL,
                weekday INTEGER NOT NULL,
                game TEXT NOT NULL CHECK (game IN ('num3', 'num4')),
                disk_index INTEGER NOT NULL CHECK (disk_index BETWEEN 1 AND 7),
                witness1_name TEXT,
                witness2_name TEXT,
                initial_angle_degrees REAL NOT NULL,
                final_angle_degrees REAL NOT NULL,
                delta_angle_degrees REAL NOT NULL,
                hit_angle_degrees REAL NOT NULL,
                source TEXT NOT NULL DEFAULT 'observed',
                created_at TEXT NOT NULL,
                PRIMARY KEY (No, game, disk_index, source)
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS angle_hypothesis_stats (
                target_no INTEGER NOT NULL,
                game TEXT NOT NULL CHECK (game IN ('num3', 'num4')),
                disk_index INTEGER NOT NULL CHECK (disk_index BETWEEN 1 AND 7),
                sample_count INTEGER NOT NULL,
                hit_mean_angle_degrees REAL NOT NULL,
                hit_circular_std_degrees REAL NOT NULL,
                hit_within_36_ratio REAL NOT NULL,
                delta_mean_angle_degrees REAL NOT NULL,
                delta_circular_std_degrees REAL NOT NULL,
                delta_double_ratio REAL NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (target_no, game, disk_index)
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS inferred_historical_angles (
                No INTEGER NOT NULL,
                game TEXT NOT NULL CHECK (game IN ('num3', 'num4')),
                disk_index INTEGER NOT NULL CHECK (disk_index BETWEEN 1 AND 7),
                inferred_initial_angle_degrees REAL,
                inferred_final_angle_degrees REAL,
                inferred_delta_angle_degrees REAL,
                inference_kind TEXT NOT NULL,
                confidence REAL NOT NULL,
                basis_target_no INTEGER,
                created_at TEXT NOT NULL,
                observed_initial_angle_degrees REAL,
                observed_final_angle_degrees REAL,
                PRIMARY KEY (No, game, disk_index, inference_kind, basis_target_no)
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS angle_model_predictions (
                target_no INTEGER NOT NULL,
                game TEXT NOT NULL CHECK (game IN ('num3', 'num4')),
                disk_index INTEGER NOT NULL CHECK (disk_index BETWEEN 1 AND 7),
                predicted_initial_angle_degrees REAL NOT NULL,
                predicted_final_angle_degrees REAL NOT NULL,
                predicted_delta_angle_degrees REAL NOT NULL,
                predicted_hit_angle_degrees REAL NOT NULL,
                double_delta_used INTEGER NOT NULL CHECK (double_delta_used IN (0, 1)),
                train_rows INTEGER NOT NULL,
                validation_mae_degrees REAL,
                model_name TEXT NOT NULL,
                created_at TEXT NOT NULL,
                notes TEXT,
                actual_initial_angle_degrees REAL,
                actual_error_degrees REAL,
                PRIMARY KEY (target_no, game, disk_index, model_name)
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS angle_digit_predictions (
                target_no INTEGER NOT NULL,
                game TEXT NOT NULL CHECK (game IN ('num3', 'num4')),
                disk_index INTEGER NOT NULL CHECK (disk_index BETWEEN 1 AND 7),
                predicted_initial_angle_degrees REAL NOT NULL,
                estimated_zero_angle_degrees REAL NOT NULL,
                predicted_final_angle_degrees REAL NOT NULL,
                predicted_delta_angle_degrees REAL NOT NULL,
                estimated_digit TEXT NOT NULL,
                nearest_digit_distance_degrees REAL NOT NULL,
                candidate_digits TEXT NOT NULL,
                zero_sample_count INTEGER NOT NULL,
                confidence REAL NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (target_no, game, disk_index)
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS angle_forecast_sequences (
                target_no INTEGER NOT NULL PRIMARY KEY,
                target_date TEXT NOT NULL,
                numbers3 TEXT NOT NULL,
                numbers4 TEXT NOT NULL,
                numbers3_best_candidates TEXT NOT NULL,
                numbers4_best_candidates TEXT NOT NULL,
                numbers3_confidence REAL NOT NULL,
                numbers4_confidence REAL NOT NULL,
                validation_mae_degrees REAL,
                train_rows INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                notes TEXT
            )
            """
        )


def load_draw_date_map(num_db_path: Path) -> Dict[int, date]:
    connection = sqlite3.connect(num_db_path)
    try:
        rows = connection.execute('SELECT No, "抽選日" FROM num3').fetchall()
        return {int(no): parse_draw_date(raw_date) for no, raw_date in rows}
    finally:
        connection.close()


def forecast_eligibility_filter(connection: sqlite3.Connection) -> str:
    columns = {
        row[1] for row in connection.execute('PRAGMA table_info("draw_analysis")')
    }
    return "d.forecast_eligible = 1" if "forecast_eligible" in columns else "1 = 1"


def load_observed_samples(
    kaiseki_db_path: Path, draw_date_map: Dict[int, date]
) -> List[SampleRow]:
    connection = sqlite3.connect(kaiseki_db_path)
    connection.row_factory = sqlite3.Row
    try:
        eligibility_filter = forecast_eligibility_filter(connection)
        rows = connection.execute(
            f"""
            SELECT
                m.No,
                m.game,
                m.disk_index,
                m.initial_angle_degrees,
                m.final_angle_degrees,
                d.witness1_name,
                d.witness2_name
            FROM disk_measurements AS m
            INNER JOIN draw_analysis AS d ON d.No = m.No
            WHERE {eligibility_filter}
            ORDER BY m.No, m.disk_index
            """
        ).fetchall()
    finally:
        connection.close()

    samples: List[SampleRow] = []
    for row in rows:
        draw_no = int(row["No"])
        if draw_no not in draw_date_map:
            continue
        initial_angle = normalize_angle(float(row["initial_angle_degrees"]))
        final_angle = normalize_angle(float(row["final_angle_degrees"]))
        delta_angle = forward_angle_diff(initial_angle, final_angle)
        samples.append(
            SampleRow(
                no=draw_no,
                draw_date=draw_date_map[draw_no],
                game=row["game"],
                disk_index=int(row["disk_index"]),
                witness1_name=row["witness1_name"],
                witness2_name=row["witness2_name"],
                initial_angle=initial_angle,
                final_angle=final_angle,
                delta_angle=delta_angle,
                hit_angle=final_angle,
            )
        )
    return samples


def upsert_learning_samples(
    connection: sqlite3.Connection, samples: Sequence[SampleRow]
) -> None:
    timestamp = now_iso()
    payload = [
        (
            s.no,
            s.draw_date.isoformat(),
            s.draw_date.weekday(),
            s.game,
            s.disk_index,
            s.witness1_name,
            s.witness2_name,
            s.initial_angle,
            s.final_angle,
            s.delta_angle,
            s.hit_angle,
            "observed",
            timestamp,
        )
        for s in samples
    ]
    with connection:
        connection.executemany(
            """
            INSERT INTO angle_learning_samples (
                No, draw_date, weekday, game, disk_index,
                witness1_name, witness2_name,
                initial_angle_degrees, final_angle_degrees,
                delta_angle_degrees, hit_angle_degrees,
                source, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(No, game, disk_index, source) DO UPDATE SET
                draw_date=excluded.draw_date,
                weekday=excluded.weekday,
                witness1_name=excluded.witness1_name,
                witness2_name=excluded.witness2_name,
                initial_angle_degrees=excluded.initial_angle_degrees,
                final_angle_degrees=excluded.final_angle_degrees,
                delta_angle_degrees=excluded.delta_angle_degrees,
                hit_angle_degrees=excluded.hit_angle_degrees,
                created_at=excluded.created_at
            """,
            payload,
        )


def hashed_name_features(name: Optional[str], bins: int = 8) -> List[float]:
    if not name:
        return [0.0] * bins
    digest = hashlib.sha256(name.encode("utf-8")).digest()
    features = [0.0] * bins
    for i in range(4):
        raw = digest[i]
        index = raw % bins
        sign = 1.0 if (raw // bins) % 2 == 0 else -1.0
        features[index] += sign
    return features


def date_cyclic_features(draw_date: date) -> List[float]:
    # 曜日や月日のような循環的な値は、日付の境界で飛びが出ないように正弦波で表す。
    weekday = draw_date.weekday()
    month = draw_date.month
    day = draw_date.day
    return [
        math.sin(2 * math.pi * weekday / 7.0),
        math.cos(2 * math.pi * weekday / 7.0),
        math.sin(2 * math.pi * month / 12.0),
        math.cos(2 * math.pi * month / 12.0),
        math.sin(2 * math.pi * day / 31.0),
        math.cos(2 * math.pi * day / 31.0),
    ]


def build_history_map(samples: Sequence[SampleRow]) -> Dict[Tuple[str, int], List[SampleRow]]:
    history: Dict[Tuple[str, int], List[SampleRow]] = {key: [] for key in DISK_KEYS}
    for sample in samples:
        key = (sample.game, sample.disk_index)
        if key not in history:
            history[key] = []
        history[key].append(sample)
    for key in history:
        history[key].sort(key=lambda item: item.no)
    return history


def compute_hypothesis_stats(
    train_samples: Sequence[SampleRow],
) -> Dict[Tuple[str, int], Dict[str, float]]:
    stats: Dict[Tuple[str, int], Dict[str, float]] = {}
    grouped: Dict[Tuple[str, int], List[SampleRow]] = {}
    for sample in train_samples:
        grouped.setdefault((sample.game, sample.disk_index), []).append(sample)

    for key in DISK_KEYS:
        rows = grouped.get(key, [])
        if not rows:
            stats[key] = {
                "sample_count": 0.0,
                "hit_mean": 0.0,
                "hit_std": 180.0,
                "hit_within_36_ratio": 0.0,
                "delta_mean": 0.0,
                "delta_std": 180.0,
                "delta_double_ratio": 0.0,
            }
            continue

        hit_angles = [row.hit_angle for row in rows]
        delta_angles = [row.delta_angle for row in rows]
        hit_mean = circular_mean(hit_angles)
        delta_mean = circular_mean(delta_angles)

        within_36 = sum(1 for a in hit_angles if unsigned_angle_diff(a, hit_mean) <= 36.0)
        double_like = 0
        for angle in delta_angles:
            base_dist = unsigned_angle_diff(angle, delta_mean)
            doubled_dist = unsigned_angle_diff(angle, normalize_angle(delta_mean * 2.0))
            if doubled_dist + 5.0 < base_dist:
                double_like += 1

        stats[key] = {
            "sample_count": float(len(rows)),
            "hit_mean": hit_mean,
            "hit_std": circular_std_deg(hit_angles),
            "hit_within_36_ratio": within_36 / float(len(rows)),
            "delta_mean": delta_mean,
            "delta_std": circular_std_deg(delta_angles),
            "delta_double_ratio": double_like / float(len(rows)),
        }

    return stats


def load_zero_reference(
    kaiseki_db_path: Path,
    num_db_path: Path,
    target_no: int,
) -> Dict[Tuple[str, int], Dict[str, List[float]]]:
    """ゼロ方向を段階ごとに分けて過去データから読み込む。

    盤のゼロ位置は、初期位置・最終位置・当たり位置ごとに角度が違うことがある。
    そのため、単一のゼロ角度だけで扱うのではなく、各段階ごとの履歴を分けて保持する。
    さらに、曜日別に値が変わる可能性があるので、これは将来予測時の補正に使う。
    """
    # No から日付を引く辞書を作り、曜日ごとの比較ができるようにする。
    date_lookup: Dict[int, date] = {}
    connection = sqlite3.connect(num_db_path)
    try:
        for table_name in ("num3", "num4"):
            rows = connection.execute(f'SELECT No, "抽選日" FROM {table_name}').fetchall()
            for no, raw in rows:
                try:
                   date_lookup[int(no)] = datetime.strptime(raw, "%Y/%m/%d").date()
                except ValueError:
                   pass
    finally:
        connection.close()

    connection = sqlite3.connect(kaiseki_db_path)
    connection.row_factory = sqlite3.Row
    try:
        eligibility_filter = forecast_eligibility_filter(connection)
        rows = connection.execute(
            f"""
            SELECT m.No, m.game, m.disk_index,
                   m.initial_zero_position_angle_degrees,
                   m.final_zero_position_angle_degrees,
                   m.zero_position_angle_degrees
            FROM disk_measurements AS m
            INNER JOIN draw_analysis AS d ON d.No = m.No
            WHERE m.No < ? AND {eligibility_filter}
            ORDER BY m.No, m.disk_index
            """,
            (target_no,),
        ).fetchall()
    finally:
        connection.close()

    zero_map: Dict[Tuple[str, int], Dict[str, List[float]]] = {
        key: {"initial": [], "final": [], "hit": [], "weekday": {wd: [] for wd in range(7)}}
        for key in DISK_KEYS
    }
    for row in rows:
        no = int(row["No"])
        if no not in date_lookup:
            continue
        key = (row["game"], int(row["disk_index"]))
        weekday = date_lookup[no].weekday()
        for stage_name, column_name in (
            ("initial", "initial_zero_position_angle_degrees"),
            ("final", "final_zero_position_angle_degrees"),
            ("hit", "zero_position_angle_degrees"),
        ):
            value = row[column_name]
            if value is not None:
                zero_map.setdefault(key, {"initial": [], "final": [], "hit": [], "weekday": {wd: [] for wd in range(7)}})
                zero_map[key][stage_name].append(float(value))
                zero_map[key]["weekday"].setdefault(weekday, [])
                zero_map[key]["weekday"][weekday].append(float(value))
    return zero_map


def estimate_zero_angle(zero_samples: Sequence[float]) -> float:
    """ゼロ位置の過去履歴から円周平均を計算する。

    角度は 0〜360° の循環値なので、通常の平均ではなく円周平均を使う。
    これにより、359° と 1° が 2° ではなく 2° のずれと見なせる。
    """
    if not zero_samples:
        return 0.0
    return circular_mean(list(zero_samples))


def estimate_zero_angle_with_context(
    zero_reference: Dict[Tuple[str, int], Dict[str, object]],
    key: Tuple[str, int],
    target_date: Optional[date],
    stage: str = "final",
) -> float:
    """曜日ごとの差分を考慮してゼロ位置を推定する。

    履歴が十分ある場合は、同じ曜日のデータを優先して使う。少ない場合は全体平均に
    フォールバックし、予測の破綻を防ぐ。
    """
    stage_map = zero_reference.get(key, {"initial": [], "final": [], "hit": [], "weekday": {}})
    values = list(stage_map.get(stage, []) or stage_map.get("hit", []) or stage_map.get("initial", []))
    if not values:
        return 0.0
    if target_date is not None:
        weekday = target_date.weekday()
        weekday_values = list((stage_map.get("weekday", {}) or {}).get(weekday, []))
        if len(weekday_values) >= 3:
            values = weekday_values
    return estimate_zero_angle(values)


def choose_digit_from_angle(
    zero_angle: float,
    target_angle: float,
    disk_index: int,
    top_n: int = 3,
) -> Tuple[str, float, List[Tuple[str, float, float]]]:
    """ゼロ位置から見た各候補数字を評価して、最も近い数字と上位候補を返す。

    ディスクごとの数字順は固有の順序があるので、同じ角度差でも異なる数字が
    最寄り候補になる。ここでは `NUMBER_ORDERS_CLOCKWISE` に従って、角度差が最小
    になる数字を順に並べる。
    """
    order = NUMBER_ORDERS_CLOCKWISE[disk_index - 1]
    ranked: List[Tuple[str, float, float]] = []
    best_digit = order[0]
    best_distance = 360.0
    for digit_index, digit in enumerate(order):
        expected_angle = normalize_angle(zero_angle - digit_index * 36.0)
        distance = unsigned_angle_diff(expected_angle, target_angle)
        ranked.append((digit, expected_angle, distance))
        if distance < best_distance:
            best_digit = digit
            best_distance = distance
    ranked.sort(key=lambda item: item[2])
    return best_digit, best_distance, ranked[:top_n]


def candidate_probability_from_distances(distances: Sequence[float]) -> List[float]:
    """距離を確率に変換する。

    角度差が小さい候補ほど確率が高くなるように、softmax に近い形で正規化する。
    ここでは近さを逆数のように変換して、総和を 1 に揃える。
    """
    if not distances:
        return []
    scores = [max(0.0, 180.0 - d) for d in distances]
    total = sum(scores)
    if total <= 0.0:
        return [1.0 / float(len(distances)) for _ in distances]
    return [score / total for score in scores]


def neighbor_digits_for_disk(digit: str, disk_index: int) -> Tuple[str, str]:
    """盤ごとの数字配列に従い、指定数字の -1 / +1 隣接数字を返す。"""
    order = NUMBER_ORDERS_CLOCKWISE[disk_index - 1]
    if digit not in order:
        return digit, digit
    index = order.index(digit)
    return order[(index - 1) % len(order)], order[(index + 1) % len(order)]


def build_neighbor_sequences(
    digit_predictions: Dict[Tuple[str, int], Dict[str, object]],
    game: str,
) -> Tuple[str, str, str]:
    """推定数字列と、各桁の -1 / +1 列を返す。"""
    disk_indices = (1, 2, 3) if game == "num3" else (4, 5, 6, 7)
    minus_digits: List[str] = []
    main_digits: List[str] = []
    plus_digits: List[str] = []
    for disk_index in disk_indices:
        estimated_digit = str(digit_predictions[(game, disk_index)]["estimated_digit"])
        minus_digit, plus_digit = neighbor_digits_for_disk(estimated_digit, disk_index)
        minus_digits.append(minus_digit)
        main_digits.append(estimated_digit)
        plus_digits.append(plus_digit)
    return "".join(minus_digits), "".join(main_digits), "".join(plus_digits)


def build_actual_match_marks(
    actual_digits: str,
    predicted_main_digits: str,
    predicted_minus_digits: str,
    predicted_plus_digits: str,
) -> str:
    """実当選数字と予測候補の一致度を、O / - / X で桁ごとに返す。

    - は、正解が本命ではなくても ±1 の候補に近いことを示す。
    端末では見えやすいように '-' を使う。
    """
    marks: List[str] = []
    for actual, main, minus, plus in zip(
        actual_digits,
        predicted_main_digits,
        predicted_minus_digits,
        predicted_plus_digits,
    ):
        if actual == main:
            marks.append("O")
        elif actual == minus or actual == plus:
            marks.append("-")
        else:
            marks.append("X")
    return "".join(marks)


def estimate_digit_predictions(
    predicted_initials: Dict[Tuple[str, int], float],
    zero_reference: Dict[Tuple[str, int], Dict[str, List[float]]],
    hypothesis_stats: Dict[Tuple[str, int], Dict[str, float]],
    target_date: Optional[date] = None,
) -> Dict[Tuple[str, int], Dict[str, object]]:
    """初期角度予測から、ゼロ位置・最終角度・候補数字までを一連で推定する。

    1. PyTorch が初期角度を予測する
    2. 履歴から delta 平均を使って最終角度を推定する
    3. 盤ごとのゼロ方向を曜日を考慮して推定する
    4. 最終角度と各候補数字の位置を比較し、最寄りの数字と上位3候補を選ぶ
    """
    estimates: Dict[Tuple[str, int], Dict[str, object]] = {}
    for key in DISK_KEYS:
        game, disk_index = key
        predicted_initial = normalize_angle(predicted_initials.get(key, 0.0))
        stat = hypothesis_stats.get(key, {})
        if not stat:
            stat = {
                "delta_mean": 0.0,
                "hit_mean": 0.0,
                "delta_double_ratio": 0.0,
            }
        predicted_delta, predicted_final, used_double = choose_delta_and_final(
            predicted_initial, stat
        )

        zero_angle = estimate_zero_angle_with_context(
            zero_reference,
            key,
            target_date,
            stage="final",
        )
        digit, distance, ranked = choose_digit_from_angle(
            zero_angle, predicted_final, disk_index, top_n=3
        )
        probs = candidate_probability_from_distances([item[2] for item in ranked])
        confidence = max(0.0, min(1.0, (1.0 - distance / 180.0) * 0.6 + 0.4 * max(probs)))
        ranked_with_prob = [
            (digit_value, expected_angle, dist_value, probability)
            for (digit_value, expected_angle, dist_value), probability in zip(ranked, probs)
        ]
        stage_values = zero_reference.get(key, {"initial": [], "final": [], "hit": []})
        zero_samples = (
            stage_values.get("final", [])
            or stage_values.get("hit", [])
            or stage_values.get("initial", [])
        )
        estimates[key] = {
            "predicted_initial_angle_degrees": predicted_initial,
            "predicted_delta_angle_degrees": predicted_delta,
            "predicted_final_angle_degrees": predicted_final,
            "estimated_zero_angle_degrees": zero_angle,
            "estimated_digit": digit,
            "nearest_digit_distance_degrees": distance,
            "candidate_digits": ranked,
            "candidate_probabilities": probs,
            "candidate_with_probability": ranked_with_prob,
            "zero_sample_count": len(zero_samples),
            "confidence": confidence,
            "double_delta_used": used_double,
        }
    return estimates


def persist_hypothesis_stats(
    connection: sqlite3.Connection,
    target_no: int,
    stats: Dict[Tuple[str, int], Dict[str, float]],
) -> None:
    timestamp = now_iso()
    rows = []
    for (game, disk_index), item in stats.items():
        rows.append(
            (
                target_no,
                game,
                disk_index,
                int(item["sample_count"]),
                item["hit_mean"],
                item["hit_std"],
                item["hit_within_36_ratio"],
                item["delta_mean"],
                item["delta_std"],
                item["delta_double_ratio"],
                timestamp,
            )
        )
    with connection:
        connection.executemany(
            """
            INSERT INTO angle_hypothesis_stats (
                target_no, game, disk_index, sample_count,
                hit_mean_angle_degrees, hit_circular_std_degrees, hit_within_36_ratio,
                delta_mean_angle_degrees, delta_circular_std_degrees, delta_double_ratio,
                created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(target_no, game, disk_index) DO UPDATE SET
                sample_count=excluded.sample_count,
                hit_mean_angle_degrees=excluded.hit_mean_angle_degrees,
                hit_circular_std_degrees=excluded.hit_circular_std_degrees,
                hit_within_36_ratio=excluded.hit_within_36_ratio,
                delta_mean_angle_degrees=excluded.delta_mean_angle_degrees,
                delta_circular_std_degrees=excluded.delta_circular_std_degrees,
                delta_double_ratio=excluded.delta_double_ratio,
                created_at=excluded.created_at
            """,
            rows,
        )


def find_lag_rows(history_rows: Sequence[SampleRow], current_no: int) -> Tuple[Optional[SampleRow], Optional[SampleRow]]:
    previous = [row for row in history_rows if row.no < current_no]
    if not previous:
        return None, None
    if len(previous) == 1:
        return previous[-1], None
    return previous[-1], previous[-2]


def build_feature_vector(
    draw_no: int,
    draw_date: date,
    game: str,
    disk_index: int,
    witness1_name: Optional[str],
    witness2_name: Optional[str],
    history_map: Dict[Tuple[str, int], List[SampleRow]],
    hypothesis_stats: Dict[Tuple[str, int], Dict[str, float]],
) -> List[float]:
    key = (game, disk_index)
    lag1, lag2 = find_lag_rows(history_map.get(key, []), draw_no)
    stat = hypothesis_stats[key]

    features: List[float] = []

    # 1) 日付によるドリフトを循環表現で取り込む。
    features.extend(date_cyclic_features(draw_date))

    # 2) どのゲーム・どの盤かという識別子を入れる。
    features.append(1.0 if game == "num3" else 0.0)
    features.append(1.0 if game == "num4" else 0.0)
    features.append(disk_index / 7.0)

    # 3) 立会人情報をハッシュ化した特徴量と、有無フラグを入れる。
    features.extend(hashed_name_features(witness1_name))
    features.extend(hashed_name_features(witness2_name))
    features.append(1.0 if witness1_name else 0.0)
    features.append(1.0 if witness2_name else 0.0)

    # 4) 同じ盤の過去 2 回分の遅延特徴量を使って、傾向を取り込む。
    for lag in (lag1, lag2):
        if lag is None:
            features.extend([0.0, 0.0, 0.0, 0.0, 0.0])
            continue
        init_sin, init_cos = angle_to_vector(lag.initial_angle)
        delta_sin, delta_cos = angle_to_vector(lag.delta_angle)
        features.extend([init_sin, init_cos, delta_sin, delta_cos, 1.0])

    # 5) 訓練データの盤別統計量を足して、仮説の基準角度を組み込む。
    hit_sin, hit_cos = angle_to_vector(stat["hit_mean"])
    delta_sin, delta_cos = angle_to_vector(stat["delta_mean"])
    features.extend(
        [
            hit_sin,
            hit_cos,
            delta_sin,
            delta_cos,
            stat["hit_std"] / 180.0,
            stat["delta_std"] / 180.0,
            stat["hit_within_36_ratio"],
            stat["delta_double_ratio"],
            min(stat["sample_count"], 200.0) / 200.0,
        ]
    )
    return features


def choose_delta_and_final(
    predicted_initial: float, stats: Dict[str, float]
) -> Tuple[float, float, bool]:
    delta_single = normalize_angle(stats["delta_mean"])
    delta_double = normalize_angle(delta_single * 2.0)
    hit_mean = normalize_angle(stats["hit_mean"])
    final_single = normalize_angle(predicted_initial + delta_single)
    final_double = normalize_angle(predicted_initial + delta_double)
    dist_single = unsigned_angle_diff(final_single, hit_mean)
    dist_double = unsigned_angle_diff(final_double, hit_mean)
    use_double = stats["delta_double_ratio"] >= 0.10 and dist_double + 2.0 < dist_single
    if use_double:
        return delta_double, final_double, True
    return delta_single, final_single, False


def persist_inferred_historical_angles(
    connection: sqlite3.Connection,
    target_no: int,
    samples: Sequence[SampleRow],
    stats: Dict[Tuple[str, int], Dict[str, float]],
) -> None:
    timestamp = now_iso()
    rows = []
    for sample in samples:
        if sample.no >= target_no:
            continue
        key = (sample.game, sample.disk_index)
        stat = stats[key]
        inferred_delta, inferred_final, _ = choose_delta_and_final(sample.initial_angle, stat)
        confidence = max(
            0.0,
            min(
                1.0,
                0.5 * stat["hit_within_36_ratio"]
                + 0.5 * (1.0 - min(stat["delta_std"], 180.0) / 180.0),
            ),
        )
        rows.append(
            (
                sample.no,
                sample.game,
                sample.disk_index,
                sample.initial_angle,
                inferred_final,
                inferred_delta,
                "hypothesis_delta",
                confidence,
                target_no,
                timestamp,
                sample.initial_angle,
                sample.final_angle,
            )
        )
    with connection:
        connection.executemany(
            """
            INSERT INTO inferred_historical_angles (
                No, game, disk_index,
                inferred_initial_angle_degrees, inferred_final_angle_degrees,
                inferred_delta_angle_degrees, inference_kind, confidence, basis_target_no,
                created_at, observed_initial_angle_degrees, observed_final_angle_degrees
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(No, game, disk_index, inference_kind, basis_target_no) DO UPDATE SET
                inferred_initial_angle_degrees=excluded.inferred_initial_angle_degrees,
                inferred_final_angle_degrees=excluded.inferred_final_angle_degrees,
                inferred_delta_angle_degrees=excluded.inferred_delta_angle_degrees,
                confidence=excluded.confidence,
                created_at=excluded.created_at,
                observed_initial_angle_degrees=excluded.observed_initial_angle_degrees,
                observed_final_angle_degrees=excluded.observed_final_angle_degrees
            """,
            rows,
        )


def train_and_predict(
    target_no: int,
    target_date: date,
    all_samples: Sequence[SampleRow],
    history_map: Dict[Tuple[str, int], List[SampleRow]],
    hypothesis_stats: Dict[Tuple[str, int], Dict[str, float]],
    epochs: int,
    learning_rate: float,
    hidden_size: int,
    seed: int,
    cache_db_path: Path,
    selection_info: Optional[Dict[str, object]] = None,
) -> Tuple[Dict[Tuple[str, int], float], Optional[float], int, Dict[str, object]]:
    # torch を必要になった時だけ import する。これで --help のような簡単な呼び出しでも
    # 環境が不十分なときに落ちずに、用途に応じて明確なエラーを出せる。
    try:
        import torch
    except ModuleNotFoundError as error:
        raise RuntimeError(
            "PyTorch が必要です。pip install torch を実行してください。"
        ) from error

    train_rows = [sample for sample in all_samples if sample.no < target_no]
    if len(train_rows) < 8:
        # 学習データが少なすぎる場合は、過去平均値に戻すフォールバックを使う。
        fallback = {}
        for key in DISK_KEYS:
            fallback[key] = normalize_angle(hypothesis_stats[key]["hit_mean"])
        return fallback, None, len(train_rows), {
            "used_warm_start": False,
            "next_hidden_size": hidden_size,
            "next_learning_rate": learning_rate,
            "next_epochs": epochs,
            "policy_mode": str((selection_info or {}).get("policy_mode", "fallback_short_data")),
            "decision": "fallback_short_data",
        }

    # 教師データを作成する。入力は特徴量、出力は初期角度の方向ベクトルである。
    features: List[List[float]] = []
    labels: List[List[float]] = []
    no_values: List[int] = []
    for sample in train_rows:
        x = build_feature_vector(
            draw_no=sample.no,
            draw_date=sample.draw_date,
            game=sample.game,
            disk_index=sample.disk_index,
            witness1_name=sample.witness1_name,
            witness2_name=sample.witness2_name,
            history_map=history_map,
            hypothesis_stats=hypothesis_stats,
        )
        y_sin, y_cos = angle_to_vector(sample.initial_angle)
        features.append(x)
        labels.append([y_sin, y_cos])
        no_values.append(sample.no)

    # 学習時に未来情報が混ざらないよう、時系列順に分割する。
    sorted_indices = sorted(range(len(no_values)), key=lambda i: no_values[i])
    split_index = max(1, int(len(sorted_indices) * 0.8))
    train_indices = sorted_indices[:split_index]
    val_indices = sorted_indices[split_index:] if split_index < len(sorted_indices) else []

    x_tensor = torch.tensor(features, dtype=torch.float32)
    y_tensor = torch.tensor(labels, dtype=torch.float32)

    torch.manual_seed(seed)
    model = torch.nn.Sequential(
        torch.nn.Linear(x_tensor.shape[1], hidden_size),
        torch.nn.ReLU(),
        torch.nn.Linear(hidden_size, hidden_size),
        torch.nn.ReLU(),
        torch.nn.Linear(hidden_size, 2),
    )

    # 前回学習済みの重みを取り込める場合は初期値として使い、次回予測に活用する。
    model_key = f"{MODEL_CACHE_VERSION}|hidden={hidden_size}|seed={seed}|feature_dim={x_tensor.shape[1]}"
    cached_state_blob = load_cached_model_state(cache_db_path, model_key, target_no)
    used_warm_start = cached_state_blob is not None
    if cached_state_blob is not None:
        with io.BytesIO(cached_state_blob) as fp:
            state_dict = torch.load(fp, map_location="cpu")
        model.load_state_dict(state_dict)

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    mse = torch.nn.MSELoss()

    def normalize_vectors(vectors):
        norm = torch.linalg.norm(vectors, dim=1, keepdim=True).clamp_min(1e-6)
        return vectors / norm

    def angular_distance_deg(predicted: torch.Tensor, true: torch.Tensor) -> torch.Tensor:
        """2次元ベクトルの角度差を、度数法で返す。

        ±1 の近い誤差も学習に反映させるため、単純なベクトル誤差だけでなく
        角度差を考慮した soft loss を入れる。近い誤差ほど重要度を高くする。
        """
        pred_angle = torch.atan2(predicted[:, 0], predicted[:, 1]) * 180.0 / math.pi
        true_angle = torch.atan2(true[:, 0], true[:, 1]) * 180.0 / math.pi
        diff = ((pred_angle - true_angle + 180.0) % 360.0) - 180.0
        return torch.abs(diff)

    for _ in range(epochs):
        model.train()
        prediction = normalize_vectors(model(x_tensor[train_indices]))
        target = y_tensor[train_indices]

        # 完全一致を最優先しつつ、近い誤差を「ほぼ正解に近い学習信号」として扱う。
        loss_main = mse(prediction, target)

        angle_error = angular_distance_deg(prediction, target)
        normalized_error = angle_error / 180.0

        # 近い誤差ほど重みを大きくし、遠い誤差は通常の loss に寄せる。
        # 例: 18° 未満 -> 2.0x, 36° 未満 -> 1.5x, 72° 未満 -> 1.2x, それ以上 -> 1.0x
        neighbor_weight = torch.where(
            angle_error <= 18.0,
            2.0,
            torch.where(
                angle_error <= 36.0,
                1.5,
                torch.where(angle_error <= 72.0, 1.2, 1.0),
            ),
        )
        soft_loss = torch.mean((normalized_error ** 2) * neighbor_weight)

        # 近い誤差の学習信号を引き上げる。完全一致を優先しつつ、近さを強く意識する。
        loss = loss_main + 0.45 * soft_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    validation_mae: Optional[float] = None
    if val_indices:
        model.eval()
        with torch.no_grad():
            val_pred = normalize_vectors(model(x_tensor[val_indices])).cpu().numpy()
            val_true = y_tensor[val_indices].cpu().numpy()
        distances = []
        for pred_vec, true_vec in zip(val_pred, val_true):
            pred_angle = vector_to_angle(float(pred_vec[0]), float(pred_vec[1]))
            true_angle = vector_to_angle(float(true_vec[0]), float(true_vec[1]))
            distances.append(unsigned_angle_diff(pred_angle, true_angle))
        validation_mae = sum(distances) / float(len(distances))

    # 学習済み重みをキャッシュDBへ保存し、次回予測の初期値に再利用する。
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    save_cached_model_state(cache_db_path, model_key, target_no, buffer.getvalue())
    next_hidden, next_lr, next_epochs, decision = record_training_run(
        cache_db_path=cache_db_path,
        model_key=model_key,
        target_no=target_no,
        train_rows=len(train_rows),
        hidden_size=hidden_size,
        learning_rate=learning_rate,
        epochs=epochs,
        used_warm_start=used_warm_start,
        validation_mae=validation_mae,
        selection_info=selection_info,
    )

    # 目標 No 自身の盤データは使わず、それより前の履歴だけで予測する。
    predicted_initials: Dict[Tuple[str, int], float] = {}
    model.eval()
    with torch.no_grad():
        for game, disk_index in DISK_KEYS:
            x = build_feature_vector(
                draw_no=target_no,
                draw_date=target_date,
                game=game,
                disk_index=disk_index,
                witness1_name=None,
                witness2_name=None,
                history_map=history_map,
                hypothesis_stats=hypothesis_stats,
            )
            prediction = model(torch.tensor([x], dtype=torch.float32))[0]
            sin_value, cos_value = normalize_vectors(prediction.unsqueeze(0))[0].tolist()
            predicted_initials[(game, disk_index)] = vector_to_angle(sin_value, cos_value)
    return predicted_initials, validation_mae, len(train_rows), {
        "used_warm_start": used_warm_start,
        "next_hidden_size": next_hidden,
        "next_learning_rate": next_lr,
        "next_epochs": next_epochs,
        "policy_mode": str((selection_info or {}).get("policy_mode", "default_initial")),
        "decision": decision,
    }


def resolve_target_date(target_no: int, draw_date_map: Dict[int, date]) -> date:
    if target_no in draw_date_map:
        return draw_date_map[target_no]
    latest_no = max(draw_date_map)
    latest_date = draw_date_map[latest_no]
    if target_no <= latest_no:
        return latest_date
    return estimate_draw_date(latest_date, target_no - latest_no)


def fetch_actual_initial_angles(
    samples: Sequence[SampleRow], target_no: int
) -> Dict[Tuple[str, int], float]:
    values: Dict[Tuple[str, int], float] = {}
    for sample in samples:
        if sample.no == target_no:
            values[(sample.game, sample.disk_index)] = sample.initial_angle
    return values


def persist_predictions(
    connection: sqlite3.Connection,
    target_no: int,
    predicted_initials: Dict[Tuple[str, int], float],
    hypothesis_stats: Dict[Tuple[str, int], Dict[str, float]],
    actual_initials: Dict[Tuple[str, int], float],
    validation_mae: Optional[float],
    train_rows: int,
) -> None:
    timestamp = now_iso()
    rows = []
    for key in DISK_KEYS:
        game, disk_index = key
        predicted_initial = normalize_angle(predicted_initials[key])
        stat = hypothesis_stats[key]
        predicted_delta, predicted_final, used_double = choose_delta_and_final(
            predicted_initial, stat
        )
        actual_initial = actual_initials.get(key)
        actual_error = (
            unsigned_angle_diff(predicted_initial, actual_initial)
            if actual_initial is not None
            else None
        )
        rows.append(
            (
                target_no,
                game,
                disk_index,
                predicted_initial,
                predicted_final,
                predicted_delta,
                stat["hit_mean"],
                1 if used_double else 0,
                train_rows,
                validation_mae,
                "pytorch-mlp-v1",
                timestamp,
                "trained with No < target_no only; witness for target is unknown",
                actual_initial,
                actual_error,
            )
        )
    with connection:
        connection.executemany(
            """
            INSERT INTO angle_model_predictions (
                target_no, game, disk_index,
                predicted_initial_angle_degrees, predicted_final_angle_degrees,
                predicted_delta_angle_degrees, predicted_hit_angle_degrees,
                double_delta_used, train_rows, validation_mae_degrees,
                model_name, created_at, notes,
                actual_initial_angle_degrees, actual_error_degrees
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(target_no, game, disk_index, model_name) DO UPDATE SET
                predicted_initial_angle_degrees=excluded.predicted_initial_angle_degrees,
                predicted_final_angle_degrees=excluded.predicted_final_angle_degrees,
                predicted_delta_angle_degrees=excluded.predicted_delta_angle_degrees,
                predicted_hit_angle_degrees=excluded.predicted_hit_angle_degrees,
                double_delta_used=excluded.double_delta_used,
                train_rows=excluded.train_rows,
                validation_mae_degrees=excluded.validation_mae_degrees,
                created_at=excluded.created_at,
                notes=excluded.notes,
                actual_initial_angle_degrees=excluded.actual_initial_angle_degrees,
                actual_error_degrees=excluded.actual_error_degrees
            """,
            rows,
        )


def persist_digit_predictions(
    connection: sqlite3.Connection,
    target_no: int,
    digit_predictions: Dict[Tuple[str, int], Dict[str, object]],
) -> None:
    """最終段階（初期角度予測 -> ゼロ位置推定 -> 数字推定）の結果を保存する。"""
    timestamp = now_iso()
    rows = []
    for key in DISK_KEYS:
        estimate = digit_predictions[key]
        candidate_summary = " | ".join(
            f"{digit}:{round(expected_angle, 1)}@{round(distance, 1)}"
            for digit, expected_angle, distance in estimate["candidate_digits"]
        )
        rows.append(
            (
                target_no,
                key[0],
                key[1],
                estimate["predicted_initial_angle_degrees"],
                estimate["estimated_zero_angle_degrees"],
                estimate["predicted_final_angle_degrees"],
                estimate["predicted_delta_angle_degrees"],
                estimate["estimated_digit"],
                estimate["nearest_digit_distance_degrees"],
                candidate_summary,
                estimate["zero_sample_count"],
                estimate["confidence"],
                timestamp,
            )
        )
    with connection:
        connection.executemany(
            """
            INSERT INTO angle_digit_predictions (
                target_no, game, disk_index,
                predicted_initial_angle_degrees, estimated_zero_angle_degrees,
                predicted_final_angle_degrees, predicted_delta_angle_degrees,
                estimated_digit, nearest_digit_distance_degrees,
                candidate_digits, zero_sample_count, confidence, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(target_no, game, disk_index) DO UPDATE SET
                predicted_initial_angle_degrees=excluded.predicted_initial_angle_degrees,
                estimated_zero_angle_degrees=excluded.estimated_zero_angle_degrees,
                predicted_final_angle_degrees=excluded.predicted_final_angle_degrees,
                predicted_delta_angle_degrees=excluded.predicted_delta_angle_degrees,
                estimated_digit=excluded.estimated_digit,
                nearest_digit_distance_degrees=excluded.nearest_digit_distance_degrees,
                candidate_digits=excluded.candidate_digits,
                zero_sample_count=excluded.zero_sample_count,
                confidence=excluded.confidence,
                created_at=excluded.created_at
            """,
            rows,
        )


def persist_forecast_sequences(
    connection: sqlite3.Connection,
    target_no: int,
    target_date: date,
    numbers3: str,
    numbers4: str,
    digit_predictions: Dict[Tuple[str, int], Dict[str, object]],
    validation_mae: Optional[float],
    train_rows: int,
) -> None:
    """最終的な数字列と候補の確率情報を保存する。"""
    timestamp = now_iso()
    sequence3 = json.dumps(
        [
            {
                "disk_index": idx,
                "digit": digit_predictions[("num3", idx)]["estimated_digit"],
                "candidate_digits": [
                    {
                        "digit": d,
                        "expected_angle": round(expected_angle, 2),
                        "distance": round(dist, 2),
                        "probability": round(prob, 4),
                    }
                    for (d, expected_angle, dist), prob in zip(
                        digit_predictions[("num3", idx)]["candidate_digits"],
                        digit_predictions[("num3", idx)]["candidate_probabilities"],
                    )
                ],
            }
            for idx in (1, 2, 3)
        ],
        ensure_ascii=False,
    )
    sequence4 = json.dumps(
        [
            {
                "disk_index": idx,
                "digit": digit_predictions[("num4", idx)]["estimated_digit"],
                "candidate_digits": [
                    {
                        "digit": d,
                        "expected_angle": round(expected_angle, 2),
                        "distance": round(dist, 2),
                        "probability": round(prob, 4),
                    }
                    for (d, expected_angle, dist), prob in zip(
                        digit_predictions[("num4", idx)]["candidate_digits"],
                        digit_predictions[("num4", idx)]["candidate_probabilities"],
                    )
                ],
            }
            for idx in (4, 5, 6, 7)
        ],
        ensure_ascii=False,
    )
    with connection:
        connection.execute(
            """
            INSERT INTO angle_forecast_sequences (
                target_no, target_date, numbers3, numbers4, numbers3_best_candidates,
                numbers4_best_candidates, numbers3_confidence, numbers4_confidence,
                validation_mae_degrees, train_rows, created_at, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(target_no) DO UPDATE SET
                target_date=excluded.target_date,
                numbers3=excluded.numbers3,
                numbers4=excluded.numbers4,
                numbers3_best_candidates=excluded.numbers3_best_candidates,
                numbers4_best_candidates=excluded.numbers4_best_candidates,
                numbers3_confidence=excluded.numbers3_confidence,
                numbers4_confidence=excluded.numbers4_confidence,
                validation_mae_degrees=excluded.validation_mae_degrees,
                train_rows=excluded.train_rows,
                created_at=excluded.created_at,
                notes=excluded.notes
            """,
            (
                target_no,
                target_date.isoformat(),
                numbers3,
                numbers4,
                sequence3,
                sequence4,
                sum(digit_predictions[("num3", idx)]["confidence"] for idx in (1, 2, 3)) / 3.0,
                sum(digit_predictions[("num4", idx)]["confidence"] for idx in (4, 5, 6, 7)) / 4.0,
                validation_mae,
                train_rows,
                timestamp,
                "Forecast built with PyTorch + circular zero-angle estimate + weekday-aware fallback",
            ),
        )


def print_prediction_summary(
    target_no: int,
    target_date: date,
    predicted_initials: Dict[Tuple[str, int], float],
    hypothesis_stats: Dict[Tuple[str, int], Dict[str, float]],
    validation_mae: Optional[float],
    train_rows: int,
    digit_predictions: Dict[Tuple[str, int], Dict[str, object]],
) -> None:
    print(f"target_no={target_no}, target_date={target_date.isoformat()}")
    print(f"train_rows={train_rows}")
    if validation_mae is None:
        print("validation_mae=NA (fallback mode)")
    else:
        print(f"validation_mae={validation_mae:.3f} deg")
    print("game,disk,pred_initial,zero_est,pred_final,pred_delta,double_delta,estimated_digit")
    for key in DISK_KEYS:
        game, disk = key
        predicted_initial = predicted_initials[key]
        stat = hypothesis_stats[key]
        delta, final_angle, use_double = choose_delta_and_final(predicted_initial, stat)
        estimate = digit_predictions[key]
        print(
            f"{game},{disk},{predicted_initial:.2f},{estimate['estimated_zero_angle_degrees']:.2f},"
            f"{final_angle:.2f},{delta:.2f},{int(use_double)},{estimate['estimated_digit']}"
        )


def forecast_numbers_for_no(
    target_no: int,
    kaiseki_db_path: Path,
    num_db_path: Path,
    epochs: int = 600,
    learning_rate: float = 0.01,
    hidden_size: int = 64,
    seed: int = 42,
    selection_info: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    """No を入力して、その回の予測数字列を返すためのラッパー関数。

    これは実行時に便利に使える専用関数で、以下の処理をまとめて実施する。
      - 学習データの準備
      - 0 位置の過去履歴配列の取得
      - PyTorch による初期角度予測
      - 最終角度推定
      - 最寄り数字と上位3候補の決定
      - NUMBERS3 / NUMBERS4 の数字列の組み立て
    """
    draw_date_map = load_draw_date_map(num_db_path)
    samples = load_observed_samples(kaiseki_db_path, draw_date_map)
    if not samples:
        raise RuntimeError("No observed angle rows were found")

    target_date = resolve_target_date(target_no, draw_date_map)
    history_map = build_history_map(samples)
    train_samples = [sample for sample in samples if sample.no < target_no]
    hypothesis_stats = compute_hypothesis_stats(train_samples)
    zero_reference = load_zero_reference(kaiseki_db_path, num_db_path, target_no)

    predicted_initials, validation_mae, train_rows, training_meta = train_and_predict(
        target_no=target_no,
        target_date=target_date,
        all_samples=samples,
        history_map=history_map,
        hypothesis_stats=hypothesis_stats,
        epochs=epochs,
        learning_rate=learning_rate,
        hidden_size=hidden_size,
        seed=seed,
        cache_db_path=DEFAULT_MODEL_CACHE_DB,
        selection_info=selection_info,
    )
    digit_predictions = estimate_digit_predictions(
        predicted_initials=predicted_initials,
        zero_reference=zero_reference,
        hypothesis_stats=hypothesis_stats,
        target_date=target_date,
    )

    numbers3 = "".join(
        digit_predictions[("num3", idx)]["estimated_digit"]
        for idx in (1, 2, 3)
    )
    numbers4 = "".join(
        digit_predictions[("num4", idx)]["estimated_digit"]
        for idx in (4, 5, 6, 7)
    )
    actual_numbers3, actual_numbers4 = load_actual_winning_numbers(num_db_path, target_no)

    return {
        "target_no": target_no,
        "target_date": target_date,
        "train_rows": train_rows,
        "validation_mae": validation_mae,
        "predicted_initials": predicted_initials,
        "digit_predictions": digit_predictions,
        "numbers3": numbers3,
        "numbers4": numbers4,
        "actual_numbers3": actual_numbers3,
        "actual_numbers4": actual_numbers4,
        "training_meta": training_meta,
        "candidates": {
            "num3": {idx: digit_predictions[("num3", idx)]["candidate_digits"] for idx in (1, 2, 3)},
            "num4": {idx: digit_predictions[("num4", idx)]["candidate_digits"] for idx in (4, 5, 6, 7)},
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "No の回を入力すると、それより前の履歴を使って初期角度と当たり数字を予測する。"
        )
    )
    parser.add_argument("target_no", nargs="?", type=int, default=None, help="Target draw No to infer")
    parser.add_argument(
        "--kaiseki-db",
        type=Path,
        default=DEFAULT_KAISEKI_DB,
        help=f"Path to kaiseki.db (default: {DEFAULT_KAISEKI_DB})",
    )
    parser.add_argument(
        "--num-db",
        type=Path,
        default=DEFAULT_NUM_DB,
        help=f"Path to num.db (default: {DEFAULT_NUM_DB})",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Training epochs (未指定時は自動最適化)")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate (未指定時は自動最適化)")
    parser.add_argument("--hidden", type=int, default=None, help="Hidden size (未指定時は自動最適化)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.num_db and not args.num_db.is_file():
        raise FileNotFoundError(f"num db not found: {args.num_db}")
    if args.kaiseki_db and not args.kaiseki_db.is_file():
        raise FileNotFoundError(f"kaiseki db not found: {args.kaiseki_db}")

    # モデルキャッシュDBを先に整備し、モデル版が変わっていれば古い学習結果を消す。
    ensure_model_cache_database(DEFAULT_MODEL_CACHE_DB)

    draw_date_map = load_draw_date_map(args.num_db)
    latest_no = max(draw_date_map)
    if args.target_no is None:
        target_no = latest_no + 1
        silent_feedback = True
    else:
        target_no = args.target_no
        if target_no <= 0:
            raise ValueError("target_no must be positive")
        silent_feedback = False

    samples_for_param = load_observed_samples(args.kaiseki_db, draw_date_map)
    train_rows_for_param = len([sample for sample in samples_for_param if sample.no < target_no])
    hidden_size, learning_rate, epochs, selection_info = resolve_hyperparameters(
        cache_db_path=DEFAULT_MODEL_CACHE_DB,
        target_no=target_no,
        train_rows=train_rows_for_param,
        requested_hidden=args.hidden,
        requested_lr=args.lr,
        requested_epochs=args.epochs,
    )
    if bool(selection_info.get("clear_cached_state")):
        # 同一Noの再試行で次回条件を使うときは、古い重みを混ぜないようにクリアする。
        clear_cached_training_state(DEFAULT_MODEL_CACHE_DB)

    # 将来の No から結果を計算したいときも、専用関数を使えば同じロジックを再利用できる。
    result = forecast_numbers_for_no(
        target_no=target_no,
        kaiseki_db_path=args.kaiseki_db,
        num_db_path=args.num_db,
        epochs=epochs,
        learning_rate=learning_rate,
        hidden_size=hidden_size,
        seed=args.seed,
        selection_info=selection_info,
    )

    # 推定結果を既存の学習用テーブルにも保存して、後で再評価しやすくしておく。
    connection = sqlite3.connect(args.kaiseki_db)
    try:
        ensure_learning_tables(connection)
        samples = load_observed_samples(args.kaiseki_db, draw_date_map)
        if not samples:
            raise RuntimeError("No observed angle rows were found")
        upsert_learning_samples(connection, samples)
        train_samples = [sample for sample in samples if sample.no < target_no]
        hypothesis_stats = compute_hypothesis_stats(train_samples)
        persist_hypothesis_stats(connection, target_no, hypothesis_stats)
        persist_inferred_historical_angles(
            connection=connection,
            target_no=target_no,
            samples=samples,
            stats=hypothesis_stats,
        )
        actual_initials = fetch_actual_initial_angles(samples, target_no)
        persist_predictions(
            connection=connection,
            target_no=target_no,
            predicted_initials=result["predicted_initials"],
            hypothesis_stats=hypothesis_stats,
            actual_initials=actual_initials,
            validation_mae=result["validation_mae"],
            train_rows=result["train_rows"],
        )
        persist_digit_predictions(
            connection=connection,
            target_no=target_no,
            digit_predictions=result["digit_predictions"],
        )
        persist_forecast_sequences(
            connection=connection,
            target_no=target_no,
            target_date=result["target_date"],
            numbers3=result["numbers3"],
            numbers4=result["numbers4"],
            digit_predictions=result["digit_predictions"],
            validation_mae=result["validation_mae"],
            train_rows=result["train_rows"],
        )
    finally:
        connection.close()

    if not silent_feedback:
        print(f"hyperparams: hidden={hidden_size}, lr={learning_rate}, epochs={epochs}")
        print_prediction_summary(
            target_no=target_no,
            target_date=result["target_date"],
            predicted_initials=result["predicted_initials"],
            hypothesis_stats=compute_hypothesis_stats(
                [sample for sample in load_observed_samples(args.kaiseki_db, draw_date_map) if sample.no < target_no]
            ),
            validation_mae=result["validation_mae"],
            train_rows=result["train_rows"],
            digit_predictions=result["digit_predictions"],
        )

    numbers3_minus, numbers3_main, numbers3_plus = build_neighbor_sequences(result["digit_predictions"], "num3")
    numbers4_minus, numbers4_main, numbers4_plus = build_neighbor_sequences(result["digit_predictions"], "num4")

    if not silent_feedback:
        training_meta = result.get("training_meta", {})
        used_warm_start = int(bool(training_meta.get("used_warm_start", False)))
        print(f"param_policy={training_meta.get('policy_mode')}")
        print(f"policy_decision={training_meta.get('decision')}")
        print(f"warm_start={used_warm_start}")
        print(
            "next_hyperparams:"
            f" hidden={training_meta.get('next_hidden_size')},"
            f" lr={training_meta.get('next_learning_rate')},"
            f" epochs={training_meta.get('next_epochs')}"
        )

    print("numbers3(-1)=" + numbers3_minus)
    print("numbers3(0)=" + numbers3_main)
    print("numbers3(+1)=" + numbers3_plus)
    print("numbers4(-1)=" + numbers4_minus)
    print("numbers4(0)=" + numbers4_main)
    print("numbers4(+1)=" + numbers4_plus)

    # 実当選番号が存在する回だけ、最後に正解値を表示する。
    if result.get("actual_numbers3") is not None and result.get("actual_numbers4") is not None:
        actual_numbers3 = str(result["actual_numbers3"])
        actual_numbers4 = str(result["actual_numbers4"])
        marks3 = build_actual_match_marks(
            actual_numbers3,
            numbers3_main,
            numbers3_minus,
            numbers3_plus,
        )
        marks4 = build_actual_match_marks(
            actual_numbers4,
            numbers4_main,
            numbers4_minus,
            numbers4_plus,
        )
        print(f"actual_numbers3={actual_numbers3}({marks3})")
        print(f"actual_numbers4={actual_numbers4}({marks4})")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
