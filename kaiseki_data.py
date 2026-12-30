#!/usr/bin/env python3
"""kaiseki_集計t.csv の円盤別分析と、次回あたり数字の実験的予測。

使い方:
    python kaiseki_data.py
    python kaiseki_data.py --epochs 400 --database kaiseki_data.db

当たり数字は予測対象です。その回の「あたり数字角度」や当たり数字から
計算された角度差は答えを含むため、モデルの入力には使いません。
"""

import argparse
import csv
import json
import math
import sqlite3
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np


MODEL_VERSION = "disk-digit-mlp-v1"
TARGET_FIELD = "あたり数字"
REQUIRED_FIELDS = (
    "No",
    "ディスクNO",
    TARGET_FIELD,
    "初期角度",
    "最終角度",
    "あたり数字角度",
    "今回初期角度-前回最終角度",
    "最終角度-初期角度",
    "あたり角度-最終角度",
    "あたり角度-初期角度",
    "立会者名1",
    "立会者名2",
)


@dataclass(frozen=True)
class Draw:
    """CSVの1行を、計算で使いやすい値に変換した抽せんデータ。"""

    number: int
    disk: str
    digit: int
    initial_angle: Optional[int]
    final_angle: Optional[int]


def parse_angle(value: str, column: str, number: int, disk: str) -> Optional[int]:
    """角度を読み取り、UNKは欠損として扱う。角度は0〜359度に限る。"""
    value = value.strip()
    if value == "UNK":
        return None
    try:
        angle = int(value)
    except ValueError as exc:
        raise ValueError(
            f"No={number}, {disk}: {column} の値が数値ではありません: {value!r}"
        ) from exc
    if not 0 <= angle < 360:
        raise ValueError(
            f"No={number}, {disk}: {column} は0〜359の範囲ではありません: {value}"
        )
    return angle


def load_draws(csv_path: Path) -> dict[str, list[Draw]]:
    """CSVを検査して読み込み、円盤ごとに抽せん番号順でまとめる。"""
    groups: dict[str, list[Draw]] = defaultdict(list)
    seen: set[tuple[str, int]] = set()
    with csv_path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None:
            raise ValueError(f"CSVにヘッダーがありません: {csv_path}")
        missing_fields = [field for field in REQUIRED_FIELDS if field not in reader.fieldnames]
        if missing_fields:
            raise ValueError(
                "CSVに必要な列がありません: " + ", ".join(missing_fields)
            )
        for line_number, row in enumerate(reader, start=2):
            try:
                number = int(row["No"])
                digit = int(row[TARGET_FIELD])
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"CSV {line_number}行目: Noまたはあたり数字が数値ではありません"
                ) from exc
            disk = (row["ディスクNO"] or "").strip()
            if not disk:
                raise ValueError(f"CSV {line_number}行目: ディスクNOが空です")
            if not 0 <= digit <= 9:
                raise ValueError(
                    f"CSV {line_number}行目: あたり数字が0〜9ではありません: {digit}"
                )
            key = (disk, number)
            if key in seen:
                raise ValueError(f"CSVに重複データがあります: {disk}, No={number}")
            seen.add(key)
            groups[disk].append(
                Draw(
                    number=number,
                    disk=disk,
                    digit=digit,
                    initial_angle=parse_angle(row["初期角度"], "初期角度", number, disk),
                    final_angle=parse_angle(row["最終角度"], "最終角度", number, disk),
                )
            )
    if not groups:
        raise ValueError(f"CSVにデータ行がありません: {csv_path}")
    for draws in groups.values():
        draws.sort(key=lambda draw: draw.number)
    return dict(sorted(groups.items()))


def signed_angle_difference(first: int, second: int) -> float:
    """円周上の最短差を-180〜180度で返す。"""
    return (first - second + 180) % 360 - 180


def circular_components(angle: Optional[int]) -> tuple[float, float, float]:
    """角度をsin/cosへ変換し、不明なら欠損フラグを付ける。"""
    if angle is None:
        return 0.0, 0.0, 1.0
    radians = math.radians(angle)
    return math.sin(radians), math.cos(radians), 0.0


def feature_names() -> list[str]:
    """学習に使う全特徴量名。DBにも保存し、後から入力内容を確認できる。"""
    names = []
    for label in ("今回初期角度", "今回最終角度"):
        names.extend((f"{label}_sin", f"{label}_cos", f"{label}_不明"))
    names.extend(
        (
            "今回の回転量_sin",
            "今回の回転量_cos",
            "今回の回転量不明",
            "今回初期角度と前回最終角度の差_sin",
            "今回初期角度と前回最終角度の差_cos",
            "前回最終角度または今回初期角度が不明",
        )
    )
    names.extend(f"今回のあたり数字={digit}" for digit in range(10))
    names.extend(f"前回のあたり数字={digit}" for digit in range(10))
    return names


FEATURE_NAMES = feature_names()


def features_for(draws: list[Draw], index: int) -> np.ndarray:
    """その回までに分かっている情報だけで、次回予測用の入力を作る。"""
    current = draws[index]
    previous = (
        draws[index - 1]
        if index > 0 and draws[index - 1].number + 1 == current.number
        else None
    )
    values: list[float] = []
    values.extend(circular_components(current.initial_angle))
    values.extend(circular_components(current.final_angle))

    if current.initial_angle is None or current.final_angle is None:
        values.extend((0.0, 0.0, 1.0))
    else:
        rotation = (current.final_angle - current.initial_angle) % 360
        radians = math.radians(rotation)
        values.extend((math.sin(radians), math.cos(radians), 0.0))

    if (
        previous is None
        or current.initial_angle is None
        or previous.final_angle is None
    ):
        values.extend((0.0, 0.0, 1.0))
    else:
        change = signed_angle_difference(
            current.initial_angle, previous.final_angle
        )
        radians = math.radians(change)
        values.extend((math.sin(radians), math.cos(radians), 0.0))

    current_digit = np.zeros(10, dtype=np.float64)
    current_digit[current.digit] = 1.0
    values.extend(current_digit.tolist())

    previous_digit = np.zeros(10, dtype=np.float64)
    if previous is not None:
        previous_digit[previous.digit] = 1.0
    values.extend(previous_digit.tolist())
    return np.asarray(values, dtype=np.float64)


def training_examples(draws: list[Draw]) -> tuple[np.ndarray, np.ndarray]:
    """隣り合う抽せん番号だけを使い、現在の状態から次回数字を学習する。"""
    inputs = []
    targets = []
    for index in range(len(draws) - 1):
        if draws[index + 1].number != draws[index].number + 1:
            # 欠けた回をまたいだペアは「次回」の予測にならないので除外する。
            continue
        inputs.append(features_for(draws, index))
        targets.append(draws[index + 1].digit)
    return np.asarray(inputs, dtype=np.float64), np.asarray(targets, dtype=np.int64)


def mean_angle(angles: list[int]) -> Optional[float]:
    """円周上の平均角度を0〜359度で返す。"""
    if not angles:
        return None
    sine = sum(math.sin(math.radians(angle)) for angle in angles)
    cosine = sum(math.cos(math.radians(angle)) for angle in angles)
    return math.degrees(math.atan2(sine, cosine)) % 360


def print_data_analysis(groups: dict[str, list[Draw]]) -> None:
    """円盤ごとの標本数、数字の頻度、角度変化と欠損を表示する。"""
    all_numbers = [draw.number for draws in groups.values() for draw in draws]
    print(f"CSV分析: {sum(map(len, groups.values()))}行 / {len(groups)}円盤")
    print(f"抽せんNo範囲: {min(all_numbers)}〜{max(all_numbers)}")
    print("円盤ごとの集計（頻度は今回のCSV内だけの実測値）:")
    for disk, draws in groups.items():
        counts = Counter(draw.digit for draw in draws)
        frequency = " ".join(
            f"{digit}:{counts[digit]}回({counts[digit] / len(draws):.1%})"
            for digit in range(10)
        )
        rotations = [
            (draw.final_angle - draw.initial_angle) % 360
            for draw in draws
            if draw.initial_angle is not None and draw.final_angle is not None
        ]
        changes = [
            abs(signed_angle_difference(draw.initial_angle, previous.final_angle))
            for previous, draw in zip(draws, draws[1:])
            if previous.number + 1 == draw.number
            and draw.initial_angle is not None
            and previous.final_angle is not None
        ]
        initial_angles = [
            draw.initial_angle for draw in draws if draw.initial_angle is not None
        ]
        final_angles = [
            draw.final_angle for draw in draws if draw.final_angle is not None
        ]
        print(f"\n[{disk}] 抽せん数={len(draws)}")
        print(f"  あたり数字の回数/比率: {frequency}")
        print(
            "  初期角度の円周平均="
            + (f"{mean_angle(initial_angles):.1f}°" if initial_angles else "データなし")
            + " / 最終角度の円周平均="
            + (f"{mean_angle(final_angles):.1f}°" if final_angles else "データなし")
        )
        print(
            "  平均回転量="
            + (f"{sum(rotations) / len(rotations):.1f}°" if rotations else "データなし")
            + " / 連続回の初期角度と前回最終角度の平均差="
            + (f"{sum(changes) / len(changes):.1f}°" if changes else "データなし")
        )
        print(
            "  不明角度: "
            f"初期={sum(draw.initial_angle is None for draw in draws)}件, "
            f"最終={sum(draw.final_angle is None for draw in draws)}件"
        )


def initialize_model(
    input_size: int, hidden_size: int, rng: np.random.Generator
) -> dict[str, np.ndarray]:
    """小さな全結合ニューラルネットの重みを初期化する。"""
    return {
        "w1": rng.normal(0.0, 1.0 / math.sqrt(input_size), (input_size, hidden_size)),
        "b1": np.zeros(hidden_size, dtype=np.float64),
        "w2": rng.normal(0.0, 1.0 / math.sqrt(hidden_size), (hidden_size, 10)),
        "b2": np.zeros(10, dtype=np.float64),
    }


def probabilities(model: dict[str, np.ndarray], inputs: np.ndarray) -> np.ndarray:
    """入力から10数字の確率を計算する（隠れ層tanh、出力softmax）。"""
    hidden = np.tanh(inputs @ model["w1"] + model["b1"])
    logits = hidden @ model["w2"] + model["b2"]
    logits -= np.max(logits, axis=1, keepdims=True)
    exponentials = np.exp(logits)
    return exponentials / np.sum(exponentials, axis=1, keepdims=True)


def cross_entropy(
    model: dict[str, np.ndarray], inputs: np.ndarray, targets: np.ndarray
) -> float:
    predicted = probabilities(model, inputs)
    return float(-np.log(predicted[np.arange(len(targets)), targets] + 1e-12).mean())


def train_model(
    inputs: np.ndarray,
    targets: np.ndarray,
    hidden_size: int,
    learning_rate: float,
    epochs: int,
    rng: np.random.Generator,
    model: Optional[dict[str, np.ndarray]] = None,
    progress: bool = False,
    progress_every: int = 50,
    validation_inputs: Optional[np.ndarray] = None,
    validation_targets: Optional[np.ndarray] = None,
) -> tuple[dict[str, np.ndarray], int]:
    """交差エントロピーを逆伝播で最小化し、学習途中の損失を表示する。"""
    if model is None:
        model = initialize_model(inputs.shape[1], hidden_size, rng)

    # Adamは勾配の大きさの変化をならすため、小さなデータでも学習率を扱いやすい。
    first_moment = {key: np.zeros_like(value) for key, value in model.items()}
    second_moment = {key: np.zeros_like(value) for key, value in model.items()}
    beta1, beta2 = 0.9, 0.999
    epsilon = 1e-8
    regularization = 0.002
    sample_count = len(targets)
    best_validation_loss = math.inf
    best_model = None
    best_epoch = 0
    epochs_without_improvement = 0
    early_stopping_patience = 30

    for epoch in range(1, epochs + 1):
        hidden = np.tanh(inputs @ model["w1"] + model["b1"])
        predicted = probabilities(model, inputs)
        predicted[np.arange(sample_count), targets] -= 1.0
        predicted /= sample_count

        gradients = {
            "w2": hidden.T @ predicted + regularization * model["w2"],
            "b2": predicted.sum(axis=0),
        }
        hidden_gradient = (predicted @ model["w2"].T) * (1.0 - hidden**2)
        gradients["w1"] = inputs.T @ hidden_gradient + regularization * model["w1"]
        gradients["b1"] = hidden_gradient.sum(axis=0)

        for key, gradient in gradients.items():
            first_moment[key] = beta1 * first_moment[key] + (1.0 - beta1) * gradient
            second_moment[key] = (
                beta2 * second_moment[key] + (1.0 - beta2) * gradient**2
            )
            corrected_first = first_moment[key] / (1.0 - beta1**epoch)
            corrected_second = second_moment[key] / (1.0 - beta2**epoch)
            model[key] -= (
                learning_rate
                * corrected_first
                / (np.sqrt(corrected_second) + epsilon)
            )

        if progress and (
            epoch == 1 or epoch % progress_every == 0 or epoch == epochs
        ):
            print(
                f"    学習 {epoch:>4}/{epochs}: "
                f"訓練データ損失={cross_entropy(model, inputs, targets):.4f}"
            )

        # 検証用の学習では、未知データの損失が最小だった重みに戻す。
        if validation_inputs is not None and validation_targets is not None:
            current_validation_loss = cross_entropy(
                model, validation_inputs, validation_targets
            )
            if current_validation_loss < best_validation_loss - 1e-4:
                best_validation_loss = current_validation_loss
                best_model = {key: value.copy() for key, value in model.items()}
                best_epoch = epoch
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= early_stopping_patience:
                    break

    if best_model is not None:
        model = best_model
    return model, best_epoch or epoch


def model_to_json(model: dict[str, np.ndarray]) -> str:
    """NumPyの重みをSQLiteに保存できるJSON文字列へ変換する。"""
    return json.dumps(
        {key: value.tolist() for key, value in model.items()},
        ensure_ascii=False,
        separators=(",", ":"),
    )


def model_from_json(value: str) -> dict[str, np.ndarray]:
    """SQLiteに保存した重みをNumPy配列へ戻す。"""
    raw = json.loads(value)
    expected = {"w1", "b1", "w2", "b2"}
    if set(raw) != expected:
        raise ValueError("SQLiteのモデル重みの項目が正しくありません")
    return {key: np.asarray(raw[key], dtype=np.float64) for key in expected}


def ensure_database(connection: sqlite3.Connection) -> None:
    """学習済みモデルと、評価値を含む実行履歴のテーブルを準備する。"""
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS neural_model_state (
            model_version TEXT NOT NULL,
            disk TEXT NOT NULL,
            feature_names_json TEXT NOT NULL,
            weights_json TEXT NOT NULL,
            hidden_size INTEGER NOT NULL,
            latest_no INTEGER NOT NULL,
            updated_at TEXT NOT NULL,
            PRIMARY KEY (model_version, disk)
        );
        CREATE TABLE IF NOT EXISTS neural_training_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            model_version TEXT NOT NULL,
            disk TEXT NOT NULL,
            source_csv TEXT NOT NULL,
            latest_no INTEGER NOT NULL,
            training_examples INTEGER NOT NULL,
            validation_examples INTEGER NOT NULL,
            validation_accuracy REAL,
            majority_baseline_accuracy REAL,
            validation_cross_entropy REAL,
            epochs INTEGER NOT NULL,
            predicted_digit INTEGER NOT NULL,
            probabilities_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        """
    )


def load_model(
    connection: sqlite3.Connection, disk: str, hidden_size: int
) -> Optional[dict[str, np.ndarray]]:
    row = connection.execute(
        """
        SELECT feature_names_json, weights_json, hidden_size
        FROM neural_model_state
        WHERE model_version = ? AND disk = ?
        """,
        (MODEL_VERSION, disk),
    ).fetchone()
    if row is None:
        return None
    saved_features, weights_json, saved_hidden_size = row
    if json.loads(saved_features) != FEATURE_NAMES:
        raise ValueError(
            f"{disk}: 保存モデルの特徴量が現在の定義と異なります。"
            "MODEL_VERSIONを更新して新しいモデルとして学習してください。"
        )
    if int(saved_hidden_size) != hidden_size:
        raise ValueError(
            f"{disk}: DBにある隠れ層サイズは{saved_hidden_size}です。"
            f"今回のサイズ{hidden_size}とは異なるため、同じDBでは再開できません。"
        )
    model = model_from_json(weights_json)
    if model["w1"].shape != (len(FEATURE_NAMES), hidden_size):
        raise ValueError(f"{disk}: DBに保存されたモデルの形状が正しくありません")
    return model


def save_run(
    connection: sqlite3.Connection,
    disk: str,
    csv_path: Path,
    latest_no: int,
    training_count: int,
    validation_count: int,
    validation_accuracy: Optional[float],
    baseline_accuracy: Optional[float],
    validation_loss: Optional[float],
    epochs: int,
    prediction: int,
    predicted_probabilities: np.ndarray,
    model: dict[str, np.ndarray],
    hidden_size: int,
) -> None:
    timestamp = datetime.now(timezone.utc).isoformat()
    with connection:
        connection.execute(
            """
            INSERT INTO neural_model_state (
                model_version, disk, feature_names_json, weights_json,
                hidden_size, latest_no, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(model_version, disk) DO UPDATE SET
                feature_names_json = excluded.feature_names_json,
                weights_json = excluded.weights_json,
                hidden_size = excluded.hidden_size,
                latest_no = excluded.latest_no,
                updated_at = excluded.updated_at
            """,
            (
                MODEL_VERSION,
                disk,
                json.dumps(FEATURE_NAMES, ensure_ascii=False),
                model_to_json(model),
                hidden_size,
                latest_no,
                timestamp,
            ),
        )
        connection.execute(
            """
            INSERT INTO neural_training_runs (
                model_version, disk, source_csv, latest_no, training_examples,
                validation_examples, validation_accuracy,
                majority_baseline_accuracy, validation_cross_entropy,
                epochs, predicted_digit, probabilities_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                MODEL_VERSION,
                disk,
                str(csv_path),
                latest_no,
                training_count,
                validation_count,
                validation_accuracy,
                baseline_accuracy,
                validation_loss,
                epochs,
                prediction,
                json.dumps(
                    [float(value) for value in predicted_probabilities],
                    separators=(",", ":"),
                ),
                timestamp,
            ),
        )


def analyze_disk(
    connection: sqlite3.Connection,
    disk: str,
    draws: list[Draw],
    csv_path: Path,
    epochs: int,
    learning_rate: float,
    hidden_size: int,
    seed: int,
    progress_every: int,
) -> None:
    inputs, targets = training_examples(draws)
    if len(targets) < 3:
        raise ValueError(
            f"{disk}: 連続した抽せん回の学習データが3件未満です "
            f"({len(targets)}件)"
        )

    # 新しい約20%を検証用に残し、まだ見ていない後半の回で性能を測る。
    validation_count = max(1, int(round(len(targets) * 0.2)))
    split = len(targets) - validation_count
    train_inputs, train_targets = inputs[:split], targets[:split]
    validation_inputs, validation_targets = inputs[split:], targets[split:]
    validation_rng = np.random.default_rng(seed + sum(map(ord, disk)))
    validation_model, best_epoch = train_model(
        train_inputs,
        train_targets,
        hidden_size,
        learning_rate,
        epochs,
        validation_rng,
        validation_inputs=validation_inputs,
        validation_targets=validation_targets,
    )
    validation_probs = probabilities(validation_model, validation_inputs)
    validation_guesses = validation_probs.argmax(axis=1)
    validation_accuracy = float(np.mean(validation_guesses == validation_targets))
    validation_loss = cross_entropy(
        validation_model, validation_inputs, validation_targets
    )
    most_common_digit = Counter(train_targets.tolist()).most_common(1)[0][0]
    baseline_accuracy = float(np.mean(validation_targets == most_common_digit))

    print(
        f"\n[{disk}] 学習例={len(targets)}件 "
        f"(訓練={split}, 検証={validation_count})"
    )
    print(
        f"  時系列検証: 正解率={validation_accuracy:.1%}, "
        f"最多数字だけを出す基準={baseline_accuracy:.1%}, "
        f"交差エントロピー={validation_loss:.4f}"
    )
    print(f"  検証用学習: 最良epoch={best_epoch}/{epochs} (改善停止で早期終了)")

    # 検証結果を出したあと、予測用モデルは利用可能な全ての隣接回で学習する。
    latest_model = load_model(connection, disk, hidden_size)
    warm_start = latest_model is not None
    if latest_model is None:
        latest_model = initialize_model(
            len(FEATURE_NAMES),
            hidden_size,
            np.random.default_rng(seed + sum(map(ord, disk))),
        )
    print(
        "  予測モデル: "
        + ("SQLiteの前回重みから再開" if warm_start else "初回の重みから開始")
    )
    latest_model, _ = train_model(
        inputs,
        targets,
        hidden_size,
        learning_rate,
        epochs,
        np.random.default_rng(seed),
        model=latest_model,
        progress=True,
        progress_every=progress_every,
    )

    latest_features = features_for(draws, len(draws) - 1).reshape(1, -1)
    predicted_probabilities = probabilities(latest_model, latest_features)[0]
    prediction = int(predicted_probabilities.argmax())
    ranked = np.argsort(predicted_probabilities)[::-1][:3]
    print(f"  次回あたり数字の予測: {prediction}")
    print(
        "  上位候補: "
        + ", ".join(
            f"{int(digit)} ({predicted_probabilities[digit]:.1%})"
            for digit in ranked
        )
    )
    save_run(
        connection,
        disk,
        csv_path,
        draws[-1].number,
        len(targets),
        validation_count,
        validation_accuracy,
        baseline_accuracy,
        validation_loss,
        epochs,
        prediction,
        predicted_probabilities,
        latest_model,
        hidden_size,
    )


def parse_args() -> argparse.Namespace:
    base_directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="円盤ごとのCSV分析と、SQLiteを使ったニューラルネット予測"
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=base_directory / "kaiseki_集計t.csv",
        help="入力CSV (既定: kaiseki_集計t.csv)",
    )
    parser.add_argument(
        "--database",
        type=Path,
        default=base_directory / "kaiseki_data.db",
        help="学習済み重みと実行履歴を保存するSQLite DB",
    )
    parser.add_argument("--epochs", type=int, default=250, help="学習の反復回数")
    parser.add_argument(
        "--learning-rate", type=float, default=0.01, help="Adamの学習率"
    )
    parser.add_argument(
        "--hidden-size", type=int, default=16, help="隠れ層のニューロン数"
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="初回モデルの乱数シード"
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=50,
        help="学習損失を表示する間隔（epoch）",
    )
    parser.add_argument(
        "--reset-models",
        action="store_true",
        help="保存済みの学習重みを消して初回状態から学習する（実行履歴は残す）",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.epochs <= 0 or args.hidden_size <= 0 or args.progress_every <= 0:
        raise ValueError("epochs, hidden-size, progress-every は正の整数が必要です")
    if args.learning_rate <= 0:
        raise ValueError("learning-rate は正の数が必要です")

    groups = load_draws(args.csv)
    print_data_analysis(groups)
    print(
        "\nモデルの入力: 初期/最終角度のsin・cos、回転量、前回最終からの変化、"
        "今回と前回の既知の当たり数字"
    )
    print(
        "入力から除外: 当たり数字角度・当たり角度由来の差分・立会者名 "
        "(正解の漏れや、現時点で根拠の薄い文字列要素を避けるため)"
    )
    print(
        f"特徴量数={len(FEATURE_NAMES)} / 隠れ層={args.hidden_size} / "
        f"出力=数字0〜9の確率 / epoch={args.epochs}"
    )
    print(
        "注意: データ数が少ない実験的な予測です。時系列検証値と数字の確率を"
        "参考表示し、当せんを保証するものではありません。"
    )

    args.database.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(args.database) as connection:
        ensure_database(connection)
        if args.reset_models:
            with connection:
                connection.execute("DELETE FROM neural_model_state")
            print("\n--reset-models: 保存済み重みを消去しました（学習履歴は保持）")
        for disk, draws in groups.items():
            analyze_disk(
                connection,
                disk,
                draws,
                args.csv.resolve(),
                args.epochs,
                args.learning_rate,
                args.hidden_size,
                args.seed,
                args.progress_every,
            )
    print(f"\nSQLite保存先: {args.database.resolve()}")
    print("テーブル: neural_model_state (学習重み), neural_training_runs (評価履歴)")


if __name__ == "__main__":
    main()
