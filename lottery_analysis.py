"""Analizador histórico de lotería (educativo, no predictivo).

Incluye:
- Validación de sorteos.
- Métricas de frecuencia y recencia.
- Estrategias heurísticas.
- Backtesting contra baseline aleatorio.
"""

from __future__ import annotations

import argparse
import csv
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Iterable


@dataclass(frozen=True)
class LotteryConfig:
    min_number: int
    max_number: int
    picks_per_draw: int

    @property
    def universe(self) -> list[int]:
        return list(range(self.min_number, self.max_number + 1))


@dataclass
class BacktestResult:
    strategy: str
    rounds: int
    avg_hits: float
    hit_distribution: Counter[int]


def validate_draw(draw: list[int], cfg: LotteryConfig) -> None:
    if len(draw) != cfg.picks_per_draw:
        raise ValueError(f"Sorteo inválido (longitud): {draw}")
    if len(set(draw)) != len(draw):
        raise ValueError(f"Sorteo inválido (duplicados): {draw}")
    for n in draw:
        if not (cfg.min_number <= n <= cfg.max_number):
            raise ValueError(f"Número fuera de rango: {n} en {draw}")


def load_draws(csv_path: Path, cfg: LotteryConfig) -> list[list[int]]:
    draws: list[list[int]] = []
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        expected = [f"n{i}" for i in range(1, cfg.picks_per_draw + 1)]
        missing = [c for c in expected if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"Faltan columnas: {', '.join(missing)}")

        for row in reader:
            draw = sorted(int(row[f"n{i}"]) for i in range(1, cfg.picks_per_draw + 1))
            validate_draw(draw, cfg)
            draws.append(draw)

    if not draws:
        raise ValueError("No hay sorteos en el CSV")
    return draws


def frequency_table(draws: Iterable[Iterable[int]]) -> Counter[int]:
    counter: Counter[int] = Counter()
    for draw in draws:
        counter.update(draw)
    return counter


def recency_weighted_scores(draws: list[list[int]], decay: float = 0.985) -> dict[int, float]:
    scores: dict[int, float] = {}
    total = len(draws)
    for idx, draw in enumerate(draws):
        age = total - idx - 1
        weight = decay**age
        for n in draw:
            scores[n] = scores.get(n, 0.0) + weight
    return scores


def strategy_hot(freq: Counter[int], cfg: LotteryConfig) -> list[int]:
    top = [n for n, _ in freq.most_common(cfg.picks_per_draw)]
    return sorted(top)


def strategy_hybrid(freq: Counter[int], weighted: dict[int, float], cfg: LotteryConfig, rng: random.Random) -> list[int]:
    blended = []
    for n in cfg.universe:
        blended.append((n, freq.get(n, 0) * 0.65 + weighted.get(n, 0.0) * 0.35))
    blended.sort(key=lambda x: x[1], reverse=True)
    pool = [n for n, _ in blended[: cfg.picks_per_draw * 3]]
    return sorted(rng.sample(pool, cfg.picks_per_draw))


def score_hits(pred: list[int], actual: list[int]) -> int:
    return len(set(pred) & set(actual))


def backtest(draws: list[list[int]], cfg: LotteryConfig, seed: int = 42, train_window: int = 50) -> list[BacktestResult]:
    if len(draws) <= train_window:
        raise ValueError("No hay suficientes sorteos para backtesting.")

    rng = random.Random(seed)
    hot_hits: list[int] = []
    hybrid_hits: list[int] = []
    random_hits: list[int] = []

    for i in range(train_window, len(draws)):
        train = draws[:i]
        target = draws[i]

        freq = frequency_table(train)
        weighted = recency_weighted_scores(train)

        hot_pred = strategy_hot(freq, cfg)
        hybrid_pred = strategy_hybrid(freq, weighted, cfg, rng)
        random_pred = sorted(rng.sample(cfg.universe, cfg.picks_per_draw))

        hot_hits.append(score_hits(hot_pred, target))
        hybrid_hits.append(score_hits(hybrid_pred, target))
        random_hits.append(score_hits(random_pred, target))

    def pack(name: str, values: list[int]) -> BacktestResult:
        return BacktestResult(name, len(values), mean(values), Counter(values))

    return [
        pack("hot_frequency", hot_hits),
        pack("hybrid_weighted", hybrid_hits),
        pack("random_baseline", random_hits),
    ]


def render_backtest(results: list[BacktestResult]) -> str:
    lines = ["Backtesting (promedio de aciertos por sorteo):"]
    for r in results:
        lines.append(f"- {r.strategy}: {r.avg_hits:.3f} aciertos (n={r.rounds})")
        lines.append(f"  distribución: {dict(sorted(r.hit_distribution.items()))}")
    return "\n".join(lines)


def basic_report(draws: list[list[int]], cfg: LotteryConfig, run_backtest: bool, train_window: int) -> str:
    freq = frequency_table(draws)
    weighted = recency_weighted_scores(draws)

    lines = [
        "Aviso: esto es análisis estadístico, no predicción garantizada.",
        f"Sorteos analizados: {len(draws)}",
        f"Rango: {cfg.min_number}-{cfg.max_number} | picks={cfg.picks_per_draw}",
        f"Suma media por sorteo: {mean(sum(d) for d in draws):.2f}",
        "Top 10 por frecuencia:",
    ]

    for n, c in freq.most_common(10):
        lines.append(f"  - {n}: {c}")

    demo = strategy_hybrid(freq, weighted, cfg, random.Random(7))
    lines.extend(["", f"Combinación heurística demo: {demo}"])

    if run_backtest:
        lines.extend(["", render_backtest(backtest(draws, cfg, train_window=train_window))])

    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Análisis y backtesting de lotería")
    p.add_argument("--csv", required=True, type=Path)
    p.add_argument("--min", required=True, type=int, dest="min_number")
    p.add_argument("--max", required=True, type=int, dest="max_number")
    p.add_argument("--picks", required=True, type=int, dest="picks_per_draw")
    p.add_argument("--backtest", action="store_true")
    p.add_argument("--train-window", type=int, default=50)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = LotteryConfig(args.min_number, args.max_number, args.picks_per_draw)
    draws = load_draws(args.csv, cfg)
    print(basic_report(draws, cfg, run_backtest=args.backtest, train_window=args.train_window))


if __name__ == "__main__":
    main()
