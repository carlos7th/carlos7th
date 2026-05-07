# Lottery Analyzer (educativo)

Herramienta de análisis histórico + backtesting para sorteos de lotería.

> **Importante:** no existe forma confiable de predecir una lotería justa. Este proyecto sirve para análisis estadístico y comparación de heurísticas.

## CSV esperado
Columnas: `n1,n2,...,nK`

## Uso
```bash
python lottery_analysis.py --csv data/sample.csv --min 1 --max 49 --picks 6
```

Con backtesting:
```bash
python lottery_analysis.py --csv data/sample.csv --min 1 --max 49 --picks 6 --backtest --train-window 3
```

## Qué incluye
- Validación de sorteos (rango, duplicados, tamaño).
- Métricas de frecuencia y recencia.
- Estrategia `hot_frequency`.
- Estrategia `hybrid_weighted`.
- Baseline `random_baseline` para comparación.
