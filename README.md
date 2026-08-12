# Linear PDE heat observer benchmark

本项目验证一维热方程空间离散模型在单个内部点观测下的状态重构。观察器固定采用

\[
\dot{\hat x}=A\hat x+L(y-C\hat x),\qquad e=\hat x-x,
\]

所以误差生成元是 \(A-LC\)。确定性 Sylvester 解是主结果，整体块线性法用于交叉验证；约束子空间上的共轭梯度联合求解是独立的优化路线。

## 环境

```bash
python3 -m venv tmp/venv
tmp/venv/bin/python -m pip install -r requirements.txt
```

## 测试

```bash
PYTHONDONTWRITEBYTECODE=1 tmp/venv/bin/python -m unittest -v tests/test_heat_observer.py
```

## 实验

输出目录必须是尚不存在的 `out/YYYY-MM-DD-HH-MM-实验名称/`。

```bash
PYTHONDONTWRITEBYTECODE=1 tmp/venv/bin/python -m src.heat_observer.run \
  --config design/heat_observer_config.json \
  --output out/YYYY-MM-DD-HH-MM-heat-observer-smoke \
  --smoke

PYTHONDONTWRITEBYTECODE=1 tmp/venv/bin/python -m src.heat_observer.run \
  --config design/heat_observer_config.json \
  --output out/YYYY-MM-DD-HH-MM-heat-observer
```

正式运行要求 Git 工作树干净。独立复跑后可做逐字节比较：

```bash
PYTHONDONTWRITEBYTECODE=1 tmp/venv/bin/python -m src.heat_observer.compare \
  out/第一次正式运行 \
  out/独立复跑 \
  --report out/独立复跑/comparison.json
```

数学定义、实验矩阵和结论边界见 `design/heat_observer_experiment.md`；共轭梯度结果见 `report/heat_observer_cg_results.md`。
