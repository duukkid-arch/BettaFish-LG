# v0.1 → v0.2 改动清单

## 新增（8 个文件）

| 文件 | 作用 |
|---|---|
| `tools/usage.py` | 真实 token/成本计量，取代六处硬编码估算 |
| `analysis/__init__.py` | 新包：程序计算的确定性指标 |
| `analysis/media_metrics.py` | 域名熵 / HHI / 通稿转载率 / 发布聚集度 |
| `graph/convergence.py` | 边际信息增益停机判据，取代 `MAX_ROUNDS` 魔数 |
| `memory/claims.py` | 论断台账 + 纯函数 diff + 第 6 节渲染 |
| `memory/retro.py` | 延迟监督：用后续运行给 DA 质疑打标签，算 lift |
| `tests/test_core.py` | 记忆迁移、论断 diff、retro、计量（18 项） |
| `tests/test_analysis.py` | 指标与收敛判据（13 项） |
| `tests/test_wiring.py` | 全图端到端冒烟，LLM 与检索打桩（4 项） |

## 修改（14 个文件）

| 文件 | 改了什么 |
|---|---|
| `graph/state.py` | 加 `evidence_items` / `challenges` / `convergence` / `stability_hint`；删死字段 `should_terminate` |
| `graph/supervisor.py` | **删掉 DA 约束的 `round_num>=3` 条件**；接收敛判据；注入 stability hint；`MAX_ROUNDS` 5→8 降级为兜底 |
| `graph/main_graph.py` | 接上 `SqliteSaver`（原来 `checkpoint_path` 和 `CHECKPOINT_DB` 都是空接线）；新增 `initial_state()` |
| `agents/query/graph.py` | 输出 `evidence_items` 原始文档；真实计量 |
| `agents/media/graph.py` | prompt 注入程序算好的指标并禁止新造数字；置信度改为按独立信源数计算 |
| `agents/insight/graph.py` | 真实计量 |
| `agents/devil_advocate/graph.py` | 结构化 challenges 挂上 state（原来死在子图里）；真实计量 |
| `agents/report/graph.py` | 第 6 节改为论断台账 diff；新增第 7 节停机附录；落盘 claims/challenges/usage |
| `memory/sqlite_memory.py` | 主键改自增 id（解决同秒 IntegrityError）；自动迁移旧表到 `reports_v0`；新增 claims/challenges/run_usage 表与 `get_report_history()` |
| `tools/llm.py` | tier 解析移出 lru_cache；`get_judge_llm()` 忽略 `FORCE_TIER`；`DASHSCOPE_BASE_URL` 走 OpenAI 兼容模式开关 |
| `tools/search.py` | 透传 `published_date`；Tavily 改懒加载 |
| `scripts/run.py` | 去掉重复累加；打印分模型 token 明细与收敛信息 |
| `pyproject.toml` | 收录 `analysis*` / `eval*`；加 test 与 compatible 可选依赖 |
| `.env.example` | 删掉误导性的 `DASHSCOPE_BASE_URL` 默认启用；加 `FORCE_TIER` / `JUDGE_MODEL` / `PRICES_VERIFIED` |

## 删除

无。旧表通过迁移保留为 `reports_v0`。

## 验证

```
python -m pytest tests/ -q     # 35 passed，全部离线不花钱
```
