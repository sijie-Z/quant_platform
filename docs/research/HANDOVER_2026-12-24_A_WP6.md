# A 类 + WP-6 最终交接说明（2026-12-24，晚）

> 状态：已推送。`feature/system-hardening` 远端 = 本地 = **`cbda158`**。
> 本轮 `31768c2..cbda158` 共 7 个提交：A 类（v4.1）+ WP-6（api 拆 router）+ 修复。
> 冻结红线（C 类）未触碰；`freeze_guard` 22 项 / 6 target / 2 份 nav.csv 全程未改。

## 提交链（`git log 31768c2..cbda158`）

| 提交 | 内容 |
|---|---|
| `7a89a20` | class-a-hardening：A1–A5 全部实现（基于 7b2a6e4） |
| `7e86aca` | merge feature/system-hardening → class-a-hardening（解 routes/manifest 冲突，同步 meta_freeze_guard） |
| `00b3a78` | merge class-a-hardening → feature/system-hardening（v4.1 evaluator/死锁修复、risk/broker 加固、store/bus、alpha PIT mask） |
| `ef73f7d` | fix(qmt)：并发 resync 状态保留 + `__new__` 锁初始化保护 |
| `d81d46f` | WP-6：routes 无导入副作用、拆出 `api/routers/`（kill_switch、ws_quotes）、修 ws-quotes GET、修 core boundary |
| `fe42407` | merge wp6-api-refactor |
| `cbda158` | fix(wp6)：kill-switch 假对象保留位置参数 reason；import identity 测试跳过 `.scratch` |

## A 类（v4.1，详见 `FREEZE_MANIFEST` §21）

1. `tools/forward_evaluation.py` + `EVALUATION_SPEC_2026-11.md`：
   - §12 四关裁决正式落地（③ 稳健关为「剔除对 B1 日超额最大 3 日后的剩余**算术**累计超额 > 0」，同时输出几何复利口径作对照；相关性 > 0.9 联合裁决延伸至 ①②③ 关）；
   - 修 Lo (2002) 年化 Sharpe SE 的二次乘 252 错误 → `sqrt(252·(1 + 0.5·SR_d²)/n)`；
   - `newey_west_se` 滞后自协方差分母改标准 n；§10 归因改完整 OLS Newey-West HAC 协方差矩阵；
   - `st_panel()` 增 error_code 检查 + 原子写；`b1_returns()` 增加 `np.isfinite` 校验；`input_digests` 补 nav.csv 与 calendar 哈希；报告原子写。
2. `tools/forward_update.py`：解除 v3.1×v3.3 的 overdue×只追加跨日死锁（存在 overdue 且生成失败时跳过 `track()`）；`valuation_vintage_days()` 按 `pe_ttm.notna()`；估值门禁只阻断依赖估值的策略（ep/bp）；`vintage.json` 损坏 fail-closed；`refetch()` 因果截断、排序去重、非交易日检验；PIT ST 复用格式校验。
3. `tools/fetch_valuation.py`：fetch 超时/数值强转/同日去重；`refresh_asset()` 回填已存日期的缺失单列（不覆写非空值）；`vintage_days()` 按池过滤；vintage.json 原子写。
4. `tools/forward_realtime.py`：`book_snapshot()` 用 `value*(1+spot["return"])` 消 VWAP/除权假收益；透传 `target_as_of`/`execution_status`/`indicative_excess_vs_universe`；超时 + 原子写。
5. 元守卫：`freeze_guard.py` 更新为 `693b880e83b4794f`（meta 里的 `EXPECTED_FREEZE_GUARD_HASH` 同步）。
6. 其余 A3/A4/A5：risk/circuit_breaker、core/state_machine、trading/broker|engine|live_runner、core/event_bus_v2、core/store（单事务/外键/时钟）、alpha/combination|pipeline、backtest/walkforward|distributed、api routes 调用点（详见 `tests/test_architecture/test_class_a_hardening.py` 的 192 行断言）。

## WP-6（已完成的部分）

- 消除 `api/routes.py` 导入时副作用（`Store()`/`RiskMonitor`/`EventBus` 改为 lazy / app.state 注入；`app.py` 相应 +8 行；`pyproject.toml` 加 `api.routers` 包）。
- 新增 `api/routers/kill_switch.py`（三处 Kill Switch 端点统一走 `toggle_kill_switch`，SQLite 持久化放 `run_in_threadpool`）、`api/routers/ws_quotes.py`（ws-quotes 路由抽出，修了 GET 启动后台线程的语义问题）。
- `tests/test_api/test_wp6_refactor.py`（87 行）、`test_architecture/test_core_boundaries.py`（补 5 行、修 `qmt_safety_drill` 越层）、`test_import_identity.py`（跳过 `.scratch`）。
- **未做**：`api/routes.py` 其余大块路由（OMS / ML / Research 等）没再拆（`api/routes.py` 仍是主文件）——如需继续可下轮做。

## 验证（本次推送前/后实际跑过）

| 检查 | 结果 |
|---|---|
| `python tools/freeze_guard.py` | `OK 22 frozen artifacts, 6 targets pinned, 2 ledgers append-only` |
| `python tools/meta_freeze_guard.py` | `RESULT: OK (0 warning(s))` |
| `tests/test_tools` | **246 passed** |
| `test_api/test_wp6_refactor.py` + `test_architecture/test_class_a_hardening.py` + `test_core_boundaries.py` | **11 passed** |
| 推送 | `31768c2..cbda158 feature/system-hardening` ✅ |

## 未完成 / 留给后续

- WP-6 剩余：`api/routes.py` OMS / ML / Research 等仍未拆 router。
- 其他既有小项（见 `HANDOVER_2026-12-24_B_CLASS.md`）：`_run_compare` 漏 `config=config`（已改/未改待复核）；计时敏感用例 flaky；`requirements.txt` 仍含 pytest*；前端“行业集中度”标题。
- C 类（冻结红线）保持未动，等 2027-04-30 裁决后再升级。
