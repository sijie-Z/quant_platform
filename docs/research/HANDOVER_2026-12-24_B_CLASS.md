# B 类任务包交接说明（2026-12-24）

> 对应上层计划：A 类（另有人做）/ B 类（本次完成）/ C 类（冻结红线，不动）。
> 分支 `feature/system-hardening`，起点 `7b2a6e4`（12-24 台账），终点 `45d10ab`，已推送到
> `https://github.com/sijie-Z/quant_platform`。
> 冻结红线：`tools/freeze_guard.py` 的 FROZEN 22 项、6 个 target、2 份 nav.csv 全程未改
> （每次 merge 后都验证 `OK 22 frozen artifacts, 6 targets pinned, 2 ledgers append-only`）。

## 一、本次合入的提交（`git log 7b2a6e4..45d10ab`）

| 提交 | 任务包 | 内容 |
|---|---|---|
| `6d43643` → merge `419110f` | WP-1 | 新增 `tools/forward_cron_wrapper.py`（跨进程锁 / 15:05 前拒跑 / `QUANT_EXCHANGE_HOLIDAYS` 门禁）、`tools/meta_freeze_guard.py`（守卫自身与 market_impact 哈希、manifest 一致性、forward_targets 扫描、freeze_guard_state 镜像）、`tests/test_tools/test_meta_guards.py`（36 用例） |
| `8fc78f5` | WP-1 收尾 | 新增 `docs/research/FREEZE_GUARD_STATE_MIRROR.json`（state 只读镜像，位于 .scratch 之外）；manifest §20 补 3 条缺失哈希：`holdings_monitor b8eaa49a71f3ca80`、`numba_accelerator 8000a2cf969e598a`、`fetch_valuation a286f5449fba5bc7` |
| `82172c0` → merge `0ed3eaf` | WP-3 | 新增 `strategy/__init__.py`、`daemon/__init__.py`；`pyproject.toml` packages 补 `quant_platform.daemon`/`quant_platform.strategy` + 新增 `[project.optional-dependencies] dev`；`quant_core/sanitize.py`（`compliance/exporter.py` 与 `quant_core/store.py` 都改从它 import，消除 quant_core→quant_platform 循环）；Dockerfile 过滤 pytest*；`tests/test_architecture/test_package_manifest.py` 改为按"含 .py 的目录"推导期望包 |
| `73848b6` → merge `49b0e43` | WP-5 | `backtest/walkforward.py`：MultiIndex (date, asset) financials 按日期闭区间切片（宽表才走 iloc）；`factors/technical.py`：PureVolatilityFactor 正交化改含截距去均值 OLS（统一 ddof）、BreakoutIgnitionFactor / MultiTimeframeResonanceFactor 保留涨跌方向符号、暖机期 NaN 不填 0；新增 3 个回归测试文件 |
| `9faeedf` → merge `7d39de1` | WP-2 | `app.py`：无 token 时 Host 必须 loopback（`QUANT_ALLOWED_HOSTS` 不再放宽；所有校验入口统一）、CORS 复用 `_allowed_origins()` 归一化（保留 5173 默认）；`api/schemas.py`：`_SWEEP_KEY_PART_RE` 收紧为 `[a-z][a-z0-9_]*`，新增 `TradingOrderRequest`/`TradingStartRequest`（quantity>0、price>0、side∈buy/sell、initial_cash>0、n_stocks>=1），拒绝客户端 `mode="live"`；`api/routes.py`：`/api/trading/start` 的 QMT 模式改读服务端 `QUANT_QMT_MODE`（别名 `QMT_MODE`，默认 sim）；`/api/parallel/sweep` 补 `sweep_guard_message`；`backtest/distributed.py`：`_apply_config_overrides` 后调 `validate_config`；新增 `tests/test_api/test_api_security_wp2.py`，并改写了 `test_security_host_header.py::test_host_allowlist_env`（旧断言是漏洞行为） |
| `8c8bb39` → merge `26e7d43` | WP-4 | `config/schema.py` 默认值对齐 `config/default.yaml`（provider=synthetic、embedded_alpha=true、16 个 technical）+ 一致性测试；`utils/config.py` validate_config 补边界（`transaction_cost_bps>=0`、`turnover_penalty>=0`、`0<=max_participation<=1`、`max_staleness_days>=0`）；`api/routes.py`：`_compute_factors` 传 config、`/api/walkforward` 补 impact_model + R8 约束、Baostock 端点共享 `_baostock_lock` + finally logout；`api/monitor.py` 行业集中度改读 `.cache/baostock/industry_map*.parquet`（新增 `sector_concentration_basis`，无缓存回退 board）；`tests/test_api/test_tenant_scoping.py` 时间戳改 `exchange_now_iso()`（修既有日期炸弹） |
| `45d10ab` | 文档 | `.env.example`：注明 `QUANT_ALLOWED_HOSTS` 仅 token 模式生效；新增 `QUANT_QMT_MODE` 条目 |

## 二、验证结果（主工作树 `feature/system-hardening` @ `45d10ab`）

| 测试集 | 结果 |
|---|---|
| `tests/test_tools`（含新 meta guard 36 项） | 243 passed |
| `tests/test_api` + `tests/test_utils` | 627 passed（1 个计时敏感用例负载下偶发，单跑通过） |
| `tests/test_architecture/test_package_manifest.py` + `tests/test_compliance` | 61 passed |
| `tests/test_core` + `tests/test_strategy` + `tests/test_daemon` + `tests/test_compliance` + package manifest | 657 passed |
| WP-5 相关 3 个测试文件 | 55 passed（agent 在 worktree 全量 `tests/test_factors`+`tests/test_backtest`：504 passed / 2 skipped） |
| `python tools/freeze_guard.py` | `OK 22 frozen artifacts, 6 targets pinned, 2 ledgers append-only` |
| `python tools/meta_freeze_guard.py` | `RESULT: OK (0 warning(s))` |

## 三、环境变动 / 注意事项（给下一位）

1. 本机装了 `quant_core` editable：`pip install -e ./packages/quant_core --no-deps`（与 CI 一致）。不装则
   `compliance/exporter.py` 等 import quant_core 的模块会 `ModuleNotFoundError`。
2. `.cache/baostock/industry_map.parquet` 被 gitignore，fresh clone/worktree 首次跑 `freeze_guard` 会报
   `missing frozen artifact`——从主工作树复制该文件即可（哈希 `5da906a2e4bca0c0`）。
3. 每日 17:15 `quant-forward-paper-daily` 与 19:40 `quant-forward-paper-fallback` 的提示词已加一步
   `python tools/meta_freeze_guard.py --update-mirror`（freeze_guard OK 之后）——state 每天随台账行数变，
   不刷新镜像次日会报 state≠mirror。
4. 新增环境变量 `QUANT_QMT_MODE`（别名 `QMT_MODE`，`sim`|`live`，默认 `sim`）——实盘模式只由服务端环境
   决定，请求体里传 `mode="live"` 现在会被拒。
5. 无 token 模式下 Host 必须 loopback 现在对所有路径生效（含 `/api/health`、静态文件）；若线上健康探针
   用非 loopback Host 需要配置 `QUANT_API_TOKEN`。

## 四、未完成 / 遗留

1. **WP-6 未做**：`api/routes.py` 拆分（7 个子 router、app.state 替换 57 个模块级全局变量、统一 3 个 Kill
   Switch 端点、`GET /api/ws-quotes/*` 后台线程语义、清理 `framework/` `kernel/` `services/`）。
   计划要求它在「WP-2 + A3 合并后」再做——**A3 在另一条分支 `class-a-hardening`（`7a89a20`）里，尚未
   合入 `feature/system-hardening`**。注意：`class-a-hardening` 与 `feature/system-hardening` 都从
   `7b2a6e4` 分出、都动了 `api/routes.py` → 先合并的一方要和对方解冲突。
2. **既有失败**：`tests/test_architecture/test_core_boundaries.py::test_core_never_imports_live_or_lab`
   —— `tools/qmt_safety_drill.py`（LAB 层）导入了 LIVE 层模块，基线就有，未动（留给 A 类/A3）。
3. `_run_compare`（约 L2246）也漏传 `config=config`，不在 WP-4 清单里，未改。
4. 计时敏感用例 `tests/test_api/test_api_hardening_bounds.py::TestNetworkBounds::test_live_portfolio_stops_at_the_deadline_and_reports_partial`
   （0.05s 窗口）高负载下偶发失败，单跑通过。
5. `requirements.txt` 仍含 pytest*（CI 直接安装它，未改；Dockerfile 已过滤）。长期可把 CI 的测试依赖改
   装 `.[dev]`。
6. `api/monitor.py` 行业映射接入后，前端标题仍固定写“行业集中度”；`sector_concentration_basis` 字段
   可供前端显示回退提示。
7. 已按用户确认删除：`.scratch/worktrees/wp1..wp5`（352MB）+ 5 个 wp 分支、`.scratch/valuation_baidu/stocks/600519.parquet`、
   `packages/quant_core/build/`。`.scratch/worktrees/class-a`（A 类那个 worktree）没动。
