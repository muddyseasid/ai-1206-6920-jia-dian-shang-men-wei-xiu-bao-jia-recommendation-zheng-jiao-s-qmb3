# 家电上门维修报价推荐正交实验分流与返修率熔断 设计文档

## 1. 项目定位与核心目标
- 应用领域：AI/ML - 搜索与推荐
- 工程定位：基于 Python 3.11 纯标准库构建的家电上门维修报价推荐正交 A/B 分流与返修率护栏系统，集成 SQLite WAL 乐观锁实验版本管理、下游缓存摘要联动失效与哈希链审计账本。
- 目标场景：家电售后智能调度员提交上门维修报价推荐请求后，系统依据故障大类、城市等级与保内外状态完成正交分流与分布外风险拦截，并持续监控 7 日返修率与样本比例失衡（SRM），在指标恶化时自动触发熔断回切基线报价策略。

## 2. 系统模块划分与调用入口
| 子系统模块 | 核心职责 | 对外入口 | 核心实现 | 测试套件 |
|---|---|---|---|---|
| `repair_req_router` | 请求规范化与 SHA-256 盐值正交分桶 | `CLI route` / `POST /api/router/bucket` | `src/repair_quote_ab/repair_req_router/service.py` | `tests/test_repair_req_router.py` |
| `quote_ortho_matrix` | 优先级冲突仲裁与半开 UTC 时间窗校验 | `POST /api/matrix/arbitrate` | `src/repair_quote_ab/quote_ortho_matrix/service.py` | `tests/test_quote_ortho_matrix.py` |
| `srm_skew_monitor` | SRM 卡方检验与单趟 Welford 方差监控 | `CLI srm` / `POST /api/srm/check` | `src/repair_quote_ab/srm_skew_monitor/service.py` | `tests/test_srm_skew_monitor.py` |
| `rework_breaker_gate` | 7 日返修/客诉率证据分层熔断状态机（Wilson 下界、对照组共动抑制、SRM 比例检验隔离、旧版样本拒绝） | `POST /api/breaker/evaluate` | `src/repair_quote_ab/rework_breaker_gate/service.py` | `tests/test_rework_breaker_gate.py` |
| `uplift_margin_eval` | 平移 LogSumExp 转化提升与空桶安全评估 | `CLI uplift` / `POST /api/uplift/evaluate` | `src/repair_quote_ab/uplift_margin_eval/service.py` | `tests/test_uplift_margin_eval.py` |
| `quote_exp_registry` | WAL 乐观锁换版、自动回切与广播失效 | `CLI publish` / `POST /api/registry/publish` | `src/repair_quote_ab/quote_exp_registry/service.py` | `tests/test_quote_exp_registry.py` |
| `repair_ab_ledger` | SHA-256 哈希链凭证落盘与原子快照导出 | `GET /api/ledger/entries` / `POST /api/ledger/export` | `src/repair_quote_ab/repair_ab_ledger/service.py` | `tests/test_repair_ab_ledger.py` |
| `quote_oos_probe` | 温度校准 ECE 与自由能 OOD 拒判探针 | `CLI eval-oos` / `POST /api/oos/probe` | `src/repair_quote_ab/quote_oos_probe/service.py` | `tests/test_quote_oos_probe.py` |

## 3. 关键边界条件与防错设计
| 边界场景 | 潜在风险 | 本项目设计策略 | 代码实现 | 验证测试 |
|---|---|---|---|---|
| 多层规则与安全护栏同批命中 | 规则顺序不同导致胜出策略漂移 | 显式定义全局急停、互斥域、正交层、基线四档优先级并输出冲突报告 | `src/repair_quote_ab/quote_ortho_matrix/service.py` | `tests/test_quote_ortho_matrix.py::TestQuoteOrthoMatrix::test_priority_arbitration_order_invariance` |
| 实验生效时区混杂与窗口重叠 | 边界时刻漏命中或同槽位双实验同时生效 | 统一折算 UTC 并按 `[start, end)` 半开判定，同时扫描同层重合区间 | `src/repair_quote_ab/quote_ortho_matrix/service.py` | `tests/test_quote_ortho_matrix.py::TestQuoteOrthoMatrix::test_half_open_utc_boundary_and_overlap_detection` |
| 多管理员并发提交实验版本更新 | 陈旧版本号写入覆盖当前线上配置 | SQLite `BEGIN IMMEDIATE` 事务内强制校验 `expected_version == active_version` | `src/repair_quote_ab/quote_exp_registry/service.py` | `tests/test_quote_exp_registry.py::TestQuoteExpRegistry::test_wal_optimistic_lock_rejects_stale_revision` |
| 极端转化 Logits 引发指数上溢 | `exp(x)` 抛出溢出或下溢产生 `NaN` | 减去局部最大值计算平移 LogSumExp/Softmax，并与高精度 Decimal 对账 | `src/repair_quote_ab/uplift_margin_eval/service.py` | `tests/test_uplift_margin_eval.py::TestUpliftMarginEval::test_shifted_logsumexp_extreme_logits_precision` |
| 大常数偏移或零方差返修指标序列 | 平方差公式抵消出负方差或除零崩溃 | 采用单趟 Welford 在线算法并在开方内部叠加 `eps`，零方差输出诊断码 | `src/repair_quote_ab/srm_skew_monitor/service.py` | `tests/test_srm_skew_monitor.py::TestSrmSkewMonitor::test_welford_large_offset_and_zero_variance` |
| 冷门故障桶零样本或零转化 | 相对提升率与方差计算出现 `0/0` 异常 | 显式返回 `EMPTY_BUCKET`、`ZERO_CONVERSION_CONTROL` 及 Wilson 边界 | `src/repair_quote_ab/uplift_margin_eval/service.py` | `tests/test_uplift_margin_eval.py::TestUpliftMarginEval::test_empty_and_zero_conversion_bucket_guards` |
| 分布外商用机型或流量污染工单 | 未校准模型给出高置信错判报价 | 计算温度校准概率、Helmholtz 自由能及域白名单校验并强制转人工兜底 | `src/repair_quote_ab/quote_oos_probe/service.py` | `tests/test_quote_oos_probe.py::TestQuoteOosProbe::test_free_energy_and_domain_ood_rejection` |
| 均值偶发越线即熔断会误杀正常报价实验 | 小样本噪声把正常实验提前隔离，损失实验收益 | 区分均值越线（弱证据，`WARNING` 观察）与 Wilson 置信下界越线（强证据，`TRIPPED` 隔离），处置依据写入 `DispositionBasis` | `src/repair_quote_ab/rework_breaker_gate/service.py` | `tests/test_rework_breaker_gate.py::TestReworkBreakerGate::test_mean_breach_with_wilson_low_below_threshold_only_warns` |
| 大盘返修波动同时冲击对照与实验组 | 把系统性冲击误判为实验策略副作用而错误回切 | 对照组同步越预警线时执行单侧两比例 z 检验，组间不可区分则抑制回切（`CONTROL_COMOVEMENT_WARNING_HOLD`） | `src/repair_quote_ab/rework_breaker_gate/service.py` | `tests/test_rework_breaker_gate.py::TestReworkBreakerGate::test_control_comovement_even_with_wilson_breach_is_held` |
| 分流样本分布偏移污染比率对比 | 失衡样本下返修率对比失真，继续放量扩大返修损失 | 对分流桶执行卡方比例检验（$p<0.001$）确认严重失衡即熔断隔离，后续工单经 `list_tripped_experiments` 绕开该实验 | `src/repair_quote_ab/rework_breaker_gate/service.py` | `tests/test_end_to_end.py::TestEndToEndRepairQuoteAB::test_srm_skew_isolation_bypasses_routing_and_records_evidence_voucher` |
| 迟到的旧版实验样本回流到新版评估 | 旧版高返修样本触发新版实验误回切 | 比对 `sample_config_hash` 与激活 `config_hash`，不一致即拒绝评估（`STALE_REVISION_SAMPLE_REJECTED`），不写状态、不推进版本、不落凭证 | `src/repair_quote_ab/rework_breaker_gate/service.py` | `tests/test_end_to_end.py::TestEndToEndRepairQuoteAB::test_stale_legacy_revision_sample_never_rolls_back_live_experiment` |
| 换版或熔断回切后下游缓存脏读 | 线上继续沿用旧规则矩阵或旧阈值 | 换版/回切计算新 `config_hash` 并广播失效矩阵、熔断器与账本三处缓存 | `src/repair_quote_ab/quote_exp_registry/service.py` | `tests/test_end_to_end.py::TestEndToEndRepairQuoteAB::test_breaker_rollback_broadcast_invalidates_downstream_caches` |

## 4. 核心一致性与工程不变式
- **版本单调与传播一致性**：`quote_exp_registry` 每次推进版本或执行自动熔断回切时，均在 SQLite WAL `BEGIN IMMEDIATE` 锁下递增版本号、更新 `active_pointer` 与 `config_hash`，并同步失效 `quote_ortho_matrix`、`rework_breaker_gate`、`repair_ab_ledger` 的配置缓存。
- **幂等与确定性重放**：相同工单标识、城市编码、故障类别与盐值配置在任意重复请求下产出完全一致的 SHA-256 分桶编号；账本每条分流裁决单与熔断凭证均通过 `prev_hash` 串接校验，快照导出通过同目录临时文件配合 `os.replace` 保证原子落盘。

## 5. 当前范围与运行边界
- 纯 Python 3.11 标准库离线自足运行，不依赖第三方数值包或外部在线配置中心。
- 已知非目标范围：不包含实时流式 Kafka 消费端与跨机房分布式锁，单机并发依赖 SQLite WAL 本地事务保障。
