# `repair_quote_ab` 规格与数学契约

## 1. 数据契约与持久化表结构

### 1.1 工单请求契约 (`RepairQuoteRequest` -> `NormalizedQuoteRequest`)
- `ticket_id`: 非空字符串，经 NFKC 与零宽字符清洗。
- `appliance_type`: 标准化家电品类编码（`AIR_CONDITIONER`, `REFRIGERATOR`, `WASHING_MACHINE`, `WATER_HEATER`, `RANGE_HOOD`, `DISHWASHER`）。
- `fault_category`: 标准化故障大类编码（`COMPRESSOR_FAILURE`, `INVERTER_BOARD_FAULT`, `REFRIGERANT_LEAK`, `DRUM_BEARING_NOISE`, `HEATING_ELEMENT_FAULT`, `DRAIN_PUMP_CLOG`, `THERMOSTAT_DRIFT`）。
- `city_tier`: `T1 | T2 | T3 | T4`。
- `warranty_status`: `IN_WARRANTY | OUT_OF_WARRANTY | EXTENDED_WARRANTY`。
- `estimated_parts_cents`: 整数分，`>= 0`；`base_quote_cents`: 整数分，`> 0`。
- `request_ts_utc`: 支持 `Z` 或时区偏移（如 `+08:00`）ISO-8601 或非负 Epoch 秒，统一转换至 UTC Epoch 秒 `request_epoch_utc`。

### 1.2 SQLite WAL 持久化表
- `experiment_revisions(version, config_hash, policy_json, layers_json, status, author, reason, created_at_utc)`
- `active_pointer(singleton_id=1, active_version, config_hash, updated_at_utc)`
- `breaker_states(experiment_id, state, rework_rate_7d, complaint_rate_7d, sample_count, trip_reason, config_hash, updated_at_utc)`
- `ab_decisions(..., config_hash, prev_hash, entry_hash, created_at_utc)`
- `breaker_vouchers(..., config_hash, prev_hash, voucher_hash, created_at_utc)`

## 2. 核心算法与数学公式

### 2.1 确定性 SHA-256 盐值正交分桶
$$\text{bucket\_id} = \text{uint64\_be}(\text{SHA256}(\text{salt} \parallel \text{routing\_key} \parallel \text{layer\_id})_{0:8}) \bmod N_{\text{buckets}}$$

其中 $\text{routing\_key} = \text{ticket\_id} \mid \text{city\_code} \mid \text{fault\_category}$，默认 $N_{\text{buckets}} = 1000$。

### 2.2 正交/互斥优先仲裁与半开时间窗
- 优先级序：`GLOBAL_EMERGENCY_STOP (0) > MUTEX_DOMAIN (1) > ORTHO_LAYER (2) > BASELINE_FALLBACK (3)`，同级按 `(-priority_boost, layer_id, rule_id)` 升序，确保输出与规则输入顺序无关。
- 时间窗生效判定严格半开：`start_epoch <= req_epoch < end_epoch`。
- 同层同分桶段重叠判定：`max(s_a, s_b) < min(e_a, e_b)` 且 `max(b_a0, b_b0) < min(b_a1, b_b1)`。

### 2.3 SRM 卡方检验与单趟 Welford 方差
- Pearson 卡方统计量：$\chi^2 = \sum_{i=1}^k \frac{(O_i - E_i)^2}{E_i}$，其中 $E_i = N \cdot r_i / \sum_j r_j$，通过正则化不完全伽马函数计算上尾 $p$ 值，当 $p < \alpha$（默认 `0.001`）判定 `SRM_SKEW_DETECTED`。
- 单趟 Welford 更新：
  $$\delta_1 = x_n - \mu_{n-1},\quad \mu_n = \mu_{n-1} + \frac{\delta_1}{n},\quad \delta_2 = x_n - \mu_n,\quad M_{2,n} = M_{2,n-1} + \delta_1 \delta_2$$
  标准差计算采用 $\sigma = \sqrt{\max(0, \text{var}) + \varepsilon}$，当原始方差为 $0$ 时返回 `z_score = 0.0` 与诊断码 `ZERO_VARIANCE_BUCKET`。

### 2.4 平移 LogSumExp、Helmholtz 自由能与数值容限
- 平移 LogSumExp：$m = \max_j (z_j / T)$，
  $$\text{LSE}(z; T) = m + \ln \sum_j \exp\left(\frac{z_j}{T} - m\right)$$
  相对 60 位高精度 `decimal.Decimal` 参考基线误差要求 `< 1e-6`。
- Helmholtz 自由能：$E(x; T) = -T \cdot \text{LSE}(z; T)$；当 $E(x; T) > E_{\max}$ 或最高校准概率低于阈值或品类/故障不在允许集合内时，触发 `OOD_REJECTED` 并回退人工核价基线。

## 3. 退化状态码清单
- `VALIDATION_FAILED` / `VALIDATION_REJECTED_FALLBACK`
- `TIME_WINDOW_OVERLAP`
- `SRM_SKEW_DETECTED` / `EMPTY_TRAFFIC_BUCKET`
- `ZERO_VARIANCE_BUCKET` / `EMPTY_SERIES`
- `REWORK_RATE_7D_BREACH` / `COMPLAINT_RATE_7D_BREACH`
- `EMPTY_BUCKET` / `ZERO_CONVERSION_CONTROL` / `DEGENERATE_ZERO_VARIANCE_UPLIFT`
- `OOD_REJECTED` / `POLLUTED_TRAFFIC_ISOLATED`
- `STALE_REVISION_CONFLICT`
- `STALE_REVISION_SAMPLE_REJECTED`：健康样本携带的 `sample_config_hash` 与当前激活 `config_hash` 不一致，判定为迟到的旧版样本，拒绝评估且不触发新版回切。
- `WEAK_EVIDENCE_WARNING_HOLD`：实验组均值越过护栏但 Wilson 置信下界未越线，证据强度不足，仅进入 `WARNING` 观察。
- `CONTROL_COMOVEMENT_WARNING_HOLD`：同期对照组返修/客诉同步上升且两比例 z 检验无法区分两组，判定为系统性冲击，实验组仅均值越线不得回切。

## 4. 七日返修熔断的观察/隔离决策契约

### 4.1 评估前置门禁（按顺序短路）
1. **旧版样本门禁**：`sample_config_hash` 非空且不等于熔断器当前 `active_config_hash` 时，输出 `accepted=false`、`STALE_REVISION_SAMPLE_REJECTED`，不写 `breaker_states`、不推进版本、不生成凭证。
2. **SRM 比例检验门禁**：对 `traffic_buckets` 执行 Pearson 卡方比例检验（$p < \text{srm\_alpha}$，默认 `0.001`），或样本显式 `srm_skewed=true`，直接熔断为 `TRIPPED`（原因 `SRM_TRAFFIC_CONTAMINATION_TRIP`），后续工单经 `list_tripped_experiments()` 绕开该实验；此时比率对比本身已不可信，不再作为隔离依据。
3. **已隔离/样本量门禁**：已处于 `TRIPPED/COOLDOWN` 的实验保持隔离；`sample_count < min_samples_to_trip` 时维持原状态（`INSUFFICIENT_SAMPLES_HOLD`）。

### 4.2 证据强度分层（观察 vs 隔离）
- 弱证据（观察）：实验组率均值 $\hat p > T$ 但 Wilson 下界 $p_L \le T$，进入 `WARNING`（`WEAK_EVIDENCE_WARNING_HOLD`），实验继续承接流量。
- 强证据（隔离）：Wilson 下界 $p_L > T$，或均值越线且两比例 z 检验证明实验组显著差于同期对照组时，熔断为 `TRIPPED` 并下发 `BASELINE_FALLBACK` 回切指令。
- 对照组同步上升抑制：对照组率达到 $T \cdot \text{warning\_ratio}$ 预警线，且单侧两比例 z 检验（默认 $\alpha=0.01$）不显著时，该指标记入 `held_back_metrics`，即使 Wilson 下界越线也不得仅凭该指标回切。

### 4.3 两比例 z 检验（合并方差）
$$z = \frac{\hat p_t - \hat p_c}{\sqrt{\hat p(1-\hat p)\left(\frac{1}{n_t}+\frac{1}{n_c}\right)}},\quad \hat p = \frac{x_t+x_c}{n_t+n_c}$$
单侧上尾 $p$ 值由 $z^2 \sim \chi^2(df=1)$ 复用卡方生存函数除以 2 得到；合并方差退化（全 0/全 1）时返回 `significant=false` 与 `degenerate_pooled_variance` 诊断。

### 4.4 熔断凭证处置依据（DispositionBasis）
每次评估（含拒绝）产出 `DispositionBasis`，熔断时随 `breaker_vouchers` 落盘并纳入 SHA-256 哈希链，字段包含：决策与原因码、实验组/对照组率与 Wilson 下界、阈值、双端 `config_hash`、`stale_sample`、SRM 检验证据、两比例检验证据、`mean_breach_metrics`、`wilson_breach_metrics`、`held_back_metrics` 与文字说明。凭证表新增 `disposition_basis_json` 列，旧库经启动时幂等 `ALTER TABLE` 迁移兼容。
