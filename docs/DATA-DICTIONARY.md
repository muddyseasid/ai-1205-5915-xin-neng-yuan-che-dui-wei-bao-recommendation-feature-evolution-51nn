# 数据字典与特征规范 (`ev_maint_feats`)

## 1. 原始 BMS 遥测与实体标识字段 (`RawBmsEvent`)

| 字段名 | 类型 | 单位 / 约束 | 说明 |
| --- | --- | --- | --- |
| `seq_id` | `str` | 非空 | 厂商上报流水号 |
| `fleet_id` | `str` | 非空 | 车队编号（如 `FLT-SZ-RIDE-01`） |
| `vin` | `str` | 17 位字母数字（允许缺失） | 车辆识别代号，代表元最高优先级 |
| `plate` | `str` | 清洗空白与连字符 | 车牌号（用于等价类合并） |
| `pack_sn` | `str` | 非空前缀匹配 | 动力电池包序列号 |
| `obd_device_id` | `str` | 可选 | 车载诊断终端号 |
| `source_vendor` | `str` | `BYD-BMS` / `CATL-G3` / `GOTION-LFP` / `CALB-HV` | BMS 供应商协议标识 |
| `event_ts` | `int` | Unix 秒级时间戳 `> 0` | 遥测采集时间 |
| `schema_version` | `str` | `v1` 或 `v2` | 上报字段标度版本 |
| `soh_raw` | `float` | `v1`: `[0,1]`；`v2`: `[20,100]` | 电池健康度原始读数 |
| `dcir_raw` | `float` | `v1`: 欧姆；`v2`: 毫欧 `> 0` | 直流内阻原始读数 |
| `fast_charge_raw` | `float` | `v1`: `0-100`；`v2`: `0-1` | 历史快充占比 |
| `cell_temp_delta_c` | `float` | `[0, 45]` 摄氏度 | 电芯最大温差 |
| `daily_mileage_km` | `float` | `>= 0` 公里 | 日均行驶里程 |

## 2. 12 维维保推荐特征向量 (`FEATURE_NAMES`)

| 索引 | 特征名称 | 计算公式 / 物理意义 | 数值范围 |
| --- | --- | --- | --- |
| 0 | `soh_pct_norm` | `soh_pct_canonical / 100.0` | `[0.20, 1.00]` |
| 1 | `soh_bin_norm` | `soh_bin_idx / max(1, len(edges) - 2)` | `[0.0, 1.0]` |
| 2 | `dcir_mohm_norm` | `dcir_mohm_canonical / 100.0` | `[0.01, 3.50]` |
| 3 | `fast_charge_ratio` | 归一化快充占比 | `[0.0, 1.0]` |
| 4 | `cell_temp_delta_norm` | `min(2.5, cell_temp_delta_c / 20.0)` | `[0.0, 2.5]` |
| 5 | `daily_mileage_norm` | `min(2.5, daily_mileage_km / 300.0)` | `[0.0, 2.5]` |
| 6 | `soh_zscore` | 车队 Welford SOH 标准分（零方差钳位 `0.0`） | `[-6.0, 6.0]` |
| 7 | `dcir_zscore` | 车队 Welford 内阻标准分（零方差钳位 `0.0`） | `[-6.0, 6.0]` |
| 8 | `coldstart_soh_delta` | `(vehicle_soh - coldstart.blended_soh_pct) / 100.0` | `[-0.8, 0.8]` |
| 9 | `coldstart_dcir_delta` | `(vehicle_dcir - coldstart.blended_dcir_mohm) / 50.0` | `[-2.0, 6.0]` |
| 10 | `prior_workorder_severity` | `min(1.0, sum(wo.severity for wo.created_ts <= cutoff_ts))` | `[0.0, 1.0]` |
| 11 | `coldstart_workorder_rate` | 车队历史与分层先验收缩后的工单发生率 | `[0.0, 1.0]` |

## 3. 车辆登记名册与证据分级 (`registered_vehicles` / M8)

### 3.1 登记名册条目 (`RegisteredVehicle`)

| 字段名 | 类型 | 说明 |
| --- | --- | --- |
| `canonical_vehicle_id` | `str` | 登记的规范车辆标识；裸 VIN 自动与遥测侧 `vin:<VIN>` 规范键对齐 |
| `fleet_id` | `str` | 所属车队 |
| `registered_ts` | `int` | 登记/入网 Unix 秒级时间戳（别名 `onboarded_ts`） |
| `vin` / `plate` | `str` | 可选展示标识，仅用于审计，不参与打分 |

### 3.2 证据状态 (`VehicleEvidence.status`)

证据分级严格以 `cutoff_ts` 为界：只有 `event_ts <= cutoff_ts` 的有效遥测才算历史证据，未来事件一律不计。

| 状态 | 判定条件 | 当日排程建议 | 是否按新车 |
| --- | --- | --- | --- |
| `telemetry_active` | 已登记且回看窗内有有效遥测 | `feature_driven_scheduling` | 否 |
| `reported_then_silent` | 截止前曾上报、但回看窗内无事件 | `priority_reconnect_and_inspect` | **否**（保留最后已知值，重连优先） |
| `registered_never_reported` | 在名册内且截止前零历史遥测 | `coldstart_floor_inspection` | **是**（唯一可享冷启保底） |
| `unregistered_telemetry` | 有遥测但名册无对应条目 | `quarantine_verify_registration`（不排程） | 否 |

### 3.3 凭证策略上下文 (`receipt.payload.policy_context`)

回看窗或先验权重调整后，维保得分随之变化，且每条凭证记录当次实际取值，可离线复核：

| 字段 | 含义 |
| --- | --- |
| `cutoff_ts` / `window_start_ts` | 当次严格截止点与窗口起点 |
| `lookback_seconds_used` / `lookback_seconds_requested` | 实际生效与请求的回看窗秒数 |
| `min_samples_for_empirical` | 经验直采阈值 |
| `selected_prior_id` / `selected_prior_strength_k` | 命中的先验规则与其实际权重 K |
| `shrinkage_alpha` | 经验贝叶斯收缩系数 `n/(n+K)` |
| `urgency_bias` / `urgency_weights` | 紧迫度打分的偏置与 12 维权重 |
| `config_hash` / `view_version` | 激活视图指纹与版本 |

## 4. SQLite WAL 核心数据表

- `ev_view_versions`：存储每个 `(view_name, version_tag)` 的标度模式、分箱边界、`config_hash` 与当前修订号。
- `ev_view_revision_head`：单行乐观锁头表，`BEGIN IMMEDIATE` 原子校验并递增 `current_revision`。
- `ev_view_audit`：记录 `bootstrap`、`evolve`、`rollback` 历史变更与操作原因。
- `ev_feature_receipts`：存储每个车辆特征包的血缘凭证，含 `config_hash`、`coldstart_tier`、`welford_count`、`leaked_future_count`、向量摘要，以及 `payload` 内的证据状态、排程建议与 `policy_context` 策略取值。
