# AVA v0.2 工程冻结规格书（最终冻结版）

**版本**：v0.2-frozen（已合并终审 3 项修订）｜**日期**：2026-12-03｜**项目**：Adaptive Vision Agent（AVA）｜**状态**：已冻结，进入阶段 1 建仓编码

---

## 0. 摘要（给项目负责人看的白话版）

这份文档是经过两轮工程对齐与终审放行后的**最终冻结版规格书**，作为阶段 1 编码与 Codex 验收的唯一基准。核心原则就 4 句话：

1. **长期方向不变**：从看**电脑实机画面（如游戏）和连续视频流**起步，逐步演进到看**现实世界（摄像头与物理环境）**的持续视觉感知与多模型认知，不做办公软件/填表自动化（RPA）。
2. **第一期先造“可复现实验台”，不造重产品**：先做出一个轻量、无界面负担、能把同一段画面反复回放对比不同算法和模型效果的核心引擎；先把“能不能准确抓住画面里的真正变化、省了多少资源、不同模型有没有真提升”用数据测清楚，再决定深水区投入。
3. **默认不产生云 API 账单**：官方付费 API 默认关闭；第一期靠**本地自动变化检测 + 阶段 2 本机硬件摸底后按实测矩阵评估本地轻量 VLM（不产生按量 API 账单，但会消耗本机电力、硬件与开发时间）+ 网页版 Gemini/ChatGPT 订阅做 8～12 个典型难例的手工抽检**来完成验证。
4. **从第一天就兼容 Codex 无头自动化测试**：所有核心逻辑与 Windows 抓屏解耦，黄金回归基于规范化 PNG 帧序列 + `manifest.json`，在无显示器、无外网、无 API Key 的 Linux 环境里一键 `pytest` 跑通。

---

## 一、第一期范围冻结（做什么 / 明确不做）

### 1.1 第一期必须交付（In-Scope）

1. **OS 无关的无头核心包 `ava_core`**：纯 Python + 跨平台无头依赖，不直接调用 Windows/macOS/Linux 抓屏或系统凭据 API。
2. **统一帧源接口 `FrameSource`**：规范化无损帧序列 `ImageSequenceSource`（阶段 1 黄金回归主输入）、`VideoFrameSource` 接口与可选适配器（阶段 1/2 独立集成测试）、Windows 平台层 `LiveWindowSource`（阶段 2）。
3. **录制—回放—全链路追踪底座（Record / Replay / Trace）**：统一录制时间轴（`recording_id` + `source_frame_index` + `timestamp_relative_ms`），支持同一素材反复灌给不同策略，输出结构化 JSONL / SQLite 日志与对比报告。
4. **可插拔变化检测与触发策略**：覆盖屏幕/游戏场景与带噪点真实视频场景的基础触发策略，外加隐私遮罩与可选静态 ROI。
5. **分阶段激活的数据契约**：Pydantic v2 + JSON Schema 导出，阶段 1 只实现主流程实际调用的 7 个核心契约，不堆砌空壳类。
6. **三重模型接口**：`MockProvider`、`RecordedProvider`（脱敏历史响应回放）、`LocalVLMProvider`（阶段 2 硬件摸底后按候选矩阵决定是否启用）以及人工订阅证据包导出/回填格式；预留云端官方 API Adapter 接口但默认关闭。
7. **双测试域评测素材与事件级评估器**：
   - **域 1**：《杀戮尖塔 2》（STS2）电脑实机画面；
   - **域 2**：真实场景连续短视频（2～3 分钟固定机位、无敏感个人隐私、明确获得拍摄者同意的物理桌面/环境变化视频，或无版权公开实拍视频）。
   - 冻结一对一事件匹配规则、`FP per minute`、检测延迟与 FN/FP 明细输出。
8. **CLI 跑批工具 + 无头一键 `pytest` 回归套件**（面向 Codex 沙箱直接验收）。
9. **（阶段 3）按需式双模型黑板对照实验 + 极简本地 Web Trace Viewer**（只读回放为主，用于肉眼核对帧、状态与分歧）。

### 1.2 第一期明确不做（Out-of-Scope）

- 完整跨平台桌面 GUI（Tauri / Electron / 复杂可视化配置器）；
- TypeScript SDK、插件市场、多用户账户系统；
- 模拟办公软件 / 表单工单网页测试域；
- 原生实时音视频推流（模式 A）；
- 自动化双模型常驻主循环；
- 在线统计置信度自校准、小样本自动改写路由权重、高模型自动生成并下放可执行规则；
- 通用桌面语义状态全自动维护；
- 自动操控鼠标/键盘/游戏/机器人/工业设备；
- 默认付费云 API，或任何抓取/改造消费端订阅网页登录态充当自动 API 的行为；
- 任何未经同一素材实测的性能承诺（如预设节省比例或预设本地模型必然流畅）。

---

## 二、仓库结构与模块边界（面向开发与 Codex 测试）

```text
ava/
├── AGENTS.md                         # 仓库硬约束、目录边界与一键测试说明（面向 Codex/AI）
├── pyproject.toml                    # Python 3.11+；核心零 OS 依赖；可选 [video] / [windows] / [local-vlm] / [viewer]
├── src/
│   ├── ava_core/                     # 严禁 import win32/ctypes抓屏/keyring 等平台模块
│   │   ├── clock.py                  # Clock 接口、SystemClock、FakeClock
│   │   ├── contracts/                # Pydantic v2 数据契约与 JSON Schema 导出
│   │   ├── sources/                  # FrameSource 接口、ImageSequenceSource(manifest)、VideoFrameSource(可选)
│   │   ├── perception/               # 隐私遮罩、静态 ROI、可插拔 TriggerPolicy / ChangeDetector
│   │   ├── events/                   # 确定性 EventBus、EvidencePacket 构建器
│   │   ├── providers/                # ProviderAdapter 协议、MockProvider、RecordedProvider、人工导出回填
│   │   ├── replay/                   # Record/Replay Runner、确定性回放控制
│   │   ├── trace/                    # JSONL / SQLite TraceLogger、配置与代码版本哈希
│   │   ├── eval/                     # 数据集加载、一对一事件匹配、Precision/Recall/F1、FP/min 与 FN/FP 明细
│   │   ├── session/                  # [阶段 2-3] 会话管理、WorldStateSnapshot
│   │   ├── router/                   # [阶段 3] RouterPolicy（Strong-only / Static-rule / Small-first）
│   │   ├── blackboard/               # [阶段 3] 防锚定双模型黑板协议
│   │   └── cli.py                    # 统一 CLI（replay / eval / export-packet / import-review / inspect）
│   └── ava_platform/
│       └── windows/                  # [阶段 2] LiveWindowSource、本地录制器、Windows 凭据库适配、硬件探测脚本
├── fixtures/                         # 仓库内置极轻量脱敏规范化 PNG 帧序列 + manifest + 标注 + Cassette 样本
├── datasets/                         # .gitignore 忽略；本地存放较大 STS2 与真实视频原始录制文件
└── tests/
    ├── unit/                         # 纯无头单元测试（Codex 默认运行）
    ├── replay/                       # 功能确定性回放与评测回归测试（Codex 默认运行）
    ├── integration_video/            # @pytest.mark.live_video（原始视频解码独立集成测试）
    ├── integration_windows/          # @pytest.mark.live_windows（仅 Windows 本机显式运行）
    └── integration_models/           # @pytest.mark.local_vlm / @pytest.mark.live_api（显式运行）
```

**核心依赖红线**：`ava_core` 仅依赖纯 Python 与跨平台轻量库（`pydantic`、`numpy`、`pillow`、`sqlite3`、`pytest`），无显示器（`DISPLAY` 为空）和无外网环境下必须 100% 跑通。原始视频解码依赖（如 `opencv-python-headless` / `ffmpeg`）放在可选 `[video]` 组中，不耦合核心无头回归。

---

## 三、核心数据契约（分阶段激活，已合并修订 1 与修订 2）

### 3.1 阶段 1 冻结并实现的 7 个核心契约

1. **`Frame`**
   - `frame_id`、`recording_id`（跨录制唯一片段标识）、`source_id`、`domain`（`game_screen` / `real_video` / `other`）、`source_frame_index`（片段内从 0 开始单调帧号）、`timestamp_relative_ms`（相对片段起点的稳定时间轴，跨录制主时间字段）、`timestamp_monotonic_ms`（可选采集端原始单调时钟，不作为跨录制主键）、`width`、`height`、`pixel_format`、`image_ref`、`image_sha256`、`source_metadata`。
2. **`Event`**
   - `event_id`、`recording_id`、`seq`（单调递增序号）、`event_type`、`source_frame_index`、`timestamp_relative_ms`、`frame_id`、`region_ids`、`change_score`、`trigger_policy_id`、`trigger_reason`、`attribution_candidates`。
3. **`AttentionDecision`**
   - `decision_id`、`recording_id`、`policy_id`、`regions`（归一化坐标列表）、`sampling_interval_ms`、`target_resolution`、`reason`、`hard_constraints_applied`（如隐私遮罩或强制全图约束）。
4. **`EvidencePacket`**
   - `packet_id`、`recording_id`、`event_ids`、`frame_refs`、`global_context_ref`（整图或全局缩略图引用）、`roi_refs`、`task_context`、`unknowns`、`created_at_relative_ms`、`schema_version`。
5. **`ProviderRequest` / `ProviderResponse`**
   - `provider_id`、`model_id`、`request_id`、`schema_version`、`prompt_hash`、`input_refs`、`output_text`、`output_structured`、`usage_metadata`（输入输出 Token / 耗时 / 显存或费用元数据，可为空）、`latency_ms`、`error`（归一化错误码）、`is_recorded_replay`。
6. **`TraceRecord`**
   - `run_id`、`recording_id`、`seq`、`source_frame_index`、`timestamp_relative_ms`、`timebase`（如 `relative_ms`）、`clock_origin`（如 `fake_clock` / `recording_manifest` / `system_monotonic`）、`component`、`input_hash`、`output_hash`、`decision`、`latency_ms`（性能测量字段，与功能确定性分离）、`resource_metrics`、`code_version`、`config_hash`、`schema_version`。
7. **`Annotation`（含 `DatasetAnnotationBundle` 数据集元信息）**
   - 数据集级字段：`dataset_id`、`dataset_version`、`annotation_schema_version`、`temporal_tolerance_ms`、`spatial_match_rule`（`none` / `iou` / `center_distance` 及阈值）、`merge_gap_ms`（连续变化合并口径）。
   - 单条标注字段：`annotation_id`、`recording_id`、`domain`、`annotator_source`、`frame_start`、`frame_end`、`timestamp_start_ms`、`timestamp_end_ms`（均为相对片段起点）、`event_type`、`region`（可选归一化框 `[x1, y1, x2, y2]`）、`expected_detection`（`true` / `false`）、`importance`、`ground_truth_summary`、`ambiguity_note`。

### 3.2 阶段 2～3 激活的 4 个认知契约（命名与红线预先冻结）

8. **`StateCandidate`**：`key`、`value`、`source_type`（`observed` / `model_inferred` / `user_asserted` / `verified`）、`evidence_refs`、`observed_at_relative_ms`、`freshness`、`confidence_note`；`model_inferred` 禁止自动升级为 `verified`。
9. **`WorldStateSnapshot`**：`snapshot_id`、`recording_id`、`version`、`timestamp_relative_ms`、`fields`、`provenance`。
10. **`BlackboardEntry`**：`entry_id`、`packet_id`、`round_index`、`phase`（`independent_initial` / `peer_critique` / `final_revision`）、`author_model`、`claim`、`evidence_refs`、`falsification_condition`、`revision_reason`、`status`（`agreed` / `diverged` / `undetermined`）。
11. **`PredictionRecord`**：`prediction_id`、`packet_id`、`predicted_outcome`、`verify_after_ms`、`verification_status`（`pending` / `confirmed` / `refuted` / `inconclusive`）、`verification_evidence_refs`。

---

## 四、事件评测匹配规则与双测试域设计（已合并修订 2 与修订 3）

### 4.1 冻结的事件级一对一匹配规则

为保证不同触发策略和不同实现之间的指标严格可复现、可公平比较：

1. **一对一唯一匹配（1-to-1 Matching）**：
   - 每个检测事件最多匹配一个 `expected_detection=true` 的真值事件；每个真值事件最多被一个检测事件命中，杜绝连续重复触发刷高 TP。
   - 匹配候选条件：检测时间 `t_det` 落在 `[timestamp_start_ms - temporal_tolerance_ms, timestamp_end_ms + temporal_tolerance_ms]` 内；若双方均有区域标注且 `spatial_match_rule != none`，则需同时满足对应的 IoU 或中心点距离阈值。
   - 当存在多个合法候选时，按确定性优先级（先最小时间距离、再最小 `seq`）执行一对一贪心/稳定匹配。
2. **标准指标口径**：
   - **TP**：与真值事件完成一对一匹配的检测事件数；
   - **FN**：未被任何检测命中的真值事件数；
   - **FP**：未匹配任何真值事件的检测事件数（包含落在静默负样本段或干扰段的误报，以及针对同一真值的多余重复触发）；
   - **事件级 Precision / Recall / F1**：严格按 `TP / (TP + FP)`、`TP / (TP + FN)` 计算；
   - **FP per minute（每分钟误报数）**：按 `FP / (clip_duration_ms / 60000.0)` 报告，防止长静默段的连环误报被掩盖；
   - **检测延迟（Detection Latency）**：匹配对的 `t_det - timestamp_start_ms`（报告中位数、均值与 P95）。
3. **人工复核明细强制输出**：每份评测报告必须列出所有 **FN** 与 **FP** 对应的 `recording_id`、`annotation_id / event_id`、`source_frame_index`、`timestamp_relative_ms` 与触发分数，支持直接定位复核。
4. **标注边界规范**：对连续动作或持续变化，标注须明确起止帧与 `merge_gap_ms`；相邻间隔小于合并窗口的连续动作记为同一事件，避免评估标准漂移。

### 4.2 双测试域与规范化帧序列 Manifest

| 维度 | 域 1：STS2 电脑实机画面 | 域 2：真实场景连续短视频 |
| :--- | :--- | :--- |
| 画面特征 | 高信息密度 UI、离散回合、文本与数值敏感、粒子动画/悬停干扰 | 自然光波动、压缩噪点、连续物理运动、遮挡、物体移位、静默段 |
| 隐私与授权 | 本机单人游戏窗口，应用隐私遮罩排除非游戏区 | 固定机位、无敏感个人隐私、经拍摄者明确同意的实拍视频或无版权公开视频 |
| 黄金回放格式 | 规范化无损 PNG 帧序列 + `manifest.json` | 同上（原始 MP4/MKV 解码作为独立集成测试，不混入 Codex 黄金回归） |

**`manifest.json` 必填字段**：`recording_id`、`domain`、`source_video_sha256`（若源自视频）、`decoder_name_version`、`sampling_rule`、`color_conversion`、`duration_ms`、`frames[]`（每帧含 `source_frame_index`、`timestamp_relative_ms`、`file_name`、`width`、`height`、`image_sha256`）。

### 4.3 标注样本量分两档

- **M1（链路冒烟档）**：每域 10～15 关键事件 + 10～15 负样本窗口，快速跑通全链路；
- **M2（初步对比档）**：扩标至每域 30～50 关键事件 + 30～50 负样本窗口，配极简本地快捷键打标脚本，报告显式注明样本量与统计局限。

### 4.4 视觉触发策略对照与零 API 账单三层验证

- **本地触发策略对照组**：
  1. `FixedIntervalTrigger`（固定时间间隔抽帧基线）；
  2. `PixelDiffStabilityTrigger`（像素差分 + 画面稳定防抖，适配屏幕/游戏）；
  3. `NoiseTolerantMotionTrigger`（下采样平滑 + 区块结构/梯度变化抑制光照噪点，适配真实连续视频）；
  4. `StaticROI + GlobalContext`（阶段 2 可选实验组，默认整图为基线，局部裁切须保留全局上下文引用）。
- **不产生按量云 API 账单的三层语义验证**：
  1. **第一层（纯本地事件检测，100% 全自动）**：直接跑双域标注评测，输出 Precision/Recall/F1、FP/min、事件压缩比与延迟。
  2. **第二层（阶段 2 本机硬件探测 + 候选本地 VLM 矩阵）**：先运行硬件探测脚本，实测记录本机 GPU 型号与确切 VRAM、驱动/CUDA 与推理后端版本、16GB 系统可用 RAM、加载峰值显存/内存、单帧延迟、上下文长度与连续运行稳定性；再通过候选小模型矩阵实测决定是否启用 `LocalVLMProvider`（不预先指定某特定模型必须成功；若显存/速度/准确率不达标，如实记录并停用，不阻塞第一层与第三层）。注意：本地推理不产生按量 API 账单，但会消耗本机电力、硬件资源与开发时间。
  3. **第三层（已有订阅小样本手工抽检 8～12 例）**：通过 CLI `export-packet / import-review` 导出脱敏证据包，人工交由已有 Gemini Pro 与 ChatGPT 订阅独立评审并回填生成 `RecordedProvider` Cassette，用于验证防锚定双模型黑板协议。
  4. **官方云 API（默认关闭）**：仅保留标准适配器接口，未获项目负责人明确预算批准不启用。

---

## 五、Codex 无头测试与双轨确定性规范（已合并修订 1 与修订 3）

### 5.1 拆分“功能确定性”与“性能测量”

- **功能确定性（严格断言一致）**：在相同规范化帧序列、相同配置哈希、相同代码版本和相同 `seed` 下，重复回放必须产生完全一致的事件序列（`source_frame_index`、`timestamp_relative_ms`、`event_type`、`change_score`）、触发决策、一对一匹配结果与 TP/FP/FN 计数。
- **性能测量（独立章节报告，不要求逐字节相同）**：`latency_ms`、CPU、内存、显存等真实测量值随机器负载波动，在报告独立章节呈现，并附机器配置、OS、Python/依赖版本与测量方式，不纳入跨运行逐字节相等断言。

### 5.2 阶段 1 必须落地的 5 条硬确定性

1. **注入 `Clock`**：核心逻辑禁止直接调用系统墙钟，无头测试统一注入 `FakeClock`。
2. **显式随机种子**：所有随机逻辑必须传入显式 `seed` 并记入配置哈希。
3. **稳定时间轴与序号**：事件与 Trace 统一按 `(timestamp_relative_ms, seq)` 排序。
4. **全量版本与哈希**：Trace 记录 `run_id`、`recording_id`、`image_sha256`、`config_hash`、`schema_version`、`code_version`。
5. **严格无头隔离**：默认 `pytest` 只跑 `tests/unit/` 和 `tests/replay/`（基于规范化 PNG 帧序列 + `Mock/RecordedProvider`，零显示器、零外网、零 API Key）；原始视频解码、Windows 实机抓屏、本地 GPU VLM 与云 API 分别由 `live_video`、`live_windows`、`local_vlm`、`live_api` marker 严格隔离。

---

## 六、精简四阶段交付路线与验收卡

1. **阶段 1：无头核心骨架 + 规范化回放测试床（Codex 可全程验收）**
   - 交付：仓库骨架、`AGENTS.md`、7 个核心契约、`Clock/FakeClock`、规范化 `ImageSequenceSource`（manifest）与 `VideoFrameSource` 接口、3 种触发策略、隐私遮罩、确定性 `EventBus`、`MockProvider`、`RecordedProvider`、JSONL/SQLite Trace、一对一事件评估器（含 `FP/min` 与 FN/FP 明细）、CLI、内置脱敏黄金 PNG 夹具与无头 `pytest`。
   - 验收：无显示器/无外网/无 API Key 环境下 `pytest` 全绿；同一夹具连续回放两次的功能输出与 TP/FP/FN 计数严格一致，性能耗时独立记录。
2. **阶段 2：本机采集 + 双域数据 + 硬件探测与基线报告**
   - 交付：`ava_platform/windows/` 实时窗口录制器与隐私遮罩、极简本地打标脚本、本机硬件探测脚本与候选本地 VLM 实测矩阵、STS2 与真实短视频双域 M1→M2 规范化帧序列与标注、双域触发策略对比报告、8～12 例人工订阅抽检 Cassette。
   - 验收：产出首份双域真实对比基线报告与硬件探测实测结论；全程默认零云 API 账单。
3. **阶段 3：认知架构对照实验 + 极简本地 Web Trace Viewer**
   - 交付：激活 4 个认知契约；实现 `RouterPolicy`（`Strong-only` / `Static-rule` / `Small-model-first`）与防锚定黑板协议（独立初始判断冻结 → 最多一轮针对性互评 → 最多一轮修订 → 保留一致/分歧/无法判断）；离线输出能力画像、立场改变率与校准统计；提供只读为主的极简本地 Web Trace Viewer。
   - 验收：在相同 Cassette/模型样本上给出单模型 vs 双模型、三种路由策略的量化对比报告（如实报告增益或无显著收益）。
4. **阶段 4：数据驱动决定深水区**
   - 仅当阶段 2～3 数据证明存在明确瓶颈与净收益时，才选择性进入：局部动态高清变焦与自适应观察频率闭环、实时摄像头接入、原生实时流（模式 A）、授权预算后的云 API 对照、桌面 GUI 或跨平台采集适配。

---

## 七、终审冻结记录

- **终审依据**：`AVA v0.2 终审意见：补充三项后通过`（Doc ID: `154ysxiIIgJSzQ7BAK781S5Sxv0CPhC3CSFxXmo6LQSo`）
- **合并确认**：修订 1（统一录制时间轴 + 功能确定性与性能测量拆分）、修订 2（一对一事件匹配 + `FP/min` + FN/FP 明细）、修订 3（黄金回归规范化 PNG + manifest；本地 VLM 先硬件探测再按候选矩阵实测；成本表述校正）已全部合入本文档。
- **冻结决定**：停止第一阶段概念扩充，立即转入阶段 1 建仓与无头核心编码。
