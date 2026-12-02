# 葶芽苗圃·育苗穴盘起苗损耗预估

分苗种交接预计补苗数量和备用池额度不足的穴盘，复核后签发实际补苗。

葶芽苗圃起苗组 · 11 人，每周把土球完整的幼苗移到周转盆。育苗工记录托盘穴深、基质含水、根团紧实度和脱盘保温时长。起苗组原按相同损耗预配补苗，总量看似够而高风险穴盘常短苗。

- 湿度变化对松散根团影响明显，线性外推偏差大。
- 不同播种批不能作为同一份留出。
- 仅按总数备苗无法决定哪种规格先用备用盘。

**上游** 穴盘号、作物、播种批分区、待起苗数、基质湿度、根团紧实度与历史实测损耗。

**下游** 分苗种交接预计补苗数量和备用池额度不足的穴盘，复核后签发实际补苗。

## 业务接口

| 模块 | 接口 |
|---|---|
| 穴盘起苗表 | `GET /api/datasets` 查询，`POST /api/datasets` 按内容哈希登记 CSV |
| 损耗估算任务 | `POST /api/runs` 提交异步计算，`GET /api/runs/{id}` 读取状态、结果和指标 |
| 按盘补苗预测 | `GET /api/domain/transplant-reserves/{run_id}` 提供下游结构化数据，`GET /api/runs/{id}/csv` 导出明细 |
| 按苗种备苗单 | `POST /api/runs/{id}/review` 复核签发，`GET /api/runs/{id}/handoff.csv` 导出已签发项目 |
| 审计 | `GET /api/audit` 读取导入、计算、签发、退回记录 |
| 补水配对试验 | `GET /api/trials` 列表，`POST /api/trials` 在同播种批、同苗种内配对并每对随机定补水盘，`GET /api/trials/{id}` 读冻结设计与最新快照 |
| 试验随到随估 | `POST /api/trials/{id}/records` 回传实测损耗与实际补水组别（重试幂等），`POST /api/trials/{id}/records.csv` 以 CSV 批量回传（表头兼容中英文别名），`GET /api/trials/{id}/report` 读原分组损耗率差范围与缺证据盘，`GET /api/trials/{id}/pairs.csv` 导出配对证据明细 |

## 模型与输入

**直方图梯度提升计数均值与保守补苗配额**

以训练穴盘的每苗损耗率为目标，在样本权重使用穴盘苗数，采用 HistGradientBoostingRegressor。留出批比较预测损耗数 MAE 与按总体历史损耗率的基线。以正向残差 80% 经验分位增加风险缓冲；按实际预计缺苗比例排序，从备用池以整株分配，缺额列待补。

| CSV 字段 | 含义 | 格式 |
|---|---|---|
| `sample_id` | 记录编号 | text |
| `split` | 用途 | 训练 / 留出 / 待处理 |
| `batch` | 播种批号 | text |
| `crop` | 苗种 | 鼠尾草 / 矮牵牛 / 百日菊 |
| `plants` | 待起株数 | 8–128 |
| `depth` | 孔穴深度 mm | 10–100 |
| `moisture` | 基质相对湿度 | 0–100 |
| `root` | 根团紧实度 | 0–1 |
| `minutes` | 移出保温时长 min | 0–120 |
| `loss` | 实测损耗株数 | 0–128 · 可空 |

运行参数 `reserve` 默认 24，范围 1–150。按待补比例顺序分配，未覆盖部分送班长补排。

数据不足或输入口径不成立时，任务返回 `failed` 及诊断信息。演示使用固定种子；可用数据版本 SHA-256、运行参数与依赖版本复现。

## 启动

```bash
cp .env.example .env
docker compose up -d --build --wait
curl -fsS http://127.0.0.1:19530/healthz
```

API `http://127.0.0.1:19530`，OpenAPI 入口 `/docs`，数据库端口 `18030`（loopback）。
网关、FastAPI、计算 worker、PostgreSQL 16、Redis 均由 Compose 管理。SQLAlchemy 负责持久化，scikit-learn/NumPy 与 SciPy 用于计算。

默认演示账号的邮箱为 `analyst@demo.local`、`reviewer@demo.local` 和 `viewer@demo.local`，统一密码 `Yangfan-demo-2026`。

| 角色 | 权限 |
|---|---|
| 分析员 `analyst` | 导入 CSV、提交计算、读取结果与导出 |
| 复核员 `reviewer` | 检查业务结果、签发或退回复核 |
| 观察员 `viewer` | 读取数据、计算、交接与审计 |

```bash
curl -fsS http://127.0.0.1:19530/api/auth/login \
  -H 'Content-Type: application/json' \
  -d '{"email":"analyst@demo.local","password":"Yangfan-demo-2026"}'
```

携带返回的 `token`，以 `Authorization: Bearer <token>` 访问业务接口。

## 演示班次

种子数据 `葶芽苗圃_transplant-reserves_2026-11-29.csv` 的文件可从数据版本接口导出。

1. 06:45 交出 葶芽苗圃_transplant-reserves_2026-11-29.csv 与昨日损耗。
2. 06:55 区分播种训练批、盲测批与今晨待起盘。
3. 07:05 输入 24 株备用苗。
4. 07:07 查看留出 MAE 和残差缓冲。
5. 07:15 核对高损耗盘和未覆盖苗数。
6. 07:25 按苗种签发补苗计划。

## 补水配对试验（随到随估）

为验证「补水能否减少起苗损耗」，在既有损耗模型之上新增配对随机试验模块
（`src/business/trial.py` 纯领域逻辑，`src/services/trials.py` 编排，
`src/routes/trials.py` 接口，表 `watering_trials / trial_records / trial_evidence`
由 `migrations/bootstrap.py` 在建表时自动创建）。

**配对规则（字典序最优，结果确定可复现）**

1. 用损耗模型（与 `src/business/forecast.py` 相同的 HistGradientBoosting
   超参、`loss/plants` 目标与 `plants` 样本权重）给出每盘预计损耗率；
   也可直接传入 `predicted_rate`，或复用已成功的 `/api/runs/{id}` 结果。
2. 只在同一 `batch`（播种批）且同一 `crop`（苗种）的盘之间配对；
   不同批、不同苗种绝不跨配。
3. 先让配对数最大（每组 `floor(n/2)`，奇数组恰好落单一盘）；
4. 再在所有最大基数配对中最小化各对「预计损耗率绝对差」之和。
   一维率值上等价于排序后相邻配对；奇数组枚举最优落单盘。
5. 每对用 `seed`（默认 `20261201`）驱动的 `random.Random` 独立抽签，
   随机指定一个 `water`（补水盘）与一个 `control`（对照盘）。
   设计（配对、组别、预计率、种子）创建即冻结；开试后只追加证据，
   不重配、不改组。

**回传与幂等**

`POST /api/trials/{id}/records`（分析员）接受 `{"records":[...]}` 批量，
也接受单条记录对象。每条记录按盘号 `tray_id`（兼容 `sample_id/盘号`
及中文别名）归到原配对；可带 `loss`（实测损耗株数，配合盘内 `plants`
算率）或 `loss_rate`，以及 `actual_watered` / `actual_arm`
（`water/control` 或 `补水/对照`）记录实际补水组别——补错组照实登记。

- 每条回传以 `record_key`（兼容 `record_id/事件编号`）在试验内唯一；
  未给键时用记录实质内容的 SHA-256 指纹。整包重试或同内容重传命中
  台账即记为 `duplicated`，不重复计入、不改变证据。

  现场设备若按 CSV 回传，可 `POST /api/trials/{id}/records.csv`
  （`Content-Type: text/csv`，UTF-8 带不带 BOM 均可）；表头使用上述
  别名即可，例如 `回传编号,盘号,实测损耗株数,实际是否补水`，解析后
  走同一套幂等与归并逻辑，同一份 CSV 重传同样全部计为重复。
- 迟到实测使用新键即可按原配对补入；同一盘的新记录做部分更新。
- 盘号不在冻结设计中返回 422，拒绝把记录挂到原配对之外。

**随到随估与证据范围**

`GET /api/trials/{id}/report`（或 `GET /api/trials/{id}`）每次用当前
证据重算。符号约定：

```
delta = 原分组对照盘(不补水制度)损耗率 − 原分组补水盘(补水制度)损耗率
delta > 0 表示补水降低起苗损耗
```

对每个配对盘，若其「原分组制度」下的实测率可用（已回实测，且没有明确
记录与原分组相反的实际组别；无偏差上报时按原分组执行），率取实测点；
否则该盘原制度率无证据，用物理区间 `[0,1]` 包住——包括两种情形：
实测未回（`missing_measurement`），或实测了但补错组
（`wrong_group`，观测只证明相反制度）。逐对给出
`pair_delta_interval`，试验级给出：

- `original_group_effect.range`：全按原分组操作时平均配对损耗率差的
  严格证据区间 `[lo, hi]`（另附 `range_sum`）；
- `original_group_effect.point`：所有对证据齐全时的点估计（区间退化为
  点）；`complete_pair_point`：仅证据齐全对的现算均值；
  `model_imputed_point`：缺证盘用模型预计率顶替的过渡读数；
- `actual_group_effect`：按实际补水组别（补错组照实归类，未报偏差按
  原分组推断）的 as-treated 配对点估计；
- `evidence_gaps` / `gap_tray_ids`：逐盘列出仍缺证据的盘、所属对、
  原分组与实际组别、缺口原因；`counts` 给出各类盘/对计数与
  `fully_evidenced`。

区间是缺失证据下的确定性界，不是置信区间；证据回齐且无补错组时区间
收缩为点估计。

**接口示例**

```bash
TOKEN=$(curl -fsS http://127.0.0.1:19530/api/auth/login \
  -H 'Content-Type: application/json' \
  -d '{"email":"analyst@demo.local","password":"Yangfan-demo-2026"}' \
  | python3 -c 'import sys,json;print(json.load(sys.stdin)["token"])')

# 方式一：直接提交穴盘清单（已带模型预计率）
curl -fsS http://127.0.0.1:19530/api/trials \
  -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"name":"2026-12-01 补水试验","seed":20261201,"trays":[
    {"sample_id":"WT-001","batch":"W-01","crop":"鼠尾草","plants":64,
     "depth":40,"moisture":60,"root":0.5,"minutes":30,"predicted_rate":0.18},
    {"sample_id":"WT-002","batch":"W-01","crop":"鼠尾草","plants":64,
     "depth":42,"moisture":58,"root":0.55,"minutes":32,"predicted_rate":0.19}
  ]}'

# 方式二：用已登记 CSV（候选 split=待处理，历史带 loss 行训练模型）
curl -fsS http://127.0.0.1:19530/api/trials \
  -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"name":"CSV 配对试验","dataset_id":"<数据集 id>"}'

# 方式三：复用成功计算单的 predicted 损耗株数（率 = predicted / plants）
curl -fsS http://127.0.0.1:19530/api/trials \
  -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"name":"复用 run 配对","dataset_id":"<数据集 id>","run_id":"<run id>"}'

# 随到随估：回传实测与补错组记录（重试同一批会返回 duplicated）
curl -fsS http://127.0.0.1:19530/api/trials/<试验 id>/records \
  -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"records":[
    {"record_key":"M-WT-001-w1","tray_id":"WT-001","loss":6},
    {"record_key":"R-WT-001-route","tray_id":"WT-001","actual_watered":false}
  ]}'

curl -fsS http://127.0.0.1:19530/api/trials/<试验 id>/report \
  -H "Authorization: Bearer $TOKEN"
curl -fsS http://127.0.0.1:19530/api/trials/<试验 id>/pairs.csv \
  -H "Authorization: Bearer $TOKEN" -o pairs.csv
```

**离线场景演练与测试**

不依赖 Docker / PostgreSQL / Redis，可用脚本完整演练「配对→随机分组→
第一波回传→整包重试→迟到补入→补错组→区间与缺证清单」，并内置
暴力枚举配对最优性、同种子复现、重试幂等、证据界覆盖隐藏原分组潜在
结局等自检，产物（各波报告 JSON、配对 CSV、设计与状态、汇总）写入
`../trial_output/`：

```bash
cd backend
python -m scripts.watering_trial demo --out ../trial_output
python -m scripts.watering_trial verify
python -m pytest tests/ -q
```

## 维护

- 在容器内重播 seed，执行 `docker compose exec -T backend python -m scripts.seed_demo`。同内容只登记一次。
- 本地开发可安装 `backend/requirements.txt`，进入 `backend/` 后为 API 与 worker 设置相同的数据库和 Redis 连接，再分别运行 `uvicorn src.main:app` 和 `python -m src.worker`。
- `backend/src/business` 存放数据生成、核心算法和业务交接，`models/routes/services` 管理存储、认证、任务和复核，`scripts/seed_demo.py` 与 `migrations` 负责初始化。
- `BACKEND_PORT`、`DB_PORT` 控制本机端口，`SEED_DEMO` 控制启动演示数据，`DB_PASSWORD` 和 `JWT_SECRET` 配置连接与签名。部署时使用独立签名密钥及数据库密码，并关闭演示数据。
- `Role`、`Stage`、`Decision` 位于 `src/constants/workflow.py`，用于 JWT、运行响应和复核接口。
- 停止本项目用 `docker compose down`，保留数据库与计算产物命名卷。

本项目采用 MIT 许可，详见 LICENSE。
