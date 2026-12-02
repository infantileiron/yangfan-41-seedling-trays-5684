"""补水配对试验：配对优化、幂等归并与随到随估的证据界。

工单要求（葶芽苗圃补水试验）：

1. 用既有损耗模型（``HistGradientBoostingRegressor``，与
   :mod:`src.business.forecast.train` 同口径）给出每个穴盘的**预计损耗率**；
2. 只在同一播种批 ``batch``、同一苗种 ``crop`` 内配对；
3. 目标按字典序：先让配对数最多（每组 ``floor(n/2)``），再让各对
   预计损耗率绝对差之和最小；
4. 每对用固定随机种子随机指定一个「补水盘」(water)，另一个为对照
   (control)；配对与原分组在开试后冻结，不再重配；
5. 实测记录按原配对补入；同一回传（含重试）按记录键或内容指纹幂等去重；
6. 补错组照实记录（实际是否补水与原分组可能不一致）；
7. 实测未回齐或存在补错组时，给出「全按原分组操作」情形下平均损耗率差
   的严格证据区间，并逐盘标明证据状态与缺口原因。

损耗率差符号约定（全模块统一）：

    delta = r(原分组对照盘, 按对照制度不补水) - r(原分组补水盘, 按补水制度补水)

``delta > 0`` 表示补水降低起苗损耗。损耗率本身是比例，物理取值 ``[0, 1]``；
当某盘在「原分组制度」下的结局没有证据时，其未知率用区间 ``[0, 1]`` 包住，
由此得到配对差与试验平均差的确定性证据界（不是置信区间）。
"""

from __future__ import annotations

import hashlib
import json
import random
from datetime import datetime, timezone
from typing import Any, Iterable

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from src.business.trays import FEATURES, matrix

WATER = "water"        # 原分组：补水盘
CONTROL = "control"    # 原分组：对照盘
ARMS = (WATER, CONTROL)

DEFAULT_SEED = 20261201
MAX_TRAYS = 2000
MAX_RECORDS = 5000

# 证据状态
ST_COMPLETE = "complete"                  # 原分组制度下的实测率可用
ST_MISSING = "missing_measurement"        # 实测未回
ST_WRONG_ARM = "wrong_group"              # 实测了，但实际操作补错组，原制度结局未知

REASON_MISSING = "missing_measurement"
REASON_WRONG_ARM = "wrong_group"

# 兼容中文/英文/常见上游字段名的别名表。
TRAY_FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "sample_id": ("sample_id", "tray_id", "tray", "tray_no", "id", "盘号", "穴盘号", "记录编号"),
    "batch": ("batch", "sowing_batch", "batch_no", "播种批", "播种批号", "批次"),
    "crop": ("crop", "species", "seedling_crop", "苗种", "作物", "品种"),
    "plants": ("plants", "plant_count", "plant_num", "n_plants", "待起株数", "株数", "苗数"),
    "depth": ("depth", "depth_mm", "hole_depth", "孔穴深度", "穴深", "深度"),
    "moisture": ("moisture", "moisture_pct", "humidity", "基质湿度", "基质含水", "基质相对湿度", "湿度"),
    "root": ("root", "root_compact", "root_tightness", "root_index", "根团紧实度", "根团"),
    "minutes": ("minutes", "duration", "hold_minutes", "out_minutes", "移出保温时长", "保温时长", "时长"),
    "predicted_rate": ("predicted_rate", "pred_rate", "predicted_loss_rate", "rate_pred",
                       "预计损耗率", "预测损耗率", "模型损耗率"),
    "loss": ("loss", "measured_loss", "loss_count", "actual_loss", "实测损耗", "实测损耗株数", "损耗株数", "损耗数"),
}

RECORD_FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "record_key": ("record_key", "record_id", "event_id", "message_id", "transmission_id",
                   "upload_id", "id", "记录编号", "回传编号"),
    "tray_id": ("tray_id", "sample_id", "tray", "tray_no", "盘号", "穴盘号", "记录编号"),
    "measured_loss": ("loss", "measured_loss", "loss_count", "actual_loss", "实测损耗", "实测损耗株数", "损耗株数", "损耗数"),
    "plants": ("plants", "plant_count", "待起株数", "株数", "苗数"),
    "loss_rate": ("loss_rate", "rate", "measured_rate", "实测损耗率", "损耗率"),
    "actual_watered": ("actual_watered", "watered", "is_watered", "did_water", "actually_watered",
                       "实际补水", "是否补水", "补水了"),
    "actual_arm": ("actual_arm", "actual_group", "arm", "group", "actual_treatment",
                   "实际组别", "实际分组", "补入组", "补水组"),
    "note": ("note", "remark", "memo", "备注", "说明"),
}

WATER_WORDS = {"water", "watered", "treatment", "treated", "补水", "补水盘", "补水组", "处理组", "是", "true", "1", "y", "yes"}
CONTROL_WORDS = {"control", "unwatered", "no_water", "check", "对照", "对照组", "不补水", "未补水", "否", "false", "0", "n", "no"}


class TrialValidationError(ValueError):
    """试验输入或记录不满足口径。"""


# ---------------------------------------------------------------------------
# 数值与字段归一化
# ---------------------------------------------------------------------------

def _pick(raw: dict[str, Any], aliases: tuple[str, ...]) -> Any:
    for key in aliases:
        if key in raw and raw[key] is not None and raw[key] != "":
            return raw[key]
    return None


def _as_number(value: Any, field: str, *, minimum: float | None = None,
               maximum: float | None = None, integer: bool = False) -> float | int:
    if isinstance(value, bool):
        raise TrialValidationError(f"字段「{field}」不能是布尔值。")
    if isinstance(value, (int, float)):
        number = float(value)
    elif isinstance(value, str):
        text = value.strip().replace("％", "%")
        if text.endswith("%"):
            text = text[:-1].strip()
        try:
            number = float(text)
        except ValueError as exc:
            raise TrialValidationError(f"字段「{field}」不是数字：{value!r}。") from exc
    else:
        raise TrialValidationError(f"字段「{field}」不是数字：{value!r}。")
    if not np.isfinite(number):
        raise TrialValidationError(f"字段「{field}」必须是有限数值。")
    if minimum is not None and number < minimum:
        raise TrialValidationError(f"字段「{field}」不能小于 {minimum}。")
    if maximum is not None and number > maximum:
        raise TrialValidationError(f"字段「{field}」不能大于 {maximum}。")
    if integer:
        if not float(number).is_integer():
            raise TrialValidationError(f"字段「{field}」必须是整数。")
        return int(number)
    return number


def _as_bool(value: Any) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if value in (0, 1):
            return bool(value)
        raise TrialValidationError(f"布尔字段取值无法识别：{value!r}。")
    text = str(value).strip().lower()
    if text in WATER_WORDS:
        return True
    if text in CONTROL_WORDS:
        return False
    raise TrialValidationError(f"布尔字段取值无法识别：{value!r}。")


def _as_arm(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return WATER if value else CONTROL
    text = str(value).strip().lower()
    if text in WATER_WORDS:
        return WATER
    if text in CONTROL_WORDS:
        return CONTROL
    # 形如 "water-tray-3" / "对照盘" 之类的宽松包含匹配
    if "water" in text or "补水" in str(value):
        return WATER
    if "control" in text or "对照" in str(value):
        return CONTROL
    raise TrialValidationError(f"实际组别无法识别：{value!r}（应为 water/control 或 补水/对照）。")


def normalize_tray(raw: dict[str, Any], index: int = 0, *, history: bool = False) -> dict[str, Any]:
    """把上游穴盘记录归一化为试验内部口径。

    ``history=True`` 时要求带实测 ``loss``（用于训练损耗模型）。
    """
    if not isinstance(raw, dict):
        raise TrialValidationError(f"第 {index + 1} 条穴盘记录必须是对象。")
    sid = _pick(raw, TRAY_FIELD_ALIASES["sample_id"])
    if sid is None or not str(sid).strip():
        raise TrialValidationError(f"第 {index + 1} 条穴盘记录缺少盘号 sample_id。")
    sid = str(sid).strip()
    if len(sid) > 120:
        raise TrialValidationError(f"盘号 {sid} 超过 120 字符。")

    batch = _pick(raw, TRAY_FIELD_ALIASES["batch"])
    crop = _pick(raw, TRAY_FIELD_ALIASES["crop"])
    if batch is None or not str(batch).strip():
        raise TrialValidationError(f"盘 {sid} 缺少播种批 batch。")
    if crop is None or not str(crop).strip():
        raise TrialValidationError(f"盘 {sid} 缺少苗种 crop。")
    batch, crop = str(batch).strip()[:120], str(crop).strip()[:40]

    plants = _as_number(_pick(raw, TRAY_FIELD_ALIASES["plants"]), "plants",
                        minimum=1, maximum=500, integer=True)
    depth = _as_number(_pick(raw, TRAY_FIELD_ALIASES["depth"]), "depth", minimum=10, maximum=100)
    moisture = _as_number(_pick(raw, TRAY_FIELD_ALIASES["moisture"]), "moisture", minimum=0, maximum=100)
    root = _as_number(_pick(raw, TRAY_FIELD_ALIASES["root"]), "root", minimum=0, maximum=1)
    minutes = _as_number(_pick(raw, TRAY_FIELD_ALIASES["minutes"]), "minutes", minimum=0, maximum=120)

    tray: dict[str, Any] = {
        "sample_id": sid, "batch": batch, "crop": crop, "plants": int(plants),
        "depth": float(depth), "moisture": float(moisture), "root": float(root),
        "minutes": float(minutes),
    }

    rate = _pick(raw, TRAY_FIELD_ALIASES["predicted_rate"])
    if rate is not None:
        tray["predicted_rate"] = float(_as_number(rate, "predicted_rate", minimum=0, maximum=1))

    loss = _pick(raw, TRAY_FIELD_ALIASES["loss"])
    if loss is not None:
        loss_int = _as_number(loss, "loss", minimum=0, maximum=tray["plants"], integer=True)
        tray["loss"] = int(loss_int)
    elif history:
        raise TrialValidationError(f"历史盘 {sid} 缺少实测损耗 loss。")
    return tray


def normalize_record(raw: dict[str, Any]) -> dict[str, Any]:
    """归一化一条随到记录；只保留出现过的字段，便于部分更新。"""
    if not isinstance(raw, dict):
        raise TrialValidationError("每条回传记录必须是对象。")
    tray_id = _pick(raw, RECORD_FIELD_ALIASES["tray_id"])
    if tray_id is None or not str(tray_id).strip():
        raise TrialValidationError("回传记录缺少盘号 tray_id。")
    rec: dict[str, Any] = {"tray_id": str(tray_id).strip()[:120]}

    key = _pick(raw, RECORD_FIELD_ALIASES["record_key"])
    if key is not None:
        rec["record_key"] = str(key).strip()[:128]

    loss = _pick(raw, RECORD_FIELD_ALIASES["measured_loss"])
    if loss is not None:
        rec["measured_loss"] = int(_as_number(loss, "measured_loss", minimum=0, maximum=500, integer=True))

    plants = _pick(raw, RECORD_FIELD_ALIASES["plants"])
    if plants is not None:
        rec["plants"] = int(_as_number(plants, "plants", minimum=1, maximum=500, integer=True))

    rate = _pick(raw, RECORD_FIELD_ALIASES["loss_rate"])
    if rate is not None:
        rec["loss_rate"] = float(_as_number(rate, "loss_rate", minimum=0, maximum=1))

    watered = _pick(raw, RECORD_FIELD_ALIASES["actual_watered"])
    arm = _pick(raw, RECORD_FIELD_ALIASES["actual_arm"])
    if arm is not None:
        rec["actual_watered"] = _as_arm(arm) == WATER
    elif watered is not None:
        rec["actual_watered"] = _as_bool(watered)

    note = _pick(raw, RECORD_FIELD_ALIASES["note"])
    if note is not None:
        rec["note"] = str(note)[:500]
    return rec


def record_fingerprint(rec: dict[str, Any]) -> str:
    """对记录的实质内容取指纹；无显式键时用它识别整包重试。"""
    substantive = {
        key: rec[key] for key in ("tray_id", "measured_loss", "plants", "loss_rate", "actual_watered")
        if key in rec
    }
    payload = json.dumps(substantive, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return "fp:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


def resolve_record_key(rec: dict[str, Any]) -> str:
    return rec.get("record_key") or record_fingerprint(rec)


# ---------------------------------------------------------------------------
# 损耗模型（与 src.business.forecast.train 同超参、同目标口径）
# ---------------------------------------------------------------------------

MODEL_HYPERPARAMS = {
    "model": "HistGradientBoostingRegressor",
    "max_iter": 110, "max_leaf_nodes": 11, "min_samples_leaf": 13,
    "learning_rate": 0.09, "l2_regularization": 0.2,
    "target": "loss / plants（样本权重 plants）",
}


def fit_rate_model(history: list[dict[str, Any]], trays: list[dict[str, Any]],
                   model_seed: int = 411129) -> list[float]:
    """用带实测损耗的历史盘拟合每苗损耗率模型，并预测候选盘的损耗率。"""
    if len(history) < 10:
        raise TrialValidationError(f"损耗模型至少需要 10 条带实测损耗的历史盘（当前 {len(history)}）。")
    missing = [t["sample_id"] for t in history if "loss" not in t]
    if missing:
        raise TrialValidationError(f"历史盘缺少实测损耗：{missing[:5]}")
    model = HistGradientBoostingRegressor(
        max_iter=110, max_leaf_nodes=11, min_samples_leaf=13,
        learning_rate=0.09, l2_regularization=0.2, random_state=model_seed,
    )
    weights = np.array([row["plants"] for row in history], dtype=float)
    target = np.array([row["loss"] for row in history], dtype=float) / weights
    model.fit(matrix(history), target, sample_weight=weights)
    predicted = np.clip(model.predict(matrix(trays)), 0.0, 1.0)
    return [float(value) for value in predicted]


def attach_predicted_rates(trays: list[dict[str, Any]],
                           history: list[dict[str, Any]] | None = None,
                           model_seed: int = 411129) -> dict[str, Any]:
    """补齐每个盘的 ``predicted_rate``；全部自带时不训练模型。"""
    provided = [t.get("predicted_rate") is not None for t in trays]
    if all(provided):
        return {"source": "provided_rates", "history_rows": len(history or []),
                "hyperparams": MODEL_HYPERPARAMS}
    if any(provided):
        raise TrialValidationError("同一试验的穴盘必须统一使用模型预计损耗率：不能部分盘自带、部分盘现算。")
    rates = fit_rate_model(history or [], trays, model_seed)
    for tray, rate in zip(trays, rates):
        tray["predicted_rate"] = rate
    return {"source": "histgradientboosting", "history_rows": len(history or []),
            "model_seed": model_seed, "hyperparams": MODEL_HYPERPARAMS}


# ---------------------------------------------------------------------------
# 配对优化：先最多配对，再最小化预计损耗率差之和
# ---------------------------------------------------------------------------

def _match_sorted(sorted_trays: list[dict[str, Any]]) -> tuple[list[tuple[int, int]], int | None, float]:
    """在按预计率排序的盘序列上求字典序最优匹配。

    一维直线上的 L1 最小权完美匹配必为相邻配对；奇数个盘时枚举唯一落单
    盘，其余相邻配对。返回（排序下标对、落单下标或 None、目标值）。
    """
    n = len(sorted_trays)
    rates = [float(t["predicted_rate"]) for t in sorted_trays]
    if n % 2 == 0:
        pairs = [(i, i + 1) for i in range(0, n, 2)]
        cost = sum(abs(rates[a] - rates[b]) for a, b in pairs)
        return pairs, None, cost

    best: tuple[float, int, list[tuple[int, int]]] | None = None
    for leftover in range(n):
        reduced = [i for i in range(n) if i != leftover]
        pairs = [(reduced[j], reduced[j + 1]) for j in range(0, len(reduced), 2)]
        cost = sum(abs(rates[a] - rates[b]) for a, b in pairs)
        # 成本相同取更小的落单下标，保证确定性
        if best is None or cost < best[0] - 1e-12 or (abs(cost - best[0]) <= 1e-12 and leftover < best[1]):
            best = (cost, leftover, pairs)
    assert best is not None
    return best[2], best[1], best[0]


def build_design(trays: list[dict[str, Any]], seed: int = DEFAULT_SEED,
                 model_info: dict[str, Any] | None = None) -> dict[str, Any]:
    """生成冻结的试验设计：分组、最优配对、每对随机补水盘。

    ``trays`` 中每个盘必须已有 ``predicted_rate``。结果是纯 JSON 可序列化
    字典，开试后原样持久化，后续估计只引用其中的 pair_id / tray_id / 组别。
    """
    if not isinstance(seed, int) or isinstance(seed, bool) or not (0 <= seed <= 2**31 - 1):
        raise TrialValidationError("随机种子 seed 必须是 0..2147483647 的整数。")
    if len(trays) > MAX_TRAYS:
        raise TrialValidationError(f"单次试验最多 {MAX_TRAYS} 个穴盘。")

    seen: set[str] = set()
    for tray in trays:
        sid = tray["sample_id"]
        if sid in seen:
            raise TrialValidationError(f"穴盘编号重复：{sid}")
        seen.add(sid)
        if tray.get("predicted_rate") is None:
            raise TrialValidationError(f"盘 {sid} 缺少预计损耗率，无法配对。")

    groups_map: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for tray in trays:
        groups_map.setdefault((tray["batch"], tray["crop"]), []).append(tray)

    rng = random.Random(seed)
    pairs_out: list[dict[str, Any]] = []
    groups_out: list[dict[str, Any]] = []
    unpaired: list[str] = []
    objective_total = 0.0
    pair_seq = 0

    for (batch, crop), members in sorted(groups_map.items(), key=lambda item: item[0]):
        ordered = sorted(members, key=lambda t: (float(t["predicted_rate"]), t["sample_id"]))
        index_of = {t["sample_id"]: i for i, t in enumerate(ordered)}
        pos_pairs, leftover_pos, group_cost = _match_sorted(ordered)
        objective_total += group_cost

        group_pair_ids: list[str] = []
        for pos_a, pos_b in pos_pairs:
            pair_seq += 1
            pair_id = f"TP-{pair_seq:04d}"
            low, high = ordered[pos_a], ordered[pos_b]
            rate_low, rate_high = float(low["predicted_rate"]), float(high["predicted_rate"])
            # 每对独立随机定补水盘；抽签顺序固定为 pair_id 顺序。
            water_position = rng.randrange(2)
            members_sorted = [low, high]
            water_tray = members_sorted[water_position]
            control_tray = members_sorted[1 - water_position]
            pair = {
                "pair_id": pair_id,
                "batch": batch,
                "crop": crop,
                "member_ids": [low["sample_id"], high["sample_id"]],
                "predicted_rates": [round(rate_low, 6), round(rate_high, 6)],
                "predicted_diff": round(abs(rate_low - rate_high), 6),
                "assigned": {WATER: water_tray["sample_id"], CONTROL: control_tray["sample_id"]},
                "random_draw": water_position,
            }
            pairs_out.append(pair)
            group_pair_ids.append(pair_id)

        leftover_id = ordered[leftover_pos]["sample_id"] if leftover_pos is not None else None
        if leftover_id is not None:
            unpaired.append(leftover_id)
        groups_out.append({
            "batch": batch,
            "crop": crop,
            "tray_ids": [t["sample_id"] for t in ordered],
            "tray_count": len(ordered),
            "pair_ids": group_pair_ids,
            "pair_count": len(pos_pairs),
            "unpaired_tray_id": leftover_id,
            "objective_sum": round(group_cost, 6),
        })

    design = {
        "seed": seed,
        "sign_convention": "delta = loss_rate(assigned-control) - loss_rate(assigned-water); positive means watering reduces loss",
        "pairing_rule": "within (batch,crop): maximize pair count first, then minimize sum of |predicted_rate difference|; random water tray per pair with Random(seed)",
        "model_info": model_info or {"source": "unknown"},
        "trays": [dict(t) for t in trays],
        "groups": groups_out,
        "pairs": pairs_out,
        "unpaired_tray_ids": unpaired,
        "tray_count": len(trays),
        "group_count": len(groups_out),
        "pair_count": len(pairs_out),
        "objective_sum": round(objective_total, 6),
    }
    return design


# ---------------------------------------------------------------------------
# 记录幂等归并（纯函数，DB 服务与命令行脚本共用）
# ---------------------------------------------------------------------------

def ingest_records(design: dict[str, Any],
                   evidence: dict[str, dict[str, Any]],
                   seen_keys: set[str],
                   raw_records: Iterable[dict[str, Any]]) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """把一批回传记录归并进 evidence。

    - 显式 ``record_key`` 或内容指纹相同的回传视为重试，跳过且不重复计入；
    - 新记录按盘号部分更新当前证据（实测率 / 实际补水组别）；
    - ``seen_keys`` 会被就地追加本次接受的键，便于调用方跨波次复用；
    - 返回更新后的 evidence 与逐记录结果（含被接受的规范化记录）。
    """
    tray_index = {t["sample_id"]: t for t in design["trays"]}
    evidence = {tid: dict(ev) for tid, ev in evidence.items()}
    seen = seen_keys
    results: list[dict[str, Any]] = []
    applied: list[dict[str, Any]] = []
    accepted = duplicated = 0

    for raw in raw_records:
        rec = normalize_record(raw)
        key = resolve_record_key(rec)
        tray_id = rec["tray_id"]
        if tray_id not in tray_index:
            raise TrialValidationError(
                f"记录盘号 {tray_id} 不在本试验的原配对清单中；迟到记录须按原配对补入。")
        if key in seen:
            duplicated += 1
            results.append({"record_key": key, "tray_id": tray_id, "status": "duplicate"})
            continue

        current = evidence.get(tray_id) or {}
        for field in ("measured_loss", "plants", "loss_rate", "actual_watered", "note"):
            if field in rec:
                current[field] = rec[field]
        current["last_record_key"] = key
        evidence[tray_id] = current
        seen.add(key)
        accepted += 1
        applied.append({**rec, "record_key": key})
        results.append({"record_key": key, "tray_id": tray_id, "status": "accepted"})

    return evidence, {"accepted": accepted, "duplicated": duplicated,
                     "results": results, "applied": applied}


# ---------------------------------------------------------------------------
# 随到随估：原分组证据界 + 实际操作对照 + 缺证据清单
# ---------------------------------------------------------------------------

def _measured_rate(tray: dict[str, Any], ev: dict[str, Any] | None) -> float | None:
    if not ev:
        return None
    if ev.get("loss_rate") is not None:
        rate = float(ev["loss_rate"])
        return min(1.0, max(0.0, rate))
    if ev.get("measured_loss") is not None:
        plants = int(ev.get("plants") or tray["plants"])
        if plants <= 0:
            plants = int(tray["plants"])
        return min(1.0, max(0.0, float(ev["measured_loss"]) / plants))
    return None


def _tray_evidence(tray: dict[str, Any], ev: dict[str, Any] | None, assigned_arm: str) -> dict[str, Any]:
    """计算单个配对盘在「原分组制度」下的率区间与证据状态。"""
    observed_rate = _measured_rate(tray, ev)
    actual_watered = ev.get("actual_watered") if ev else None
    actual_arm = WATER if actual_watered is True else CONTROL if actual_watered is False else None

    base = {
        "tray_id": tray["sample_id"],
        "batch": tray["batch"],
        "crop": tray["crop"],
        "plants": tray["plants"],
        "predicted_rate": round(float(tray["predicted_rate"]), 6),
        "assigned_arm": assigned_arm,
        "actual_arm": actual_arm,
        "measured_loss": ev.get("measured_loss") if ev else None,
        "loss_rate": round(observed_rate, 6) if observed_rate is not None else None,
        "last_record_key": ev.get("last_record_key") if ev else None,
    }

    if observed_rate is None:
        return {**base, "evidence_state": ST_MISSING, "gap_reason": REASON_MISSING,
                "original_rate_point": None, "original_rate_interval": [0.0, 1.0],
                "usable_for_original": False}

    # 没有任何实际补水组别记录时，按「未报告偏差即按原分组执行」处理；
    # 一旦明确记录实际组别且与原分组不一致，该实测只证明另一制度下的结局，
    # 原分组制度的反事实率无证据，用 [0,1] 界住。
    if actual_arm is not None and actual_arm != assigned_arm:
        return {**base, "evidence_state": ST_WRONG_ARM, "gap_reason": REASON_WRONG_ARM,
                "original_rate_point": None, "original_rate_interval": [0.0, 1.0],
                "usable_for_original": False,
                "observed_regime_arm": actual_arm}

    return {**base, "evidence_state": ST_COMPLETE, "gap_reason": None,
            "original_rate_point": round(observed_rate, 6),
            "original_rate_interval": [round(observed_rate, 6), round(observed_rate, 6)],
            "usable_for_original": True}


def _r6(value: float | None) -> float | None:
    if value is None:
        return None
    value = round(float(value), 6)
    return 0.0 if value == 0 else value


def build_report(design: dict[str, Any], evidence: dict[str, dict[str, Any]],
                 generated_at: str | None = None) -> dict[str, Any]:
    """根据冻结设计与当前证据计算估计报告（每次调用都是最新快照）。"""
    arm_of: dict[str, tuple[str, str]] = {}
    for pair in design["pairs"]:
        arm_of[pair["assigned"][WATER]] = (pair["pair_id"], WATER)
        arm_of[pair["assigned"][CONTROL]] = (pair["pair_id"], CONTROL)
    tray_index = {t["sample_id"]: t for t in design["trays"]}

    pair_reports: list[dict[str, Any]] = []
    gaps: list[dict[str, Any]] = []
    complete_pair_deltas: list[float] = []
    imputed_deltas: list[float] = []
    actual_deltas: list[float] = []

    sum_lo = sum_hi = 0.0
    pairs_complete = 0
    wrong_count = missing_count = measured_count = adherent_count = 0

    for pair in design["pairs"]:
        pid = pair["pair_id"]
        water_id = pair["assigned"][WATER]
        control_id = pair["assigned"][CONTROL]
        water_tray, control_tray = tray_index[water_id], tray_index[control_id]
        w_ev = evidence.get(water_id)
        c_ev = evidence.get(control_id)

        w_state = _tray_evidence(water_tray, w_ev, WATER)
        c_state = _tray_evidence(control_tray, c_ev, CONTROL)

        for state in (w_state, c_state):
            if state["loss_rate"] is not None:
                measured_count += 1
            if state["evidence_state"] == ST_COMPLETE:
                adherent_count += 1
            elif state["evidence_state"] == ST_WRONG_ARM:
                wrong_count += 1
                gaps.append({k: state[k] for k in
                             ("tray_id", "batch", "crop", "assigned_arm", "actual_arm",
                              "loss_rate", "evidence_state", "gap_reason", "last_record_key")}
                            | {"pair_id": pid})
            else:
                missing_count += 1
                gaps.append({k: state[k] for k in
                             ("tray_id", "batch", "crop", "assigned_arm", "actual_arm",
                              "loss_rate", "evidence_state", "gap_reason", "last_record_key")}
                            | {"pair_id": pid})

        # 原分组制度下的配对差 delta = r_control(对照制度) - r_water(补水制度)
        c_lo, c_hi = c_state["original_rate_interval"]
        w_lo, w_hi = w_state["original_rate_interval"]
        delta_lo = c_lo - w_hi
        delta_hi = c_hi - w_lo
        sum_lo += delta_lo
        sum_hi += delta_hi

        pair_complete = w_state["usable_for_original"] and c_state["usable_for_original"]
        delta_point = None
        if pair_complete:
            delta_point = c_state["original_rate_point"] - w_state["original_rate_point"]
            complete_pair_deltas.append(delta_point)
            pairs_complete += 1

        # 模型暂估：缺证据的原制度率用模型预计率顶替（仅作随到随估的过渡读数）
        c_imp = c_state["original_rate_point"] if c_state["usable_for_original"] else float(control_tray["predicted_rate"])
        w_imp = w_state["original_rate_point"] if w_state["usable_for_original"] else float(water_tray["predicted_rate"])
        imputed_deltas.append(c_imp - w_imp)

        # 实际操作（按照实记录的实际补水组别）的配对对照。
        # 有明确实际组别记录时以记录为准（含补错组）；没有偏差上报的盘，
        # 按「现场照实记录、未报偏差即按原分组执行」推断实际组别。
        w_rate_obs = w_state["loss_rate"]
        c_rate_obs = c_state["loss_rate"]
        w_actual_use = w_state["actual_arm"] or WATER
        c_actual_use = c_state["actual_arm"] or CONTROL
        if w_rate_obs is not None and c_rate_obs is not None and w_actual_use != c_actual_use:
            watered_rate = w_rate_obs if w_actual_use == WATER else c_rate_obs
            unwatered_rate = c_rate_obs if c_actual_use == CONTROL else w_rate_obs
            actual_deltas.append(unwatered_rate - watered_rate)

        pair_reports.append({
            "pair_id": pid,
            "batch": pair["batch"],
            "crop": pair["crop"],
            "predicted_diff": pair["predicted_diff"],
            "pair_delta_interval": [_r6(delta_lo), _r6(delta_hi)],
            "pair_delta_point": _r6(delta_point),
            "complete": pair_complete,
            "water_tray": w_state,
            "control_tray": c_state,
        })

    k = design["pair_count"]
    mean_lo, mean_hi = sum_lo / k, sum_hi / k
    fully = pairs_complete == k
    point_all = (sum(complete_pair_deltas) / k) if fully else None

    report = {
        "trial_id": design.get("trial_id"),
        "generated_at": generated_at or datetime.now(timezone.utc).replace(tzinfo=None).isoformat(),
        "sign_convention": design["sign_convention"],
        "seed": design["seed"],
        "pair_count": k,
        "tray_count": design["tray_count"],
        "unpaired_tray_ids": design.get("unpaired_tray_ids", []),
        "counts": {
            "paired_trays": 2 * k,
            "measured_trays": measured_count,
            "adherent_complete_trays": adherent_count,
            "wrong_group_trays": wrong_count,
            "missing_measurement_trays": missing_count,
            "complete_pairs": pairs_complete,
            "incomplete_pairs": k - pairs_complete,
            "fully_evidenced": fully,
        },
        # 主结论：全按原分组操作时，平均损耗率差的证据范围
        "original_group_effect": {
            "estimand": "mean over pairs of r(assigned-control under no-water) - r(assigned-water under water)",
            "point": _r6(point_all),
            "range": [_r6(mean_lo), _r6(mean_hi)],
            "range_sum": [_r6(sum_lo), _r6(sum_hi)],
            "complete_pair_point": _r6(sum(complete_pair_deltas) / len(complete_pair_deltas)) if complete_pair_deltas else None,
            "model_imputed_point": _r6(sum(imputed_deltas) / k),
            "bounds_basis": "unknown original-regime rates bounded to [0,1]; wrong-group measurements do not evidence the assigned regime",
            "fully_evidenced": fully,
        },
        # 照实记录的实际操作对照（as-treated，按实际补水组别；未报偏差按原分组推断）
        "actual_group_effect": {
            "estimand": "mean paired difference by actual watering arm (recorded deviations used as-is; unreported deviations assumed adherent)",
            "point": _r6(sum(actual_deltas) / len(actual_deltas)) if actual_deltas else None,
            "complete_pairs": len(actual_deltas),
        },
        "pairs": pair_reports,
        "evidence_gaps": gaps,
        "gap_tray_ids": [g["tray_id"] for g in gaps],
    }
    return report


# ---------------------------------------------------------------------------
# 导出
# ---------------------------------------------------------------------------

PAIR_CSV_COLUMNS = [
    "pair_id", "batch", "crop", "predicted_diff", "role", "tray_id", "plants",
    "predicted_rate", "assigned_arm", "actual_arm", "measured_loss", "loss_rate",
    "evidence_state", "gap_reason", "original_rate_point", "original_rate_lo",
    "original_rate_hi", "pair_delta_lo", "pair_delta_hi", "pair_delta_point", "pair_complete",
]


def render_pairs_csv(design: dict[str, Any], report: dict[str, Any]) -> str:
    """长表导出：每盘一行，附带所属对的区间与证据状态。"""
    import csv
    import io

    from src.utils.csv_data import spreadsheet_safe

    target = io.StringIO(newline="")
    writer = csv.DictWriter(target, PAIR_CSV_COLUMNS)
    writer.writeheader()

    def cell(value: Any) -> Any:
        return spreadsheet_safe(value) if isinstance(value, str) else value

    for pair_report in report["pairs"]:
        pid = pair_report["pair_id"]
        for role_key, role in (("control_tray", CONTROL), ("water_tray", WATER)):
            state = pair_report[role_key]
            interval = state["original_rate_interval"]
            row = {
                "pair_id": pid,
                "batch": pair_report["batch"],
                "crop": pair_report["crop"],
                "predicted_diff": pair_report["predicted_diff"],
                "role": role,
                "tray_id": state["tray_id"],
                "plants": state["plants"],
                "predicted_rate": state["predicted_rate"],
                "assigned_arm": state["assigned_arm"],
                "actual_arm": state["actual_arm"] or "",
                "measured_loss": state["measured_loss"] if state["measured_loss"] is not None else "",
                "loss_rate": state["loss_rate"] if state["loss_rate"] is not None else "",
                "evidence_state": state["evidence_state"],
                "gap_reason": state["gap_reason"] or "",
                "original_rate_point": state["original_rate_point"] if state["original_rate_point"] is not None else "",
                "original_rate_lo": interval[0],
                "original_rate_hi": interval[1],
                "pair_delta_lo": pair_report["pair_delta_interval"][0],
                "pair_delta_hi": pair_report["pair_delta_interval"][1],
                "pair_delta_point": pair_report["pair_delta_point"] if pair_report["pair_delta_point"] is not None else "",
                "pair_complete": "true" if pair_report["complete"] else "false",
            }
            writer.writerow({key: cell(value) for key, value in row.items()})
    return target.getvalue()
