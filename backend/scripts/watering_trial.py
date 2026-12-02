"""补水配对试验：端到端场景脚本（不依赖数据库 / Redis / 容器）。

完整演练工单口径：

1. 复用种子演示的 340 条历史损耗盘训练既有 HistGradientBoosting 损耗模型；
2. 生成同播种批、同苗种下的试验穴盘（含一个奇数组，留出落单盘）；
3. 字典序配对（先最多配、再最小预计率差之和），固定种子随机定补水盘；
4. 模拟三波回传：
   - 第一波：部分实测 + 2 对补错组的实际组别照实记录；
   - 第二波：整包重试第一波（验证幂等，不重复计入）；
   - 第三波：迟到实测按原配对补入，仍留 2 个盘未回；
5. 每波用 ``build_report`` 随到随估，写出 JSON 报告与配对 CSV；
6. 用模拟中保留的「原分组潜在结局」校验证据区间必然覆盖真实原分组差，
   并用暴力枚举校验每一组配对都是字典序最优。

用法（在 backend/ 目录下）：

    python -m scripts.watering_trial demo --out ../trial_output
    python -m scripts.watering_trial verify
"""

from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path
from random import Random

# 允许直接 `python scripts/watering_trial.py` 运行
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "scripts"

from src.business.demo import CROPS, demo_rows  # noqa: E402
from src.business.trial import (  # noqa: E402
    CONTROL,
    WATER,
    DEFAULT_SEED,
    build_design,
    build_report,
    fit_rate_model,
    ingest_records,
    render_pairs_csv,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO_ROOT / "trial_output"

GROUPS = 6           # 播种批数
TRAYS_PER_CELL = 4   # 每个 (批, 苗种) 单元格 4 盘 -> 2 对
ODD_CELL = ("W-01", "鼠尾草")  # 该单元格多加 1 盘 -> 奇数，落单 1 盘
MISROUTE_PAIRS = 2
NEVER_MEASURED = 2
WAVE1_FRACTION = 0.55


def base_loss_rate(depth: float, moisture: float, root: float, minutes: float) -> float:
    """与 src.business.demo 相同的数据生成口径（试验盘的真实基线损耗率）。"""
    return min(
        0.37,
        0.012
        + 0.14 * (moisture > 77 and root < 0.43)
        + 0.055 * (depth < 35)
        + 0.04 * (minutes > 65)
        + 0.045 * (root < 0.32)
        + 0.05 * (moisture < 35 and root < 0.55),
    )


def generate_trial_trays(seed: int) -> list[dict]:
    rng = Random(seed + 101)
    trays = []
    seq = 0
    for gi in range(1, GROUPS + 1):
        batch = f"W-{gi:02d}"
        for crop in CROPS:
            count = TRAYS_PER_CELL + (1 if (batch, crop) == ODD_CELL else 0)
            for _ in range(count):
                seq += 1
                plants = rng.choice((32, 48, 64, 72, 96))
                depth = rng.uniform(22, 72)
                moisture = rng.uniform(22, 96)
                root = rng.uniform(0.15, 0.9)
                minutes = rng.uniform(10, 100)
                trays.append(dict(
                    sample_id=f"WT-{seq:03d}", batch=batch, crop=crop, plants=plants,
                    depth=round(depth, 2), moisture=round(moisture, 2),
                    root=round(root, 3), minutes=round(minutes, 1),
                ))
    return trays


def realize_outcomes(trays: list[dict], design: dict, seed: int):
    """生成每盘两种制度下的潜在实测损耗，并按实际操作（含补错组）取观测。

    返回 tray_id -> dict(rate0, rate1, loss0, loss1, assigned_arm, actual_arm,
    observed_loss, original_realized_loss)。
    """
    rng = Random(seed + 777)
    effect = 0.055  # 补水的真实平均降损幅度（率）
    outcome: dict[str, dict] = {}
    arm_of = {tid: arm for p in design["pairs"] for arm, tid in p["assigned"].items()}
    pair_of = {tid: p["pair_id"] for p in design["pairs"] for tid in p["assigned"].values()}
    pair_ids = [p["pair_id"] for p in design["pairs"]]
    misroute_set = set(pair_ids[:MISROUTE_PAIRS])  # 确定性选前两对演练补错组
    tray_by_id = {t["sample_id"]: t for t in trays}

    # 只对入对盘模拟潜在结局；奇数组落单盘不参与配对估计。
    for sid, assigned in arm_of.items():
        tray = tray_by_id[sid]
        rate0 = base_loss_rate(tray["depth"], tray["moisture"], tray["root"], tray["minutes"])
        rate1 = max(0.0, rate0 - effect)
        loss0 = sum(rng.random() < rate0 for _ in range(tray["plants"]))
        loss1 = sum(rng.random() < rate1 for _ in range(tray["plants"]))
        assigned = arm_of[sid]
        actual = assigned
        if pair_of[sid] in misroute_set:
            # 补错组：补水加到了另一组的盘上，本盘实际执行与原分组相反
            actual = CONTROL if assigned == WATER else WATER
        observed_loss = loss1 if actual == WATER else loss0
        original_realized_loss = loss1 if assigned == WATER else loss0
        outcome[sid] = {
            "rate0": rate0, "rate1": rate1, "loss0": loss0, "loss1": loss1,
            "assigned_arm": assigned, "actual_arm": actual,
            "misrouted": pair_of[sid] in misroute_set,
            "observed_loss": observed_loss,
            "original_realized_loss": original_realized_loss,
            "pair_id": pair_of[sid],
        }
    return outcome, misroute_set


def brute_force_optimal_cost(group_trays: list[dict]) -> float:
    """暴力枚举某组内所有最大基数配对的最小成本（自检用）。"""
    n = len(group_trays)
    rates = [float(t["predicted_rate"]) for t in group_trays]

    def perfect_cost(idxs: tuple[int, ...]) -> float:
        if not idxs:
            return 0.0
        a = idxs[0]
        best = float("inf")
        for j in range(1, len(idxs)):
            b = idxs[j]
            rest = tuple(idxs[1:j]) + tuple(idxs[j + 1:])
            best = min(best, abs(rates[a] - rates[b]) + perfect_cost(rest))
        return best

    if n % 2 == 0:
        return perfect_cost(tuple(range(n)))
    best = float("inf")
    for leftover in range(n):
        rest = tuple(i for i in range(n) if i != leftover)
        best = min(best, perfect_cost(rest))
    return round(best, 6)


def verify_design_optimality(design: dict, trays: list[dict]) -> list[str]:
    errors = []
    index = {t["sample_id"]: t for t in trays}
    for group in design["groups"]:
        members = [index[sid] for sid in group["tray_ids"]]
        expected = brute_force_optimal_cost(members)
        if abs(expected - group["objective_sum"]) > 1e-6:
            errors.append(f"组 {group['batch']}/{group['crop']} 配对成本 {group['objective_sum']} "
                          f"不等于暴力最优 {expected}")
        if group["pair_count"] != len(members) // 2:
            errors.append(f"组 {group['batch']}/{group['crop']} 配对数不是最大基数")
    # 每对恰好一补水一对照；同组同批
    for pair in design["pairs"]:
        arms = sorted(pair["assigned"].values())
        if len(set(pair["assigned"].values())) != 2:
            errors.append(f"对 {pair['pair_id']} 两个盘被分到同一组")
        for tid in pair["member_ids"]:
            t = index[tid]
            if (t["batch"], t["crop"]) != (pair["batch"], pair["crop"]):
                errors.append(f"对 {pair['pair_id']} 跨批/跨苗种配对：{tid}")
    return errors


def _write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def run_demo(out: Path, seed: int = DEFAULT_SEED) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    rng = Random(seed + 202)

    # 1) 历史模型
    history = [r for r in demo_rows() if r.get("loss") is not None]
    trays = generate_trial_trays(seed)
    rates = fit_rate_model(history, trays, model_seed=411129)
    for tray, rate in zip(trays, rates):
        tray["predicted_rate"] = round(rate, 6)

    # 2) 冻结设计（同时验证同种子可复现）
    model_info = {"source": "script-histgradientboosting", "history_rows": len(history),
                  "note": "与 src.business.forecast.train 同超参"}
    design = build_design(trays, seed=seed, model_info=model_info)
    design_again = build_design([dict(t) for t in trays], seed=seed, model_info=model_info)
    assert json.dumps(design_again["pairs"], ensure_ascii=False, sort_keys=True) == \
        json.dumps(design["pairs"], ensure_ascii=False, sort_keys=True), "同种子配对/抽签不可复现"

    errors = verify_design_optimality(design, trays)
    if errors:
        for e in errors:
            print("OPTIMALITY FAIL:", e, file=sys.stderr)
        raise SystemExit(1)

    # 3) 潜在结局与实际操作
    outcome, misroute_pairs = realize_outcomes(trays, design, seed)

    # 4) 波次编排
    all_ids = [t["sample_id"] for t in trays if t["sample_id"] in {
        tid for p in design["pairs"] for tid in p["assigned"].values()}]
    wave1_ids = sorted(rng.sample(all_ids, k=int(len(all_ids) * WAVE1_FRACTION)))
    remaining = [sid for sid in all_ids if sid not in wave1_ids]
    rng.shuffle(remaining)
    never_ids = sorted(remaining[:NEVER_MEASURED])
    late_ids = [sid for sid in remaining if sid not in never_ids]

    evidence: dict[str, dict] = {}
    seen: set[str] = set()
    wave_snapshots = {}

    def post(wave_name: str, records: list[dict], generated_at: str) -> dict:
        nonlocal evidence, seen
        evidence, stats = ingest_records(design, evidence, seen, records)
        report = build_report(design, evidence, generated_at=generated_at)
        wave_snapshots[wave_name] = {"stats": stats, "report": report}
        _write_json(out / f"report_{wave_name}.json", report)
        (out / f"pairs_{wave_name}.csv").write_text(
            "\ufeff" + render_pairs_csv(design, report), encoding="utf-8")
        return stats

    # 第一波：实测记录（键含波次）
    wave1_records = [
        {"record_key": f"M-{sid}-w1", "tray_id": sid, "loss": outcome[sid]["observed_loss"]}
        for sid in wave1_ids
    ]
    # 补错组照实记：对被错配两对的全部 4 个盘，上报实际补水组别
    route_records = [
        {"record_key": f"R-{sid}-route", "tray_id": sid,
         "actual_watered": outcome[sid]["actual_arm"] == WATER,
         "note": "现场补错组，照实登记"}
        for sid in all_ids if outcome[sid]["misrouted"]
    ]
    stats1 = post("wave1", wave1_records + route_records, "2026-12-01T07:40:00")

    # 第二波：整包重试第一波所有传输（模拟网关重试 / 客户端重传）
    retry_records = [dict(r) for r in wave1_records + route_records]
    evidence_before_retry = json.dumps(evidence, ensure_ascii=False, sort_keys=True)
    stats2 = post("wave2_retry", retry_records, "2026-12-01T07:41:00")
    evidence_after_retry = json.dumps(evidence, ensure_ascii=False, sort_keys=True)
    if stats2["accepted"] != 0 or stats2["duplicated"] != len(retry_records):
        print("RETRY DEDUP FAIL:", stats2["accepted"], stats2["duplicated"], len(retry_records), file=sys.stderr)
        raise SystemExit(1)
    if evidence_before_retry != evidence_after_retry:
        print("RETRY CHANGED EVIDENCE", file=sys.stderr)
        raise SystemExit(1)

    # 第三波：迟到实测按原配对补入（不再发组别，默认按原分组执行的盘不报错）
    wave3_records = [
        {"record_key": f"M-{sid}-late", "tray_id": sid, "loss": outcome[sid]["observed_loss"]}
        for sid in late_ids
    ]
    stats3 = post("wave3_late", wave3_records, "2026-12-01T09:15:00")

    final_report = wave_snapshots["wave3_late"]["report"]

    # 5) 界有效性自检：用隐藏的「原分组潜在实测结局」计算真实原分组平均差
    plants_of = {t["sample_id"]: t["plants"] for t in trays}
    true_deltas = []
    for pair in design["pairs"]:
        cid = pair["assigned"][CONTROL]
        wid = pair["assigned"][WATER]
        c_rate = outcome[cid]["original_realized_loss"] / plants_of[cid]
        w_rate = outcome[wid]["original_realized_loss"] / plants_of[wid]
        true_deltas.append(c_rate - w_rate)
    true_mean = sum(true_deltas) / len(true_deltas)
    lo, hi = final_report["original_group_effect"]["range"]
    eps = 1e-6
    if not (lo - eps <= true_mean <= hi + eps):
        print(f"BOUNDS INVALID: true={true_mean:.6f} range=[{lo},{hi}]", file=sys.stderr)
        raise SystemExit(1)

    expected_gaps = set(never_ids) | {
        sid for sid in all_ids if outcome[sid]["misrouted"]}
    actual_gaps = set(final_report["gap_tray_ids"])
    if actual_gaps != expected_gaps:
        print(f"GAP MISMATCH: expected={sorted(expected_gaps)} actual={sorted(actual_gaps)}", file=sys.stderr)
        raise SystemExit(1)
    if final_report["original_group_effect"]["range"][0] == final_report["original_group_effect"]["range"][1]:
        print("FINAL RANGE SHOULD BE NON-DEGENERATE (missing/misroute remain)", file=sys.stderr)
        raise SystemExit(1)

    # 6) 落盘设计与状态、汇总
    _write_json(out / "trial_design.json", design)
    _write_json(out / "trial_state.json", {
        "seed": seed, "evidence": evidence, "seen_keys": sorted(seen),
        "wave1": {"measurement_trays": wave1_ids, "route_records": route_records},
        "wave3_late_trays": late_ids, "never_measured": never_ids,
        "misroute_pair_ids": sorted(misroute_pairs),
        "true_original_effect_mean": round(true_mean, 6),
    })
    (out / "pairs_final.csv").write_text(
        "\ufeff" + render_pairs_csv(design, final_report), encoding="utf-8")

    summary = {
        "out": str(out),
        "pairs": design["pair_count"],
        "trays": design["tray_count"],
        "unpaired": design["unpaired_tray_ids"],
        "pairing_objective_sum": design["objective_sum"],
        "history_rows_for_model": len(history),
        "wave1_accepted": stats1["accepted"],
        "wave1_duplicated": stats1["duplicated"],
        "retry_accepted": stats2["accepted"],
        "retry_duplicated": stats2["duplicated"],
        "wave3_accepted": stats3["accepted"],
        "never_measured": never_ids,
        "misroute_pairs": sorted(misroute_pairs),
        "final_counts": final_report["counts"],
        "original_group_range": final_report["original_group_effect"]["range"],
        "original_group_complete_pair_point": final_report["original_group_effect"]["complete_pair_point"],
        "original_group_model_imputed_point": final_report["original_group_effect"]["model_imputed_point"],
        "actual_group_point": final_report["actual_group_effect"]["point"],
        "true_original_realized_effect_mean": round(true_mean, 6),
        "gap_tray_ids": final_report["gap_tray_ids"],
        "all_self_checks_passed": True,
    }
    _write_json(out / "summary.json", summary)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\n场景产物已写入 {out}")
    print("自检通过：配对暴力最优 / 同种子复现 / 重试幂等 / 证据界覆盖真实原分组差 / 缺口清单精确。")
    return summary


def verify_only() -> None:
    """轻量自检：配对最优性 + 界的手算样例。"""
    from src.business.trial import build_design

    trays = [dict(sample_id=f"T{i}", batch="B", crop="C", plants=100, depth=40.0,
                  moisture=60.0, root=0.5, minutes=30.0, predicted_rate=r)
             for i, r in enumerate((0.1, 0.9, 0.2, 0.8))]
    design = build_design(trays, seed=7)
    errs = verify_design_optimality(design, trays)
    if errs:
        print("\n".join(errs), file=sys.stderr)
        raise SystemExit(1)
    report = build_report(design, {})
    assert report["original_group_effect"]["range"] == [-1.0, 1.0]
    print("verify ok：配对最优性与空证据区间 [-1, 1] 正常。")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="补水配对试验端到端场景")
    sub = parser.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo", help="生成并演练完整场景，写出报告与 CSV")
    demo.add_argument("--out", type=Path, default=DEFAULT_OUT)
    demo.add_argument("--seed", type=int, default=DEFAULT_SEED)
    sub.add_parser("verify", help="仅运行配对与区间自检")
    args = parser.parse_args(argv)
    if args.command == "verify":
        verify_only()
        return 0
    run_demo(args.out, args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
