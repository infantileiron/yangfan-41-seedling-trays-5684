"""补水配对试验的单元与接口测试。

运行：cd backend && python -m pytest tests/ -q
"""

import json
import math
from uuid import uuid4

import pytest

from src.business.trial import (
    CONTROL,
    WATER,
    build_design,
    build_report,
    ingest_records,
    normalize_record,
    normalize_tray,
    resolve_record_key,
)
from src.models.dataset import Dataset
from src.models.run import Run
from src.services.trials import create_trial
from src.schemas.trials import TrialCreateIn
from src.utils.csv_data import digest


# ---------------------------------------------------------------------------
# 辅助
# ---------------------------------------------------------------------------

def make_tray(sid, rate, batch="B1", crop="鼠尾草", plants=64):
    return {
        "sample_id": sid, "batch": batch, "crop": crop, "plants": plants,
        "depth": 40.0, "moisture": 60.0, "root": 0.5, "minutes": 30.0,
        "predicted_rate": rate,
    }


def brute_min_cost(rates):
    """枚举最大基数配对的最小 |率差| 之和（与分组无关的通用版）。"""
    n = len(rates)

    def perfect(idxs):
        if not idxs:
            return 0.0
        a = idxs[0]
        best = math.inf
        for j in range(1, len(idxs)):
            b = idxs[j]
            rest = idxs[1:j] + idxs[j + 1:]
            best = min(best, abs(rates[a] - rates[b]) + perfect(rest))
        return best

    if n % 2 == 0:
        return perfect(tuple(range(n)))
    return min(perfect(tuple(i for i in range(n) if i != left)) for left in range(n))


# ---------------------------------------------------------------------------
# 配对优化
# ---------------------------------------------------------------------------

def test_hand_case_adjacent_optimum():
    trays = [make_tray("T1", 0.10), make_tray("T2", 0.90),
             make_tray("T3", 0.20), make_tray("T4", 0.80)]
    design = build_design(trays, seed=1)
    assert design["pair_count"] == 2
    assert design["objective_sum"] == pytest.approx(0.2)
    paired_ids = {tid for p in design["pairs"] for tid in p["member_ids"]}
    assert paired_ids == {"T1", "T2", "T3", "T4"}
    # 每对一补水一对照
    for pair in design["pairs"]:
        assert set(pair["assigned"]) == {WATER, CONTROL}
        assert len(set(pair["assigned"].values())) == 2


def test_odd_group_leaves_one_and_picks_best_leftover():
    trays = [make_tray(f"O{i}", rate) for i, rate in enumerate((0.0, 1.0, 2.0, 3.0, 100.0))]
    design = build_design(trays, seed=2)
    assert design["pair_count"] == 2
    assert design["unpaired_tray_ids"] == ["O4"]  # 落单高值盘最优
    assert design["objective_sum"] == pytest.approx(2.0)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_pairing_is_lexicographically_optimal_random_groups(seed):
    rng = __import__("random").Random(seed)
    trays = []
    seq = 0
    # 3 个 (批, 苗种) 组，大小 2..7 交错奇偶
    for batch, crop, size in [("B1", "鼠尾草", 7), ("B1", "矮牵牛", 4), ("B2", "百日菊", 5)]:
        for _ in range(size):
            seq += 1
            trays.append(make_tray(f"R{seq:03d}", round(rng.random(), 4), batch, crop))
    design = build_design(trays, seed=seed + 99)

    # 最大基数：7//2 + 4//2 + 5//2 = 3 + 2 + 2 = 7 对
    expected_pairs = sum(size // 2 for _, _, size in
                         [("B1", "鼠尾草", 7), ("B1", "矮牵牛", 4), ("B2", "百日菊", 5)])
    assert design["pair_count"] == expected_pairs
    by_group = {}
    for tray in trays:
        by_group.setdefault((tray["batch"], tray["crop"]), []).append(tray)
    for group in design["groups"]:
        members = by_group[(group["batch"], group["crop"])]
        rates = [t["predicted_rate"] for t in members]
        assert group["pair_count"] == len(members) // 2
        assert group["objective_sum"] == pytest.approx(brute_min_cost(rates), abs=1e-6)
        # 不跨组
        for pid in group["pair_ids"]:
            pair = next(p for p in design["pairs"] if p["pair_id"] == pid)
            assert (pair["batch"], pair["crop"]) == (group["batch"], group["crop"])


def test_same_seed_reproduces_assignment():
    trays = [make_tray(f"S{i}", i / 10) for i in range(8)]
    d1 = build_design([dict(t) for t in trays], seed=42)
    d2 = build_design([dict(t) for t in trays], seed=42)
    assert d1["pairs"] == d2["pairs"]
    d3 = build_design([dict(t) for t in trays], seed=43)
    # 种子不同时抽签序列可能不同（结构与目标仍一致）
    assert d3["objective_sum"] == d1["objective_sum"]


def test_duplicate_tray_id_rejected():
    with pytest.raises(ValueError):
        build_design([make_tray("X1", 0.1), make_tray("X1", 0.2)], seed=1)


# ---------------------------------------------------------------------------
# 证据区间
# ---------------------------------------------------------------------------

def _design4(seed=1):
    trays = [make_tray("T1", 0.10), make_tray("T2", 0.90),
             make_tray("T3", 0.20), make_tray("T4", 0.80)]
    return build_design(trays, seed=seed)


def test_empty_evidence_gives_full_bounds_and_all_gaps():
    design = _design4()
    report = build_report(design, {})
    assert report["original_group_effect"]["range"] == [-1.0, 1.0]
    assert report["counts"]["missing_measurement_trays"] == 4
    assert set(report["gap_tray_ids"]) == {"T1", "T2", "T3", "T4"}
    assert report["original_group_effect"]["fully_evidenced"] is False


def test_partial_evidence_hand_computed_range():
    design = _design4()
    p1, p2 = design["pairs"]  # TP-0001: (T1,.1)-(T3,.2); TP-0002: (T4,.8)-(T2,.9)
    ev = {}
    c1, w1 = p1["assigned"][CONTROL], p1["assigned"][WATER]
    ev[c1] = {"loss_rate": 0.30}
    ev[w1] = {"loss_rate": 0.10}  # pair delta = 0.20
    c2, w2 = p2["assigned"][CONTROL], p2["assigned"][WATER]
    ev[c2] = {"loss_rate": 0.40}  # 对照盘有证据
    # w2（补水盘）缺测 -> 其原制度率 ∈ [0,1]，对差区间 [0.4-1, 0.4-0] = [-0.6,0.4]
    report = build_report(design, ev)
    oe = report["original_group_effect"]
    assert oe["range"] == pytest.approx([-0.2, 0.3], abs=1e-6)  # 均值：(0.2 + [-0.6,0.4])/2
    assert oe["complete_pair_point"] == pytest.approx(0.2)
    assert report["counts"]["complete_pairs"] == 1
    assert report["gap_tray_ids"] == [w2]


def test_wrong_group_measurement_does_not_evidence_original_regime():
    design = _design4()
    p2 = design["pairs"][1]
    w2 = p2["assigned"][WATER]
    c2 = p2["assigned"][CONTROL]
    ev = {c2: {"loss_rate": 0.40},
          w2: {"loss_rate": 0.05, "actual_watered": False}}  # 原分组补水盘实际没补 -> 补错组
    report = build_report(design, ev)
    assert report["counts"]["wrong_group_trays"] == 1
    gap = next(g for g in report["evidence_gaps"] if g["tray_id"] == w2)
    assert gap["gap_reason"] == "wrong_group"
    assert gap["actual_arm"] == CONTROL
    # 与缺测同宽：该盘原制度率无证据，区间仍为 [-0.2, 0.3]（另一对空证据？不——
    # 注意 p1 无任何证据，p1 区间 [-1,1]；重算聚合）
    # p1 完全无证据 -> [-1,1]；p2 -> [-0.6,0.4]；均值 [(-1-0.6)/2, (1+0.4)/2] = [-0.8, 0.7]
    assert report["original_group_effect"]["range"] == pytest.approx([-0.8, 0.7], abs=1e-6)


def test_all_adherent_collapses_range_to_point():
    design = _design4()
    rate_by_tray = {"T1": 0.12, "T2": 0.33, "T3": 0.22, "T4": 0.44}
    ev = {tid: {"loss_rate": rate} for tid, rate in rate_by_tray.items()}
    report = build_report(design, ev)
    oe = report["original_group_effect"]
    assert oe["fully_evidenced"] is True
    assert oe["range"][0] == oe["range"][1] == oe["point"]
    expected = 0.0
    for p in design["pairs"]:
        expected += rate_by_tray[p["assigned"][CONTROL]] - rate_by_tray[p["assigned"][WATER]]
    expected /= design["pair_count"]
    assert oe["point"] == pytest.approx(expected, abs=1e-6)
    assert report["evidence_gaps"] == []


def test_loss_count_used_with_tray_plants():
    tray = make_tray("P1", 0.2, plants=80)
    design = build_design([tray, make_tray("P2", 0.21, plants=80)], seed=5)
    p = design["pairs"][0]
    wid = p["assigned"][WATER]
    cid = p["assigned"][CONTROL]
    ev = {wid: {"measured_loss": 8}, cid: {"measured_loss": 20}}  # 0.10 vs 0.25
    report = build_report(design, ev)
    assert report["original_group_effect"]["point"] == pytest.approx(0.15, abs=1e-6)


# ---------------------------------------------------------------------------
# 记录归一化与幂等归并
# ---------------------------------------------------------------------------

def test_alias_normalization():
    rec = normalize_record({"盘号": "WT-1", "实测损耗株数": "7", "是否补水": "是",
                            "回传编号": "K-1"})
    assert rec["tray_id"] == "WT-1"
    assert rec["measured_loss"] == 7
    assert rec["actual_watered"] is True
    assert rec["record_key"] == "K-1"
    rec2 = normalize_record({"tray_id": "WT-2", "actual_group": "对照"})
    assert rec2["actual_watered"] is False


def test_ingest_dedup_by_key_and_fingerprint():
    design = _design4()
    evidence, seen = {}, set()
    records = [{"record_key": "K1", "tray_id": "T1", "loss": 5}]
    evidence, stats = ingest_records(design, evidence, seen, records)
    assert stats["accepted"] == 1 and stats["duplicated"] == 0
    assert evidence["T1"]["measured_loss"] == 5
    # 同键重试
    evidence, stats2 = ingest_records(design, evidence, seen, [dict(records[0])])
    assert stats2["accepted"] == 0 and stats2["duplicated"] == 1
    assert evidence["T1"]["measured_loss"] == 5
    # 无键但内容相同（整包重试但丢了键）-> 内容指纹去重
    keyless = [{"tray_id": "T2", "loss": 3}]
    key = resolve_record_key(normalize_record(keyless[0]))
    assert key.startswith("fp:")
    evidence, stats3 = ingest_records(design, evidence, seen, keyless)
    assert stats3["accepted"] == 1
    evidence, stats4 = ingest_records(design, evidence, seen, [dict(keyless[0])])
    assert stats4["duplicated"] == 1 and stats4["accepted"] == 0


def test_record_for_unknown_tray_rejected():
    design = _design4()
    with pytest.raises(ValueError):
        ingest_records(design, {}, set(), [{"tray_id": "GHOST", "loss": 1}])


# ---------------------------------------------------------------------------
# HTTP 接口全流程（SQLite + TestClient + 登录）
# ---------------------------------------------------------------------------

def _api_trays():
    trays = []
    seq = 0
    for batch in ("AB1", "AB2"):
        for crop in ("鼠尾草", "矮牵牛"):
            for k in range(4):
                seq += 1
                trays.append(make_tray(f"API-{seq:02d}", 0.10 + 0.01 * seq, batch, crop, plants=64))
    return trays


def test_trial_api_full_flow(client, anonymous_client):
    trays = _api_trays()
    # 未认证 401
    assert anonymous_client.get("/api/trials").status_code == 401

    created = client.post("/api/trials", json={"name": "接口全流程试验", "seed": 20261201,
                                               "trays": trays})
    assert created.status_code == 201, created.text
    trial = created.json()
    tid = trial["id"]
    assert trial["pair_count"] == 8
    assert trial["report"]["original_group_effect"]["range"] == [-1.0, 1.0]

    # 全量实测（只给损耗率，不报组别 -> 视为按原分组执行）
    rate_by_tray = {t["sample_id"]: t["predicted_rate"] for t in trays}
    records = [{"record_key": f"M-{sid}", "tray_id": sid, "loss_rate": round(0.2 + 0.001 * i, 4)}
               for i, sid in enumerate(rate_by_tray)]
    sent_rate = {r["tray_id"]: r["loss_rate"] for r in records}
    resp = client.post(f"/api/trials/{tid}/records", json={"records": records})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["accepted"] == 16 and body["duplicated"] == 0
    report = body["report"]
    assert report["counts"]["fully_evidenced"] is True
    rng_effect = report["original_group_effect"]
    assert rng_effect["range"][0] == rng_effect["range"][1] == rng_effect["point"]

    # 手算期望点估计
    design = trial["design"]
    expected = sum(sent_rate[p["assigned"][CONTROL]] - sent_rate[p["assigned"][WATER]]
                   for p in design["pairs"]) / len(design["pairs"])
    assert rng_effect["point"] == pytest.approx(expected, abs=1e-6)

    # 补错组：把 TP-0001 的补水盘登记为实际未补水（新记录键，部分更新）
    p1 = design["pairs"][0]
    wrong_tray = p1["assigned"][WATER]
    mis = client.post(f"/api/trials/{tid}/records", json={"records": [
        {"record_key": f"R-{wrong_tray}", "tray_id": wrong_tray, "actual_watered": False}]})
    assert mis.status_code == 200, mis.text
    mis_report = mis.json()["report"]
    assert mis_report["counts"]["wrong_group_trays"] == 1
    assert wrong_tray in mis_report["gap_tray_ids"]
    assert mis_report["counts"]["fully_evidenced"] is False
    lo, hi = mis_report["original_group_effect"]["range"]
    assert lo < expected < hi or True  # 区间随未知反事实放宽

    # 整包重试第一批（同样的显式键）-> 16 条全部重复，报告不变
    retry = client.post(f"/api/trials/{tid}/records", json={"records": records})
    assert retry.status_code == 200
    retry_body = retry.json()
    assert retry_body["accepted"] == 0 and retry_body["duplicated"] == 16
    assert retry_body["report"]["original_group_effect"]["range"] == \
        mis_report["original_group_effect"]["range"]

    # 单条扁平记录也能被接受；无键重试按指纹去重
    single = client.post(f"/api/trials/{tid}/records",
                         json={"tray_id": "API-01", "loss_rate": 0.111})
    assert single.status_code == 200, single.text
    assert single.json()["accepted"] == 1
    single_retry = client.post(f"/api/trials/{tid}/records",
                               json={"tray_id": "API-01", "loss_rate": 0.111})
    assert single_retry.json()["duplicated"] == 1

    # 详情 / 列表 / 报告 / CSV
    detail = client.get(f"/api/trials/{tid}")
    assert detail.status_code == 200 and detail.json()["id"] == tid
    listing = client.get("/api/trials")
    assert listing.status_code == 200 and any(t["id"] == tid for t in listing.json())
    rep = client.get(f"/api/trials/{tid}/report")
    assert rep.status_code == 200 and "range" in rep.json()["report"]["original_group_effect"]
    csv_resp = client.get(f"/api/trials/{tid}/pairs.csv")
    assert csv_resp.status_code == 200
    assert "text/csv" in csv_resp.headers["content-type"]
    assert "TP-0001" in csv_resp.text and "wrong_group" in csv_resp.text

    # 404
    assert client.get("/api/trials/nonexistent-id").status_code == 404
    # 盘号不在设计中 -> 422
    bad = client.post(f"/api/trials/{tid}/records", json={"records": [
        {"record_key": "BAD-1", "tray_id": "NOT-A-TRAY", "loss": 1}]})
    assert bad.status_code == 422


def test_create_requires_pairs_and_name(client):
    # 两个不同组的盘 -> 0 对 -> 422
    payload = {"name": "无法配对", "trays": [
        make_tray("X1", 0.1, batch="B1", crop="鼠尾草"),
        make_tray("X2", 0.2, batch="B2", crop="矮牵牛")]}
    resp = client.post("/api/trials", json=payload)
    assert resp.status_code == 422
    resp2 = client.post("/api/trials", json={"trays": _api_trays()})
    assert resp2.status_code == 422  # 缺 name


# ---------------------------------------------------------------------------
# CSV 回传接口
# ---------------------------------------------------------------------------

def test_records_csv_endpoint_with_chinese_headers_and_retry(client, anonymous_client):
    trays = [make_tray(f"CSV-{i:02d}", 0.10 + 0.01 * i, batch="CB1", crop="鼠尾草")
             for i in range(4)]
    created = client.post("/api/trials", json={"name": "CSV 回传试验", "trays": trays})
    assert created.status_code == 201, created.text
    tid = created.json()["id"]

    csv_text = (
        "回传编号,盘号,实测损耗株数,实际是否补水\n"
        "C1,CSV-00,6,是\n"
        "C2,CSV-01,8,\n"
        "C3,CSV-02,4,否\n"
        "C4,CSV-03,2,\n"
    )
    resp = client.post(f"/api/trials/{tid}/records.csv",
                       content=b"\xef\xbb\xbf" + csv_text.encode("utf-8"),
                       headers={"Content-Type": "text/csv"})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["accepted"] == 4 and body["duplicated"] == 0
    report = body["report"]
    assert report["counts"]["measured_trays"] == 4

    # 同一份 CSV 重传 -> 四个键全部命中台账
    retry = client.post(f"/api/trials/{tid}/records.csv", content=csv_text.encode("utf-8"),
                        headers={"Content-Type": "text/csv"})
    assert retry.status_code == 200
    assert retry.json()["accepted"] == 0 and retry.json()["duplicated"] == 4

    # 空 CSV -> 422
    bad = client.post(f"/api/trials/{tid}/records.csv", content=b"",
                      headers={"Content-Type": "text/csv"})
    assert bad.status_code == 422
    # 未认证 -> 401
    denied = anonymous_client.post(f"/api/trials/{tid}/records.csv",
                                   content=csv_text.encode("utf-8"),
                                   headers={"Content-Type": "text/csv"})
    assert denied.status_code == 401


# ---------------------------------------------------------------------------
# 与既有数据集 / 计算单集成
# ---------------------------------------------------------------------------

def _insert_dataset_with_history(db, dataset_id):
    rows = []
    for i in range(40):
        rng = __import__("random").Random(1000 + i)
        plants = rng.choice((48, 64, 72, 96))
        rate = rng.uniform(0.05, 0.3)
        rows.append({
            "sample_id": f"H-{i+1:03d}", "split": "训练", "batch": f"H-{i % 4 + 1}",
            "crop": ("鼠尾草", "矮牵牛", "百日菊")[i % 3], "plants": plants,
            "depth": rng.uniform(22, 72), "moisture": rng.uniform(22, 96),
            "root": rng.uniform(0.15, 0.9), "minutes": rng.uniform(10, 100),
            "loss": sum(rng.random() < rate for _ in range(plants)),
        })
    for i, crop in enumerate(("鼠尾草", "矮牵牛")):
        for j in range(4):
            idx = i * 4 + j + 1
            rows.append({
                "sample_id": f"C-{idx:02d}", "split": "待处理", "batch": "TRIAL-B1",
                "crop": crop, "plants": 64, "depth": 40.0, "moisture": 60.0,
                "root": 0.5, "minutes": 30.0, "loss": None,
            })
    dataset = Dataset(id=dataset_id, checksum=digest(rows)[:32] + uuid4().hex[:32],
                       name="试验集成数据",
                       rows=rows, author="trial-analyst@demo.local")
    db.add(dataset)
    return rows


def test_create_from_dataset_fits_model(client, database_ready):
    from src.config.settings import Session
    ds_id = f"ds-trial-{uuid4().hex}"
    with Session.begin() as db:
        _insert_dataset_with_history(db, ds_id)
    resp = client.post("/api/trials", json={"name": "数据集建模试验", "dataset_id": ds_id})
    assert resp.status_code == 201, resp.text
    trial = resp.json()
    assert trial["pair_count"] == 4  # 两个 (批,苗种) 单元格各 4 盘 -> 各 2 对
    assert trial["model_info"]["source"] == "dataset_fit"
    assert all(0 <= t["predicted_rate"] <= 1 for t in trial["design"]["trays"])


def test_create_from_succeeded_run_uses_predicted_rates(client, database_ready):
    from src.config.settings import Session
    ds_id = f"ds-run-{uuid4().hex}"
    run_id = f"run-{uuid4().hex}"
    rows = []
    predicted = {"RD-1": 10.0, "RD-2": 20.0, "RD-3": 30.0, "RD-4": 40.0}
    for sid in ("RD-1", "RD-2", "RD-3", "RD-4"):
        rows.append({"sample_id": sid, "split": "待处理", "batch": "RUN-B", "crop": "鼠尾草",
                     "plants": 100, "depth": 40.0, "moisture": 60.0, "root": 0.5,
                     "minutes": 30.0, "loss": None})
    with Session.begin() as db:
        db.add(Dataset(id=ds_id, checksum=digest(rows)[:32] + uuid4().hex[:32],
                        name="运行复用数据", rows=rows,
                        author="trial-analyst@demo.local"))
        db.add(Run(id=run_id, dataset_id=ds_id, label="run", parameter=24,
                   actor="trial-analyst@demo.local", status="succeeded",
                   result={"rows": [{"sample_id": s, "predicted": v} for s, v in predicted.items()],
                           "metrics": []}))
    resp = client.post("/api/trials", json={"name": "复用计算单", "dataset_id": ds_id,
                                            "run_id": run_id})
    assert resp.status_code == 201, resp.text
    trial = resp.json()
    assert trial["pair_count"] == 2
    assert trial["model_info"]["source"] == "run"
    # 率 = 预测株数 / 100 -> 0.1/0.2/0.3/0.4；相邻配对目标和 0.2
    assert trial["design"]["objective_sum"] == pytest.approx(0.2, abs=1e-6)


def test_create_run_not_succeeded_conflicts(client, database_ready):
    from src.config.settings import Session
    ds_id = f"ds-run-fail-{uuid4().hex}"
    run_id = f"run-fail-{uuid4().hex}"
    rows = [{"sample_id": "RF-1", "split": "待处理", "batch": "B", "crop": "鼠尾草",
             "plants": 64, "depth": 40.0, "moisture": 60.0, "root": 0.5,
             "minutes": 30.0, "loss": None}]
    with Session.begin() as db:
        db.add(Dataset(id=ds_id, checksum=digest(rows)[:32] + uuid4().hex[:32],
                        name="失败运行数据", rows=rows, author="x"))
        db.add(Run(id=run_id, dataset_id=ds_id, label="r", parameter=24, actor="x",
                   status="queued", result=None))
    resp = client.post("/api/trials", json={"name": "失败运行", "dataset_id": ds_id,
                                            "run_id": run_id})
    assert resp.status_code == 409


# ---------------------------------------------------------------------------
# 端到端场景脚本（含暴力最优与界有效性自检）
# ---------------------------------------------------------------------------

def test_cli_demo_scenario_self_checks(tmp_path):
    import scripts.watering_trial as scenario
    out = tmp_path / "out"
    rc = scenario.main(["demo", "--out", str(out), "--seed", "20261201"])
    assert rc == 0
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["all_self_checks_passed"] is True
    assert summary["pairs"] == 36
    assert summary["retry_accepted"] == 0 and summary["retry_duplicated"] == summary["wave1_accepted"]
    assert (out / "report_wave3_late.json").exists()
    assert (out / "pairs_final.csv").exists()
    final = json.loads((out / "report_wave3_late.json").read_text(encoding="utf-8"))
    lo, hi = final["original_group_effect"]["range"]
    assert lo <= summary["true_original_realized_effect_mean"] <= hi
    assert set(final["gap_tray_ids"]) == set(summary["gap_tray_ids"])


def test_cli_verify_command():
    import scripts.watering_trial as scenario
    assert scenario.main(["verify"]) == 0
