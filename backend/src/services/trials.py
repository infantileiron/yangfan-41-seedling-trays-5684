"""补水配对试验的持久化与接口编排。

设计在创建时冻结进 ``WateringTrial.design``；回传只写流水台账与每盘证据，
每次读取都用 :func:`src.business.trial.build_report` 随到随估。
"""

from fastapi import HTTPException
from sqlalchemy import select

from src.business.trial import (
    DEFAULT_SEED,
    MAX_RECORDS,
    TRAY_FIELD_ALIASES,
    TrialValidationError,
    attach_predicted_rates,
    build_design,
    build_report,
    ingest_records,
    normalize_tray,
    render_pairs_csv,
)
from src.config.settings import Session
from src.constants.workflow import Stage
from src.models.trial import TrialEvidence, TrialRecord, WateringTrial
from src.schemas.trials import TrialCreateIn, TrialRecordsIn
from src.services import datasets, runs
from src.services.audit import record
from src.schemas.resources import utc


def _http_validation(exc: ValueError) -> HTTPException:
    return HTTPException(422, str(exc))


def trial_summary(trial: WateringTrial) -> dict:
    design = trial.design or {}
    return {
        "id": trial.id,
        "name": trial.name,
        "seed": trial.seed,
        "status": trial.status,
        "dataset_id": trial.dataset_id,
        "run_id": trial.run_id,
        "model_source": (trial.model_info or {}).get("source"),
        "pair_count": design.get("pair_count", 0),
        "tray_count": design.get("tray_count", 0),
        "group_count": design.get("group_count", 0),
        "objective_sum": design.get("objective_sum"),
        "actor": trial.actor,
        "created_at": utc(trial.created_at),
        "updated_at": utc(trial.updated_at),
    }


def _load_evidence(db, trial_id: str) -> dict[str, dict]:
    rows = db.scalars(select(TrialEvidence).where(TrialEvidence.trial_id == trial_id)).all()
    evidence: dict[str, dict] = {}
    for row in rows:
        evidence[row.tray_id] = {
            "measured_loss": row.measured_loss,
            "plants": row.plants,
            "loss_rate": row.loss_rate,
            "actual_watered": row.actual_watered,
            "last_record_key": row.last_record_key,
        }
    return evidence


def trial_detail(trial: WateringTrial, report: dict | None = None) -> dict:
    with Session() as db:
        evidence = _load_evidence(db, trial.id)
    if report is None:
        report = build_report(trial.design, evidence)
    report["trial_id"] = trial.id
    return {
        **trial_summary(trial),
        "model_info": trial.model_info,
        "design": trial.design,
        "report": report,
    }


def get_detail(trial_id: str) -> dict:
    with Session() as db:
        trial = require_trial(db, trial_id)
        evidence = _load_evidence(db, trial.id)
        report = build_report(trial.design, evidence)
        report["trial_id"] = trial.id
        return {
            **trial_summary(trial),
            "model_info": trial.model_info,
            "design": trial.design,
            "report": report,
        }


def list_trials() -> list[dict]:
    with Session() as db:
        trials = db.scalars(select(WateringTrial).order_by(
            WateringTrial.created_at.desc(), WateringTrial.id.desc())).all()
        result = []
        for trial in trials:
            evidence = _load_evidence(db, trial.id)
            report = build_report(trial.design, evidence)
            item = trial_summary(trial)
            item["progress"] = report["counts"]
            item["original_group_effect"] = report["original_group_effect"]
            result.append(item)
        return result


def _resolve_from_explicit(data: dict) -> tuple[list[dict], list[dict], dict]:
    raw_trays = data.get("trays") or []
    raw_history = data.get("history") or []
    if not isinstance(raw_trays, list) or not raw_trays:
        raise TrialValidationError("请提供 trays 穴盘清单，或 dataset_id / run_id 数据来源。")
    if len(raw_trays) > 2000:
        raise TrialValidationError("单次试验最多 2000 个穴盘。")
    trays = [normalize_tray(raw, i) for i, raw in enumerate(raw_trays)]
    history = [normalize_tray(raw, i, history=True) for i, raw in enumerate(raw_history or [])]
    model_info = attach_predicted_rates(trays, history)
    return trays, history, model_info


def _resolve_from_dataset(data: dict) -> tuple[list[dict], list[dict], dict, str | None, str | None]:
    dataset_id = data.get("dataset_id")
    run_id = data.get("run_id")
    if not dataset_id:
        raise TrialValidationError("缺少数据来源：dataset_id 或 trays。")
    with Session() as db:
        dataset = datasets.require(db, str(dataset_id))
        rows = list(dataset.rows)
        dataset_name = dataset.name

    if run_id:
        with Session() as db:
            run = runs.require(db, str(run_id))
            if run.status != Stage.SUCCEEDED.value or not run.result:
                raise HTTPException(409, "损耗计算单尚未成功，不能复用其预计损耗。")
            predicted = {row["sample_id"]: float(row["predicted"]) for row in run.result.get("rows", [])}
            metrics = run.result.get("metrics")
        candidates = [row for row in rows if row.get("sample_id") in predicted]
        if not candidates:
            raise TrialValidationError("计算结果与数据版本中没有可配对的待处理盘。")
        trays = []
        for i, row in enumerate(candidates):
            tray = normalize_tray(row, i)
            tray["predicted_rate"] = predicted[tray["sample_id"]] / tray["plants"]
            trays.append(tray)
        model_info = {
            "source": "run", "dataset_id": dataset_id, "run_id": run_id,
            "dataset_name": dataset_name, "model": "HistGradientBoostingRegressor",
            "metrics": metrics,
        }
        return trays, [], model_info, str(dataset_id), str(run_id)

    candidate_split = str(data.get("candidate_split") or "待处理").strip()
    candidates = [row for row in rows if row.get("split") == candidate_split]
    if not candidates:
        raise TrialValidationError(f"数据版本「{dataset_name}」中没有 split={candidate_split} 的穴盘。")
    history = [row for row in rows if row.get("loss") is not None]
    trays = [normalize_tray(row, i) for i, row in enumerate(candidates)]
    model_info = attach_predicted_rates(trays, history)
    model_info.update({"source": "dataset_fit", "dataset_id": dataset_id,
                       "dataset_name": dataset_name, "candidate_split": candidate_split,
                       "history_rows": len(history)})
    return trays, history, model_info, str(dataset_id), None


def create_trial(body: TrialCreateIn, actor: str) -> dict:
    data = body.model_dump()
    name = str(data.get("name") or "").strip()
    if not name:
        raise HTTPException(422, "试验名称 name 必填。")
    if len(name) > 120:
        raise HTTPException(422, "试验名称最多 120 字符。")

    seed = data.get("seed")
    if seed is None:
        seed = DEFAULT_SEED
    if isinstance(seed, bool) or not isinstance(seed, int) or not (0 <= seed <= 2**31 - 1):
        raise HTTPException(422, "seed 必须是 0..2147483647 的整数。")

    try:
        if data.get("trays"):
            trays, history, model_info = _resolve_from_explicit(data)
            dataset_id = data.get("dataset_id")
            run_id = data.get("run_id")
        else:
            trays, history, model_info, dataset_id, run_id = _resolve_from_dataset(data)
        design = build_design(trays, seed=seed, model_info=model_info)
    except TrialValidationError as exc:
        raise _http_validation(exc) from exc

    if design["pair_count"] == 0:
        raise HTTPException(422, "同播种批、同苗种内至少需要两个穴盘才能组成配对；请检查 batch/crop 口径。")

    with Session.begin() as db:
        trial = WateringTrial(
            name=name, seed=seed, dataset_id=str(dataset_id) if dataset_id else None,
            run_id=str(run_id) if run_id else None, model_info=model_info,
            design=design, actor=actor,
        )
        db.add(trial)
        db.flush()
        record(db, actor, "trial_created", trial.id)
        report = build_report(design, {}, generated_at=utc(trial.created_at))
        report["trial_id"] = trial.id
        return {**trial_summary(trial), "model_info": model_info, "design": design, "report": report}


def require_trial(db, trial_id: str) -> WateringTrial:
    trial = db.get(WateringTrial, trial_id)
    if trial is None:
        raise HTTPException(404, "补水试验不存在。")
    return trial


def ingest_records_endpoint(trial_id: str, body: TrialRecordsIn, actor: str) -> dict:
    data = body.model_dump()
    raw_records = data.get("records") or []
    if not raw_records:
        # 兼容直接提交单条记录对象（字段落在 extra 中）
        if any(key in data for key in TRAY_FIELD_ALIASES["sample_id"]):
            raw_records = [data]
        else:
            raise HTTPException(422, "records 至少包含一条实测或补水记录。")
    return ingest_records_rows(trial_id, raw_records, actor)


def ingest_records_rows(trial_id: str, raw_records: list[dict], actor: str) -> dict:
    """JSON 批量与 CSV 导入共用的归并/幂等/随到随估核心。"""
    if len(raw_records) > MAX_RECORDS:
        raise HTTPException(422, f"单次最多回传 {MAX_RECORDS} 条记录。")

    with Session.begin() as db:
        trial = require_trial(db, trial_id)
        design = trial.design
        evidence = _load_evidence(db, trial.id)
        seen_keys = {row.record_key for row in db.scalars(
            select(TrialRecord).where(TrialRecord.trial_id == trial.id)).all()}

        try:
            evidence, stats = ingest_records(design, evidence, seen_keys, raw_records)
        except TrialValidationError as exc:
            raise _http_validation(exc) from exc

        pair_of_tray = {}
        for pair in design["pairs"]:
            pair_of_tray[pair["assigned"]["water"]] = pair["pair_id"]
            pair_of_tray[pair["assigned"]["control"]] = pair["pair_id"]

        for rec in stats["applied"]:
            db.add(TrialRecord(
                trial_id=trial.id, record_key=rec["record_key"], tray_id=rec["tray_id"],
                payload=rec, actor=actor,
            ))

        for tray_id, ev in evidence.items():
            row = db.scalar(select(TrialEvidence).where(
                TrialEvidence.trial_id == trial.id, TrialEvidence.tray_id == tray_id))
            if row is None:
                row = TrialEvidence(trial_id=trial.id, tray_id=tray_id,
                                     pair_id=pair_of_tray.get(tray_id))
                db.add(row)
            row.measured_loss = ev.get("measured_loss")
            row.plants = ev.get("plants")
            row.loss_rate = ev.get("loss_rate")
            row.actual_watered = ev.get("actual_watered")
            row.last_record_key = ev.get("last_record_key")

        record(db, actor, "trial_records_ingested", trial.id)
        report = build_report(design, evidence)
        report["trial_id"] = trial.id
        return {
            "trial_id": trial.id,
            "accepted": stats["accepted"],
            "duplicated": stats["duplicated"],
            "results": stats["results"],
            "report": report,
        }


def get_report(trial_id: str) -> dict:
    with Session() as db:
        trial = require_trial(db, trial_id)
        evidence = _load_evidence(db, trial.id)
        report = build_report(trial.design, evidence)
        report["trial_id"] = trial.id
        return {"trial": trial_summary(trial), "report": report}


def export_pairs_csv(trial_id: str) -> tuple[str, str]:
    with Session() as db:
        trial = require_trial(db, trial_id)
        evidence = _load_evidence(db, trial.id)
        report = build_report(trial.design, evidence)
        contents = render_pairs_csv(trial.design, report)
        filename = f"{trial.id}-watering-pairs.csv"
        return filename, "\ufeff" + contents
