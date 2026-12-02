"""补水配对试验接口：创建试验、随到随估、回传归并与导出。"""

import csv
import io

from fastapi import APIRouter, Depends, HTTPException, Request, Response

from src.routes.dependencies import analyst, current_account
from src.schemas.trials import TrialCreateIn, TrialRecordsIn
from src.services import trials as trial_service

router = APIRouter(dependencies=[Depends(current_account)])


@router.get("/trials", summary="补水试验列表")
def list_trials():
    return trial_service.list_trials()


@router.post("/trials", status_code=201, summary="按同批同苗种配对并随机定补水盘")
def create_trial(body: TrialCreateIn, account=Depends(analyst)):
    return trial_service.create_trial(body, account.email)


@router.get("/trials/{trial_id}", summary="试验设计与最新估计快照")
def get_trial(trial_id: str):
    return trial_service.get_detail(trial_id)


@router.post("/trials/{trial_id}/records", summary="回传实测/补水记录（重试幂等，随到随估）")
def ingest_records(trial_id: str, body: TrialRecordsIn, account=Depends(analyst)):
    return trial_service.ingest_records_endpoint(trial_id, body, account.email)


@router.post("/trials/{trial_id}/records.csv", summary="CSV 批量回传实测/补水记录（表头兼容中英文别名）")
async def ingest_records_csv(trial_id: str, request: Request, account=Depends(analyst)):
    try:
        text = (await request.body()).decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise HTTPException(422, "CSV 必须是 UTF-8 文本。") from exc
    try:
        reader = csv.DictReader(io.StringIO(text.lstrip("\ufeff")), strict=True)
        raw_records = [dict(row) for row in reader]
    except csv.Error as exc:
        raise HTTPException(422, f"CSV 格式错误：{exc}") from exc
    if not raw_records:
        raise HTTPException(422, "CSV 至少需要一条记录（含表头）。")
    return trial_service.ingest_records_rows(trial_id, raw_records, account.email)


@router.get("/trials/{trial_id}/report", summary="原分组损耗率差证据范围与缺证据盘")
def get_report(trial_id: str):
    return trial_service.get_report(trial_id)


@router.get("/trials/{trial_id}/pairs.csv", summary="导出配对、证据与区间明细 CSV")
def pairs_csv(trial_id: str):
    filename, contents = trial_service.export_pairs_csv(trial_id)
    return Response(
        contents,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
