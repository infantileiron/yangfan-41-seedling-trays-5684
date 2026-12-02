"""补水试验接口的请求模型。

接口对上游字段名保持宽容（中英文别名在 ``src.business.trial`` 归一化），
这里只约束外层结构；语义与取值范围由领域层统一校验并返回中文 422。
"""

from pydantic import BaseModel, ConfigDict, Field


class LenientRequest(BaseModel):
    model_config = ConfigDict(extra="allow")


class TrialCreateIn(LenientRequest):
    name: str | None = None
    seed: int | None = None
    # 数据版本方式：从已登记 CSV 取候选盘并用损耗模型现算预计率
    dataset_id: str | None = None
    candidate_split: str | None = None
    # 计算单方式：复用 /api/runs 成功结果里的 predicted 损耗株数
    run_id: str | None = None
    # 显式清单方式：trays 为穴盘记录（可带 predicted_rate），
    # history 为带 loss 的历史盘（缺少 predicted_rate 时用于拟合模型）
    trays: list[dict] = Field(default_factory=list)
    history: list[dict] = Field(default_factory=list)


class TrialRecordsIn(LenientRequest):
    """批量回传；也允许直接提交单条记录对象（服务层自动包装）。"""

    records: list[dict] = Field(default_factory=list, max_length=5000)
