from datetime import datetime

from sqlalchemy import Boolean, Float, Integer, JSON, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from src.models.base import Base, new_id, utcnow


class WateringTrial(Base):
    """一次补水配对试验的冻结设计与当前状态。

    ``design`` 保存配对、原分组随机结果、每盘模型预计损耗率等开试时
    冻结的内容；之后任何迟到记录或补错组都只写证据表，不改动设计。
    """

    __tablename__ = "watering_trials"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    name: Mapped[str] = mapped_column(String(120))
    seed: Mapped[int] = mapped_column(Integer, default=20261201)
    status: Mapped[str] = mapped_column(String(20), default="active", index=True)
    dataset_id: Mapped[str | None] = mapped_column(String(36), nullable=True, index=True)
    run_id: Mapped[str | None] = mapped_column(String(36), nullable=True, index=True)
    model_info: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    design: Mapped[dict] = mapped_column(JSON)
    actor: Mapped[str] = mapped_column(String(160))
    created_at: Mapped[datetime] = mapped_column(default=utcnow, index=True)
    updated_at: Mapped[datetime] = mapped_column(default=utcnow, onupdate=utcnow)


class TrialRecord(Base):
    """回传流水台账：每条传输记录一个键，重试命中唯一约束即不重复计入。"""

    __tablename__ = "trial_records"
    __table_args__ = (
        UniqueConstraint("trial_id", "record_key", name="uq_trial_record_key"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    trial_id: Mapped[str] = mapped_column(String(36), index=True)
    record_key: Mapped[str] = mapped_column(String(128))
    tray_id: Mapped[str] = mapped_column(String(120), index=True)
    payload: Mapped[dict] = mapped_column(JSON)
    actor: Mapped[str] = mapped_column(String(160))
    created_at: Mapped[datetime] = mapped_column(default=utcnow)


class TrialEvidence(Base):
    """每个试验盘当前生效的证据（实测损耗率与实际补水组别），一盘一行。"""

    __tablename__ = "trial_evidence"
    __table_args__ = (
        UniqueConstraint("trial_id", "tray_id", name="uq_trial_evidence_tray"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    trial_id: Mapped[str] = mapped_column(String(36), index=True)
    tray_id: Mapped[str] = mapped_column(String(120), index=True)
    pair_id: Mapped[str | None] = mapped_column(String(40), nullable=True)
    measured_loss: Mapped[int | None] = mapped_column(Integer, nullable=True)
    plants: Mapped[int | None] = mapped_column(Integer, nullable=True)
    loss_rate: Mapped[float | None] = mapped_column(Float, nullable=True)
    actual_watered: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    last_record_key: Mapped[str | None] = mapped_column(String(128), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(default=utcnow, onupdate=utcnow)
