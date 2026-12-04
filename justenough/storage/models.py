"""SQLAlchemy ORM tables for the trace store.

SQLite (WAL) by default; Postgres is a ``JE_DATABASE_URL`` change. JSON
payloads are stored as JSON columns so they stay queryable on both engines.
"""

from __future__ import annotations

from sqlalchemy import JSON, Boolean, Float, Integer, LargeBinary, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

SCHEMA_VERSION = 1


class Base(DeclarativeBase):
    pass


class RequestRow(Base):
    __tablename__ = "requests"
    trace_id: Mapped[str] = mapped_column(String(40), primary_key=True)
    ts: Mapped[float] = mapped_column(Float, index=True)
    caller_id: Mapped[str] = mapped_column(String(64), default="anonymous")
    preset: Mapped[str] = mapped_column(String(32))
    policy_json: Mapped[dict] = mapped_column(JSON, default=dict)
    modality: Mapped[str] = mapped_column(String(16), default="text")
    text_hash: Mapped[str] = mapped_column(String(64), index=True)
    embedding: Mapped[bytes | None] = mapped_column(LargeBinary, nullable=True)
    need_vector_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)


class PlanRow(Base):
    __tablename__ = "plans"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    trace_id: Mapped[str] = mapped_column(String(40), index=True)
    candidates_json: Mapped[list] = mapped_column(JSON, default=list)
    chosen_template: Mapped[str] = mapped_column(String(64))
    explored: Mapped[bool] = mapped_column(Boolean, default=False)


class NodeRunRow(Base):
    __tablename__ = "node_runs"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    trace_id: Mapped[str] = mapped_column(String(40), index=True)
    node_id: Mapped[str] = mapped_column(String(64))
    node_type: Mapped[str] = mapped_column(String(32))
    provider: Mapped[str | None] = mapped_column(String(32), nullable=True)
    model: Mapped[str | None] = mapped_column(String(128), nullable=True)
    start_ts: Mapped[float] = mapped_column(Float)
    ms: Mapped[float] = mapped_column(Float)
    tokens_in: Mapped[int] = mapped_column(Integer, default=0)
    tokens_out: Mapped[int] = mapped_column(Integer, default=0)
    cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    shadow_cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    cold_start: Mapped[bool] = mapped_column(Boolean, default=False)
    status: Mapped[str] = mapped_column(String(16))
    error: Mapped[str | None] = mapped_column(Text, nullable=True)


class StageRow(Base):
    __tablename__ = "stages"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    trace_id: Mapped[str] = mapped_column(String(40), index=True)
    stage_no: Mapped[int] = mapped_column(Integer)
    template_id: Mapped[str] = mapped_column(String(64))
    signals_json: Mapped[dict] = mapped_column(JSON, default=dict)
    p_correct: Mapped[float | None] = mapped_column(Float, nullable=True)
    tau: Mapped[float | None] = mapped_column(Float, nullable=True)
    decision: Mapped[str | None] = mapped_column(String(16), nullable=True)
    diagnosis: Mapped[str | None] = mapped_column(String(64), nullable=True)
    repair: Mapped[str | None] = mapped_column(String(64), nullable=True)
    expected_gain: Mapped[float | None] = mapped_column(Float, nullable=True)
    actual_gain: Mapped[float | None] = mapped_column(Float, nullable=True)


class ResponseRow(Base):
    __tablename__ = "responses"
    trace_id: Mapped[str] = mapped_column(String(40), primary_key=True)
    answer: Mapped[str | None] = mapped_column(Text, nullable=True)
    termination_reason: Mapped[str | None] = mapped_column(String(64), nullable=True)
    total_ms: Mapped[float] = mapped_column(Float, default=0.0)
    total_cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    total_shadow_cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    below_guarantee: Mapped[bool] = mapped_column(Boolean, default=False)
    abstained: Mapped[bool] = mapped_column(Boolean, default=False)


class FeedbackRow(Base):
    __tablename__ = "feedback"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    trace_id: Mapped[str] = mapped_column(String(40), index=True)
    source: Mapped[str] = mapped_column(String(16))  # ground_truth | user | audit | pseudo
    correct: Mapped[bool] = mapped_column(Boolean)
    ts: Mapped[float] = mapped_column(Float)


class KnnMemoryRow(Base):
    __tablename__ = "knn_memory"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    embedding: Mapped[bytes] = mapped_column(LargeBinary)
    template: Mapped[str] = mapped_column(String(64))
    success: Mapped[bool] = mapped_column(Boolean)
    cost_usd: Mapped[float] = mapped_column(Float)
    latency_ms: Mapped[float] = mapped_column(Float)
    ts: Mapped[float] = mapped_column(Float)


class BanditStateRow(Base):
    __tablename__ = "bandit_state"
    context_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    arm: Mapped[str] = mapped_column(String(32), primary_key=True)
    alpha: Mapped[float] = mapped_column(Float)
    beta: Mapped[float] = mapped_column(Float)
    updated_ts: Mapped[float] = mapped_column(Float)


class CalibrationStateRow(Base):
    __tablename__ = "calibration_state"
    version: Mapped[int] = mapped_column(Integer, primary_key=True)
    isotonic_blob: Mapped[bytes | None] = mapped_column(LargeBinary, nullable=True)
    tau_by_alpha_json: Mapped[dict] = mapped_column(JSON, default=dict)
    window_start: Mapped[float | None] = mapped_column(Float, nullable=True)
    window_end: Mapped[float | None] = mapped_column(Float, nullable=True)


class ProviderHealthRow(Base):
    __tablename__ = "provider_health"
    provider: Mapped[str] = mapped_column(String(32), primary_key=True)
    state: Mapped[str] = mapped_column(String(16))
    failures: Mapped[int] = mapped_column(Integer, default=0)
    last_change: Mapped[float] = mapped_column(Float)


class MetaRow(Base):
    __tablename__ = "meta"
    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    value: Mapped[str] = mapped_column(Text)
