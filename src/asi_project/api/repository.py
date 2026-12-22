from datetime import UTC, datetime
from typing import Any, Protocol

from sqlalchemy import JSON, DateTime, String, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

from asi_project.api.schemas import PersistenceMode, PredictResponse


class Base(DeclarativeBase):
    pass


class PredictionRecord(Base):
    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(primary_key=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC)
    )
    payload: Mapped[dict[str, Any]] = mapped_column(JSON)
    prediction: Mapped[int]
    positive_probability: Mapped[float]
    model_version: Mapped[str] = mapped_column(String(100))


class PredictionRepository(Protocol):
    def save(self, payload: dict[str, Any], result: PredictResponse):
        pass

    def close(self):
        pass


class SqlPredictionRepository:
    def __init__(self, database_url: str) -> None:
        self._engine = create_engine(database_url)
        Base.metadata.create_all(self._engine)

    def save(self, payload, result: PredictResponse) -> None:
        record = PredictionRecord(
            payload=payload,
            prediction=result.prediction,
            positive_probability=result.positive_probability,
            model_version=result.model_version,
        )
        with Session(self._engine) as session:
            session.add(record)
            session.commit()

    def close(self) -> None:
        self._engine.dispose()


class DisabledPredictionRepository:
    def save(self, payload, result) -> None:
        pass

    def close(self) -> None:
        pass


def build_repository(mode: PersistenceMode, database_url: str) -> PredictionRepository:
    if mode == "sql":
        return SqlPredictionRepository(database_url)
    return DisabledPredictionRepository()
