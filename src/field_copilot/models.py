"""Domain models: the core business objects of Field Copilot."""

from datetime import datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Role(StrEnum):
    FIELD_TECHNICIAN = "field_technician"
    TEAM_LEAD = "team_lead"
    DISPATCHER = "dispatcher"


class Priority(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class TicketStatus(StrEnum):
    OPEN = "open"
    IN_PROGRESS = "in_progress"
    RESOLVED = "resolved"


class FrozenModel(BaseModel):
    """Base class for all domain models: immutable and strict about unknown fields."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class Technician(FrozenModel):
    id: str
    name: str
    role: Role
    region: str


class Customer(FrozenModel):
    id: str
    name: str
    phone: str
    address: str
    plan: str
    is_business: bool = False


class NetworkElement(FrozenModel):
    id: str
    kind: str
    location: str
    status: Literal["up", "degraded", "down"]


class Ticket(FrozenModel):
    id: str = Field(pattern=r"^TCK-\d{4}$")
    title: str = Field(min_length=5)
    description: str
    priority: Priority
    status: TicketStatus = TicketStatus.OPEN
    customer_id: str
    element_id: str
    assigned_to: str | None = None
    opened_at: datetime
