"""Understanding a technician's question: the "understand and plan" step."""

from enum import StrEnum

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

SYSTEM_PROMPT = (
    "You analyse questions from telecom field technicians. "
    "Decide what they want to know and extract any ticket id they mention. "
    "Ticket ids look like TCK-0001. Do not answer the question itself. "
    "Use the earlier conversation, if given, to understand follow-up questions "
    "such as 'what about the customer?'. A follow-up that is clear in context "
    "does not need clarification. Questions about how to fix or handle a problem "
    "are procedure questions; they do not need a ticket id."
)


class Intent(StrEnum):
    TICKET_DETAILS = "ticket_details"
    CUSTOMER_INFO = "customer_info"
    NETWORK_STATUS = "network_status"
    MY_TICKETS = "my_tickets"
    PROCEDURE = "procedure"
    OTHER = "other"


class QuestionAnalysis(BaseModel):
    """How the assistant understood a technician's question."""

    intent: Intent = Field(description="What the technician wants to know.")
    ticket_id: str | None = Field(
        default=None,
        description="The ticket id mentioned in the question, if any.",
    )
    needs_clarification: bool = Field(
        description="True if the question is too vague to act on.",
    )


def analyse_question(
    model: BaseChatModel, question: str, context: str = ""
) -> QuestionAnalysis:
    if context:
        text = f"Earlier conversation:\n{context}\n\nLatest question:\n{question}"
    else:
        text = question
    structured_model = model.with_structured_output(QuestionAnalysis)
    result = structured_model.invoke([SystemMessage(SYSTEM_PROMPT), HumanMessage(text)])
    return QuestionAnalysis.model_validate(result)
