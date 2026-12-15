"""The HTTP API: the same rules as the agent, reached over HTTP instead of a terminal."""

import json
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager
from functools import lru_cache
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command
from pydantic import BaseModel, Field

from field_copilot.access import AccessDeniedError, can_view_ticket, view_ticket
from field_copilot.agent import build_agent, create_memory_checkpointer
from field_copilot.config import get_settings
from field_copilot.embeddings import create_embeddings
from field_copilot.knowledge import KnowledgeBase, PostgresKnowledgeBase
from field_copilot.llm import create_chat_model
from field_copilot.models import Technician, Ticket
from field_copilot.postgres import (
    PostgresRepository,
    connect,
    create_pool,
    create_postgres_checkpointer,
)
from field_copilot.prompts import assistant_prompt
from field_copilot.repository import FieldRepository, InMemoryRepository
from field_copilot.seed import load_seed
from field_copilot.services import RecordNotFoundError, TicketContext
from field_copilot.tools import TOOLS_NEEDING_APPROVAL, build_tools
from field_copilot.tracing import (
    create_tracing_callbacks,
    shutdown_tracing,
    trace_metadata,
)
from field_copilot.understanding import QuestionAnalysis, analyse_question


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Runs once: set up shared resources at startup, clean them up at shutdown."""
    settings = get_settings()
    tracing = bool(get_tracing_callbacks())  # creates the Langfuse client, if any
    try:
        if settings.database_url is None:
            app.state.checkpointer = create_memory_checkpointer()
            yield
        else:
            with create_pool(settings.database_url) as pool:
                app.state.checkpointer = create_postgres_checkpointer(pool)
                yield
    finally:
        if tracing:
            shutdown_tracing(settings)


app = FastAPI(title="Field Copilot", lifespan=lifespan)


# ---------- Request and response models ----------


class ChatRequest(BaseModel):
    conversation_id: str = Field(min_length=1, max_length=64)
    message: str = Field(min_length=1, max_length=2000)


class ApprovalRequest(BaseModel):
    conversation_id: str = Field(min_length=1, max_length=64)
    approved: bool


class PendingAction(BaseModel):
    tool: str
    args: dict[str, Any]


class ChatResponse(BaseModel):
    conversation_id: str
    reply: str | None
    pending_actions: list[PendingAction] = Field(default_factory=list)


# ---------- Dependencies ----------

Analyse = Callable[[str, str], QuestionAnalysis]


@lru_cache
def get_repository() -> FieldRepository:
    """One shared repository: PostgreSQL if DATABASE_URL is set, otherwise memory."""
    database_url = get_settings().database_url
    if database_url is None:
        return InMemoryRepository(load_seed())
    return PostgresRepository(connect(database_url))


@lru_cache
def get_knowledge_base() -> KnowledgeBase | None:
    """The procedure knowledge base. It needs PostgreSQL, so none without DATABASE_URL."""
    database_url = get_settings().database_url
    if database_url is None:
        return None
    return PostgresKnowledgeBase(connect(database_url), create_embeddings())


def get_checkpointer(request: Request) -> BaseCheckpointSaver:
    """The conversation store created at startup by the lifespan function."""
    return request.app.state.checkpointer


@lru_cache
def get_tracing_callbacks() -> list[BaseCallbackHandler]:
    """The Langfuse handler, or an empty list when Langfuse is not configured."""
    return create_tracing_callbacks(get_settings())


@lru_cache
def get_chat_model() -> BaseChatModel:
    return create_chat_model(get_settings())


def get_analyse(model: Annotated[BaseChatModel, Depends(get_chat_model)]) -> Analyse:
    return lambda question, context: analyse_question(model, question, context)


def get_current_user(
    x_user_id: Annotated[str, Header()],
    repo: Annotated[FieldRepository, Depends(get_repository)],
) -> Technician:
    """Who is calling. A stand-in for real authentication, which comes later."""
    user = repo.get_technician(x_user_id)
    if user is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, f"Unknown user {x_user_id!r}")
    return user


RepositoryDep = Annotated[FieldRepository, Depends(get_repository)]
CurrentUser = Annotated[Technician, Depends(get_current_user)]


def get_agent(
    repo: RepositoryDep,
    user: CurrentUser,
    model: Annotated[BaseChatModel, Depends(get_chat_model)],
    analyse: Annotated[Analyse, Depends(get_analyse)],
    checkpointer: Annotated[BaseCheckpointSaver, Depends(get_checkpointer)],
    knowledge: Annotated[KnowledgeBase | None, Depends(get_knowledge_base)],
    callbacks: Annotated[list[BaseCallbackHandler], Depends(get_tracing_callbacks)],
) -> CompiledStateGraph:
    """Build the agent for the calling user, with that user's tools."""
    agent = build_agent(
        model=model,
        tools=build_tools(repo, user, knowledge),
        system_prompt=assistant_prompt(user, with_procedures=knowledge is not None),
        analyse=analyse,
        checkpointer=checkpointer,
        needs_approval=TOOLS_NEEDING_APPROVAL,
    )
    return agent.with_config({"callbacks": callbacks})


AgentDep = Annotated[CompiledStateGraph, Depends(get_agent)]


# ---------- Helpers ----------


def thread_config(user: Technician, conversation_id: str) -> RunnableConfig:
    """Each user's conversations live in their own threads, traced as sessions."""
    thread_id = f"{user.id}:{conversation_id}"
    return {
        "configurable": {"thread_id": thread_id},
        "metadata": trace_metadata(user, thread_id),
        "recursion_limit": 10,
    }


def is_waiting_for_approval(agent: CompiledStateGraph, config: RunnableConfig) -> bool:
    return "approve" in agent.get_state(config).next


def to_response(conversation_id: str, result: dict[str, Any]) -> ChatResponse:
    interrupts = result.get("__interrupt__")
    if interrupts:
        actions = [
            PendingAction.model_validate(a) for a in interrupts[0].value["actions"]
        ]
        return ChatResponse(
            conversation_id=conversation_id, reply=None, pending_actions=actions
        )
    return ChatResponse(
        conversation_id=conversation_id, reply=result["messages"][-1].text
    )


STREAMED_NODES = {"model", "clarify"}


def sse(event: str, data: dict[str, Any]) -> str:
    """Format one server-sent event."""
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def stream_events(
    agent: CompiledStateGraph, message: str, config: RunnableConfig
) -> Iterator[str]:
    """Run the agent and yield its answer as server-sent events, piece by piece."""
    inputs = {"messages": [HumanMessage(message)]}
    for mode, chunk in agent.stream(
        inputs, config, stream_mode=["messages", "updates"]
    ):
        if mode == "messages" and isinstance(chunk, tuple):
            piece, metadata = chunk
            if (
                metadata.get("langgraph_node") in STREAMED_NODES
                and isinstance(piece, AIMessage)
                and piece.text
            ):
                yield sse("token", {"text": piece.text})
        elif mode == "updates" and isinstance(chunk, dict) and "__interrupt__" in chunk:
            interrupts = chunk["__interrupt__"]
            yield sse("pending", {"actions": interrupts[0].value["actions"]})
    yield sse("done", {})


# ---------- Endpoints ----------


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/me")
def read_me(user: CurrentUser) -> Technician:
    return user


@app.get("/tickets")
def list_tickets(repo: RepositoryDep, user: CurrentUser) -> list[Ticket]:
    """Open tickets this user may see, most urgent first."""
    return [t for t in repo.open_tickets() if can_view_ticket(user, t)]


@app.get("/tickets/{ticket_id}")
def read_ticket(
    ticket_id: str, repo: RepositoryDep, user: CurrentUser
) -> TicketContext:
    try:
        return view_ticket(repo, user, ticket_id)
    except RecordNotFoundError as error:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(error)) from error
    except AccessDeniedError as error:
        raise HTTPException(status.HTTP_403_FORBIDDEN, str(error)) from error


@app.post("/chat")
def chat(request: ChatRequest, user: CurrentUser, agent: AgentDep) -> ChatResponse:
    """Send a message. The reply is empty when an action waits for approval."""
    config = thread_config(user, request.conversation_id)
    if is_waiting_for_approval(agent, config):
        raise HTTPException(
            status.HTTP_409_CONFLICT, "Approve or reject the pending action first."
        )
    result = agent.invoke({"messages": [HumanMessage(request.message)]}, config)
    return to_response(request.conversation_id, result)


@app.post("/chat/approval")
def approve_action(
    request: ApprovalRequest, user: CurrentUser, agent: AgentDep
) -> ChatResponse:
    """Approve or reject the action the agent is waiting on."""
    config = thread_config(user, request.conversation_id)
    if not is_waiting_for_approval(agent, config):
        raise HTTPException(
            status.HTTP_409_CONFLICT, "No action is waiting for approval."
        )
    result = agent.invoke(Command(resume=request.approved), config)
    return to_response(request.conversation_id, result)


@app.post("/chat/stream")
def chat_stream(
    request: ChatRequest, user: CurrentUser, agent: AgentDep
) -> StreamingResponse:
    """Like POST /chat, but the answer arrives piece by piece as server-sent events."""
    config = thread_config(user, request.conversation_id)
    if is_waiting_for_approval(agent, config):
        raise HTTPException(
            status.HTTP_409_CONFLICT, "Approve or reject the pending action first."
        )
    return StreamingResponse(
        stream_events(agent, request.message, config),
        media_type="text/event-stream",
    )
