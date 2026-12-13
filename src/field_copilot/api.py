"""The HTTP API: the same rules as the agent, reached over HTTP insead of a terminal"""

from functools import lru_cache
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, status

from field_copilot.access import AccessDeniedError, can_view_ticket, view_ticket
from field_copilot.models import Technician, Ticket
from field_copilot.repository import FieldRepository, InMemoryRepository
from field_copilot.seed import load_seed
from field_copilot.services import RecordNotFoundError, TicketContext

app = FastAPI(title="Field Copilot")


@lru_cache
def get_repository() -> FieldRepository:
    """One shared repository for the whole running application."""
    return InMemoryRepository(load_seed())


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
