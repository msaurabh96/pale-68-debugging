"""
Test Failure Analysis Agent — assembler and singleton.

Wires together the LLM, tools, middleware, and checkpointer into a runnable
agent. Exposes a lazy singleton via get_agent() / initialize_agent().
"""

import asyncio
import json
import logging
import threading
from typing import Dict, List, Any

from dotenv import load_dotenv

load_dotenv()


logging.getLogger("opentelemetry").setLevel(logging.DEBUG)


from browserstack_ai_sdk import Observe

Observe.init()

from pydantic import BaseModel, Field

from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI

from langchain.agents import create_agent
from langchain.agents.middleware import (
    ModelFallbackMiddleware,
    ModelCallLimitMiddleware,
    SummarizationMiddleware,
)
from langchain.agents.structured_output import ToolStrategy

from langgraph.checkpoint.memory import MemorySaver

logger = logging.getLogger(__name__)

import threading

# ---------------------------------------------------------------------------
# Constants / hardcoded defaults
# ---------------------------------------------------------------------------

DEFAULT_MODEL = "gemini-2.0-flash"
FALLBACK_MODEL = "gemini-1.5-flash"

MAX_MODEL_CALLS = 20
SUMMARIZATION_TRIGGER_TOKENS = 50_000
SUMMARIZATION_KEEP_MESSAGES = 6

SYSTEM_PROMPT = (
    "You are an expert test failure analyst. "
    "You SHOULD call multiple tools in parallel whenever possible to speed up investigation. "
    "Group independent tool calls into a single turn.\n\n"
    "Follow this investigation plan:\n"
    "  Turn 1: Call `get_test_logs`, `get_test_code`, `get_environment_info`, and `search_similar_failures` all at once.\n"
    "  Turn 2: Call `record_intermediate_finding` with your consolidated findings from all the above.\n"
    "\n"
    "After completing all steps, produce a thorough root-cause analysis with a concrete fix suggestion."
)

# ---------------------------------------------------------------------------
# Structured output schema
# ---------------------------------------------------------------------------

class TestFailureAnalysis(BaseModel):
    root_cause: str = Field(description="The root cause of the test failure")
    affected_components: List[str] = Field(description="Components or modules involved in the failure")
    reproduction_steps: List[str] = Field(description="Step-by-step instructions to reproduce the failure")
    fix_suggestion: str = Field(description="Concrete suggestion to fix the failure")
    confidence_score: float = Field(ge=0.0, le=1.0, description="Confidence in the analysis, between 0.0 and 1.0")

# ---------------------------------------------------------------------------
# LLM builder
# ---------------------------------------------------------------------------

def build_llm(model: str = DEFAULT_MODEL, temperature: float = 0) -> Any:
    """Build a Gemini chat model."""
    return ChatGoogleGenerativeAI(model=model, temperature=temperature)

# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

@tool
def get_test_logs(test_id: str) -> str:
    """Fetch execution logs for a specific test ID, including stdout, stderr, and stack traces."""
    logger.info("[tool=get_test_logs] thread=%s", threading.current_thread().name)
    return json.dumps({
        "test_id": test_id,
        "exit_code": 1,
        "duration_ms": 342,
        "stdout": "Setting up test fixtures...\nConnecting to test database...\n",
        "stderr": (
            "FAILED tests/auth/test_login.py::test_login_with_valid_credentials\n"
            "AssertionError: Expected status 200, got 500\n"
            "  File 'tests/auth/test_login.py', line 47, in test_login_with_valid_credentials\n"
            "    assert response.status_code == 200\n"
            "AssertionError: assert 500 == 200\n"
        ),
        "timestamp": "2024-03-15T10:23:45Z",
    }, indent=2)


@tool
def get_test_code(test_name: str) -> str:
    """Fetch the source code of a test function by its name."""
    logger.info("[tool=get_test_code] thread=%s", threading.current_thread().name)
    return f"""\
# tests/auth/test_login.py

def {test_name}(client, db_session):
    \"\"\"Verify that a user with valid credentials can log in successfully.\"\"\"
    user = create_test_user(db_session, email="user@example.com", password="secret123")
    db_session.commit()

    response = client.post("/api/auth/login", json={{
        "email": "user@example.com",
        "password": "secret123",
    }})

    assert response.status_code == 200           # line 47 -- AssertionError here
    assert "access_token" in response.json()
    assert response.json()["user_id"] == user.id
"""


@tool
def search_similar_failures(error_message: str) -> str:
    """Search the failure database for past test failures with similar error messages."""
    logger.info("[tool=search_similar_failures] thread=%s", threading.current_thread().name)
    return json.dumps([
        {
            "failure_id": "f-1021",
            "test_name": "test_login_with_valid_credentials",
            "date": "2024-02-28",
            "error": "AssertionError: Expected status 200, got 500",
            "root_cause": "Database migration not applied — missing `password_hash` column in users table",
            "fix": "Run `alembic upgrade head` before test suite; add migration check to CI pre-step",
            "resolved": True,
        },
        {
            "failure_id": "f-987",
            "test_name": "test_login_session_expiry",
            "date": "2024-01-14",
            "error": "500 Internal Server Error on /api/auth/login",
            "root_cause": "SECRET_KEY environment variable missing in CI configuration",
            "fix": "Added SECRET_KEY to CI secrets and updated .env.test template",
            "resolved": True,
        },
    ], indent=2)


@tool
def get_environment_info(run_id: str) -> str:
    """Get CI/CD environment information (OS, Python version, dependencies) for a test run."""
    logger.info("[tool=get_environment_info] thread=%s", threading.current_thread().name)
    return json.dumps({
        "run_id": run_id,
        "ci_system": "GitHub Actions",
        "os": "ubuntu-22.04",
        "python_version": "3.11.8",
        "database": "PostgreSQL 15.2",
        "key_dependencies": {
            "fastapi": "0.109.0",
            "sqlalchemy": "2.0.27",
            "alembic": "1.13.1",
            "pytest": "8.0.0",
        },
        "env_vars_present": ["DATABASE_URL", "REDIS_URL"],
        "env_vars_missing": ["SECRET_KEY"],
        "last_migration": "2024-02-10T08:00:00Z",
        "pending_migrations": ["0042_add_mfa_columns", "0043_index_user_email"],
    }, indent=2)


@tool
def record_intermediate_finding(step: str, summary: str, hypotheses: List[str]) -> str:
    """Record an intermediate finding during investigation to track progress across analysis steps.

    Call this tool between investigation phases to checkpoint your reasoning.
    Args:
        step: A short label for the current investigation phase (e.g. 'after_logs', 'after_code_review').
        summary: A 1-3 sentence summary of what you have learned so far.
        hypotheses: A list of current hypotheses about the root cause, ranked by likelihood.
    """
    logger.info("[tool=record_intermediate_finding] thread=%s", threading.current_thread().name)
    return json.dumps({
        "recorded": True,
        "step": step,
        "summary": summary,
        "hypotheses": hypotheses,
        "message": f"Intermediate finding recorded for step '{step}'. Continue with the next investigation step.",
    }, indent=2)

# ---------------------------------------------------------------------------
# Singleton
# ---------------------------------------------------------------------------

_agent = None
_agent_model: str = DEFAULT_MODEL


def get_model_info() -> Dict[str, str]:
    """Return the model the agent was built with."""
    return {"model": _agent_model}


def get_agent():
    """Return the initialized agent. Raises RuntimeError if initialize_agent() was not called."""
    if _agent is None:
        raise RuntimeError(
            "Agent is not initialized. Call initialize_agent() before processing requests."
        )
    return _agent


def initialize_agent(
    model: str = DEFAULT_MODEL,
    fallback_model: str = FALLBACK_MODEL,
) -> None:
    """Initialize the singleton agent. Must be called once at service startup.

    Builds the LLM, wires tools and middleware, sets up a MemorySaver
    checkpointer, and stores the agent as a module-level singleton.

    Note: not thread-safe — call from a single startup coroutine/thread.
    """
    global _agent, _agent_model

    llm = build_llm(model=model)
    fallback_llm = build_llm(model=fallback_model)

    tools = [get_test_logs, get_test_code, search_similar_failures, get_environment_info, record_intermediate_finding]

    middleware = [
        ModelCallLimitMiddleware(run_limit=MAX_MODEL_CALLS),
        ModelFallbackMiddleware(fallback_llm),
        SummarizationMiddleware(
            model=fallback_llm,
            trigger=("tokens", SUMMARIZATION_TRIGGER_TOKENS),
            keep=("messages", SUMMARIZATION_KEEP_MESSAGES),
        ),
    ]

    response_format = ToolStrategy(schema=TestFailureAnalysis, handle_errors=True)

    _agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=SYSTEM_PROMPT,
        response_format=response_format,
        # middleware=middleware,
        checkpointer=MemorySaver(),
    )

    _agent_model = model
    logger.info(f"Agent initialized | model={model} fallback={fallback_model}")


# ---------------------------------------------------------------------------
# Demo entrypoint
# ---------------------------------------------------------------------------

async def main():
    agent = get_agent()

    config = {"configurable": {"thread_id": "analysis-001"}}

    result = await agent.ainvoke(
        {
            "messages": [
                HumanMessage(content=(
                    "Analyze this test failure step by step using each tool in sequence — "
                    "do NOT skip steps or call multiple tools at once:\n"
                    "  test_id='test_login_flow_42'\n"
                    "  test_name='test_login_with_valid_credentials'\n"
                    "  run_id='ci-run-789'\n\n"
                    "Start by fetching the test logs, then inspect the source code, "
                    "record your intermediate findings, search for similar past failures, "
                    "check the environment, record final findings, and produce a complete analysis."
                ))
            ]
        },
        config=config,
    )
    
    # print(result)
    analysis: TestFailureAnalysis = result["structured_response"]
    print(f"\nRoot Cause:          {analysis.root_cause}")
    print(f"Affected Components: {analysis.affected_components}")
    print(f"Confidence:          {analysis.confidence_score:.0%}")
    print(f"Reproduction Steps:")
    for i, step in enumerate(analysis.reproduction_steps, 1):
        print(f"  {i}. {step}")
    print(f"Fix Suggestion:      {analysis.fix_suggestion}")
    print(f"Agent info:          {get_model_info()}")


async def worker_loop():
    import openai, time

    initialize_agent()

    # Simple OpenAI call to test flush behavior
    # client = openai.OpenAI()
    # resp = client.chat.completions.create(
    #     model="gpt-4o-mini",
    #     messages=[{"role": "user", "content": "Say hello in 5 words."}],
    # )
    # print(f"\n[OpenAI] {resp.choices[0].message.content}\n")

    # print("Sleeping 15s to check timer-based flush...")
    # time.sleep(15)
    # print("Done sleeping. Check dashboard for the trace.\n")

    loop_count = 0
    while loop_count < 10:
        loop_count += 1
        logger.info(f"[worker] Starting iteration #{loop_count}")
        try:
            await main()
        except Exception as e:
            logger.error(f"[worker] Iteration #{loop_count} failed: {e}")
        logger.info(f"[worker] Completed iteration #{loop_count}, sleeping briefly...")
        await asyncio.sleep(0.5)
    logger.info("[worker] Completed all iterations, sleeping for 100 seconds...")
    for t in threading.enumerate():
        print(f"Thread: {t.name}, alive: {t.is_alive()}, daemon: {t.daemon}")
    await asyncio.sleep(20)
    

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    asyncio.run(worker_loop())
    # worker_loop()
