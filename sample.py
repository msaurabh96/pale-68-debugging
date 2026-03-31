"""
Test Failure Analysis Agent — assembler and singleton.

Wires together the LLM (core/llm.py), tools, middleware, prompts, and
checkpointer into a runnable agent. Exposes a lazy singleton via get_agent().
"""
from typing import Dict

from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware
from langchain.agents.middleware.model_fallback import ModelFallbackMiddleware
from langchain.agents.structured_output import ToolStrategy

from test_selection_workers.utils.python.logger import logger
from test_selection_workers.services.test_failure_agent.config import RCAAgentConfig
from test_selection_workers.services.test_failure_agent.core.llm import (
    build_llm,
    build_llm_from_prompt_config,
    ThinkingConfig,
    DEFAULT_MODEL,
    DEFAULT_PROVIDER,
    _normalize_provider,
)
from test_selection_workers.services.test_failure_agent.prompts import (
    get_system_prompt,
    get_summarisation_prompt,
    ensure_testops_initialized,
)
from test_selection_workers.services.test_failure_agent.core.middleware import ModelCallLimitMiddleware
from test_selection_workers.services.test_failure_agent.tools import build_all_tools
from test_selection_workers.services.test_failure_agent.infra.checkpointer import S3LazyCheckpointer
from test_selection_workers.services.test_failure_agent.schemas import TestFailureAnalysis

_config = RCAAgentConfig()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_fallback_middleware() -> ModelFallbackMiddleware | None:
    """Build ModelFallbackMiddleware from config.json fallbackModels. Returns None if no fallbacks configured."""
    fallback_configs = _config.fallback_models
    if not fallback_configs:
        return None
    fallback_llms = []
    for fb in fallback_configs:
        provider = fb.get("provider", DEFAULT_PROVIDER)
        model = fb.get("model", DEFAULT_MODEL)
        thinking = ThinkingConfig(**fb["thinking"]) if "thinking" in fb else None
        try:
            fallback_llms.append(build_llm(model_provider=provider, model=model, thinking=thinking))
            logger.info(f"Fallback model configured | provider={provider} model={model}")
        except Exception as e:
            logger.warning(f"Failed to build fallback model provider={provider} model={model}: {e}")
    if not fallback_llms:
        return None
    return ModelFallbackMiddleware(*fallback_llms)


def _build_summarization_middleware(default_trigger_tokens: int, default_keep_messages: int) -> SummarizationMiddleware:
    """Build SummarizationMiddleware from the summarisation prompt config."""
    prompt = get_summarisation_prompt()
    cfg = prompt.promptConfig
    return SummarizationMiddleware(
        model=build_llm_from_prompt_config(prompt.model_params, cfg),
        trigger=("tokens", cfg.get("summarization_trigger_tokens", default_trigger_tokens)),
        keep=("messages", cfg.get("summarization_keep_messages", default_keep_messages)),
        summary_prompt=prompt.compile(),
    )


# ---------------------------------------------------------------------------
# Agent factory
# ---------------------------------------------------------------------------

def create_test_failure_agent(
    debug: bool = True,
    summarization_trigger_tokens: int = 200000,
    summarization_keep_messages: int = 3,
    use_structured_output: bool = True,
    checkpointer=None,
):
    """Create the test failure analysis agent using config-driven model selection."""
    system_prompt = get_system_prompt()
    model_params = system_prompt.model_params

    llm = build_llm_from_prompt_config(model_params, system_prompt.config or {})
    tools = build_all_tools()

    middleware = [ModelCallLimitMiddleware()]
    fallback_mw = _build_fallback_middleware()
    if fallback_mw:
        middleware.append(fallback_mw)
    if model_params.get("enable_summarization_middleware", True):
        middleware.append(_build_summarization_middleware(summarization_trigger_tokens, summarization_keep_messages))

    response_format = ToolStrategy(schema=TestFailureAnalysis, handle_errors=True)

    if checkpointer is None:
        checkpointer = S3LazyCheckpointer(
            bucket=_config.s3_checkpoint_bucket,
            prefix=_config.s3_checkpoint_prefix,
            region=_config.s3_checkpoint_region,
        )

    return create_agent(
        model=llm,
        tools=tools,
        response_format=response_format,
        middleware=middleware,
        checkpointer=checkpointer,
        debug=debug,
    )


# ---------------------------------------------------------------------------
# Singleton
# ---------------------------------------------------------------------------

_agent = None
_agent_model: str = DEFAULT_MODEL
_agent_provider: str = DEFAULT_PROVIDER


def get_model_info() -> Dict[str, str]:
    """Return the model and provider the agent was built with."""
    return {"model": _agent_model, "provider": _agent_provider}


def get_agent():
    """Return the initialized agent. Raises if initialize_agent() was not called."""
    if _agent is None:
        raise RuntimeError("Agent is not initialized. Call initialize_agent() at startup.")
    return _agent


async def initialize_agent() -> None:
    """Initialize the agent at service startup.

    Creates the checkpointer, builds the LLM, wires tools and middleware.
    Must be called once before any requests are processed.
    """
    global _agent, _agent_model, _agent_provider

    checkpointer = S3LazyCheckpointer(
        bucket=_config.s3_checkpoint_bucket,
        prefix=_config.s3_checkpoint_prefix,
        region=_config.s3_checkpoint_region,
    )

    model_params = get_system_prompt().model_params
    _agent_model = model_params.get("model", DEFAULT_MODEL)
    _agent_provider = _normalize_provider(model_params.get("model_provider", DEFAULT_PROVIDER))

    _agent = create_test_failure_agent(checkpointer=checkpointer)
    logger.info(f"Agent initialized | provider={_agent_provider} model={_agent_model}")