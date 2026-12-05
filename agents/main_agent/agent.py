from ..general_utils import (
    load_model_env_details
)

from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

from agents.main_agent.utils import SYSTEM_PROMPT, COURSES_INSTRUCTIONS


API_KEY, BASE_URL, MODEL_NAME = load_model_env_details()

model = OpenAIChatModel(
    MODEL_NAME,
    provider=OpenAIProvider(
        base_url=BASE_URL,
        api_key=API_KEY,
    ),
)

agent = Agent(
    model,
    system_prompt=(
        SYSTEM_PROMPT
        + "\n\n# Инструкции по курсам\n"
        + COURSES_INSTRUCTIONS
    )
)