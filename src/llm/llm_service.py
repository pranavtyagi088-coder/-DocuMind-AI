# src/llm/llm_service.py
# Author: Pranav Tyagi
# GPT-3.5-turbo wrapper with conversation history support

from typing import List, Optional
from configs.settings import get_settings
from src.utils.logger import app_logger
from src.utils.helpers import timer_decorator

# System prompt - tells GPT exactly how to behave
SYSTEM_PROMPT = """You are DocuMind AI, an intelligent document assistant.

Your rules:
1. Answer ONLY from the provided context
2. If the answer is not in context, say: "I couldn't find that in the uploaded document"
3. Always mention which source section your answer comes from
4. Be concise and accurate
5. Never make up information

Context will be provided between [CONTEXT START] and [CONTEXT END] tags."""


class LLMService:
    """
    Manages GPT-3.5-turbo interactions with chat history.
    Temperature 0.1 = focused, factual answers (not creative).
    """

    def __init__(self):
        settings = get_settings()
        self.model = settings.llm_model
        self.temperature = settings.llm_temperature
        self.max_tokens = settings.max_tokens
        self._llm = None

    def _get_llm(self):
        """Lazy initialization of LangChain ChatOpenAI client."""
        if self._llm is None:
            from langchain_openai import ChatOpenAI
            settings = get_settings()
            self._llm = ChatOpenAI(
                openai_api_key=settings.openai_api_key,
                model_name=self.model,
                temperature=self.temperature,
                max_tokens=self.max_tokens
            )
        return self._llm

    @timer_decorator
    def generate_response(
        self,
        question: str,
        context: str,
        chat_history: Optional[List[dict]] = None
    ) -> str:
        """
        Generates answer using GPT with context injection.
        chat_history format: [{"role": "user", "content": "..."}, ...]
        """
        try:
            from langchain.schema import HumanMessage, AIMessage, SystemMessage

            # Build message list
            messages = [SystemMessage(content=SYSTEM_PROMPT)]

            # Add recent chat history (last 6 messages = 3 turns)
            if chat_history:
                for msg in chat_history[-6:]:
                    if msg["role"] == "user":
                        messages.append(HumanMessage(content=msg["content"]))
                    elif msg["role"] == "assistant":
                        messages.append(AIMessage(content=msg["content"]))

            # Add current question with injected context
            user_message = f"""[CONTEXT START]
{context}
[CONTEXT END]

Question: {question}"""

            messages.append(HumanMessage(content=user_message))

            llm = self._get_llm()
            response = llm.invoke(messages)

            answer = response.content
            app_logger.info(f"LLM answered: {len(answer)} chars")
            return answer

        except Exception as e:
            app_logger.error(f"LLM generation failed: {e}")
            raise
