from typing import AsyncGenerator, Iterator, List, Dict, Optional

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_groq import ChatGroq
#from langchain_ollama import ChatOllama
from loguru import logger

from app.core.config import settings

"""LLM service  wraps Groq via LangChain for both regular and streaming responses."""

_RAG_SYSTEM_PROMPT = (
    "Answer the user's question using only the retrieved context below. "
    "Cite factual claims with the exact source label shown in the context, "
    "for example [source: Tesla.txt; chunk: 3]. "
    "Use chat history only to understand the conversation, not as evidence. "
    "If the context does not contain enough evidence, say "
    '"I don\'t have enough information to answer this question."\n\n'
    "Context:\n{context}"
)

_CHAT_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", _RAG_SYSTEM_PROMPT),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{question}"),
    ]
)

'''if __name__ == "__main__":
    # To run this: python -m app.services.llm
    print("--- Chat Prompt Template ---")
    print(_CHAT_PROMPT)
    
    # Optional: see it formatted
    print("\n--- Formatted Example ---")
    example = _CHAT_PROMPT.invoke({
        "context": "This is a sample context.",
        "question": "What is the answer?",
        "history": []
    })
    print(example)'''

class LLMService:
    """Calls a Groq-hosted LLM with full and streaming response modes."""

    def __init__(self) -> None:
        logger.info(f"Initialising LLM Service — model: {settings.LLM_MODEL}")
        self.llm = ChatGroq(
            model=settings.LLM_MODEL,
            temperature=settings.LLM_TEMPERATURE,
            max_tokens=settings.LLM_MAX_TOKENS,
            groq_api_key=settings.GROQ_API_KEY,
        )
        
        '''self.llm = ChatOllama(
                model=settings.LLM_MODEL,   
                base_url="http://127.0.0.1:11434",
                temperature=settings.LLM_TEMPERATURE,)'''
        
        self.prompt_template = _CHAT_PROMPT

    #Helpers 

    def _format_history(self, history: List[Dict[str, str]] | None) -> List:
        """Convert list of dicts to LangChain message objects."""
        messages = []
        if not history:
            return messages
        
        for msg in history:
            role = msg.get("role")
            content = msg.get("content")
            if role == "user":
                messages.append(HumanMessage(content=content))
            elif role == "assistant":
                messages.append(AIMessage(content=content))
            elif role == "system":
                messages.append(SystemMessage(content=content))
        return messages

    def _build_prompt(self, query: str, context: str, history: List[Dict[str, str]] | None = None):
        return self.prompt_template.invoke({
            "context": context,
            "question": query,
            "history": self._format_history(history)
        })

    #Public API

    def call_llm(self, query: str, context: str, history: List[Dict[str, str]] | None = None) -> str:
        """Return a complete (non-streaming) LLM response."""
        logger.info(f"Calling LLM — query: '{query}'")
        try:
            prompt = self._build_prompt(query, context, history)
            logger.debug(f"Full Prompt:\n{prompt}")
            response = self.llm.invoke(prompt)
            answer: str = response.content if hasattr(response, "content") else str(response)
            logger.info("LLM response generated successfully")
            return answer
        except Exception as exc:
            logger.error(f"Error calling LLM: {exc}")
            raise

    def call_llm_streaming(self, query: str, context: str, history: List[Dict[str, str]] | None = None) -> Iterator[str]:
        """Yield LLM response tokens synchronously."""
        logger.info(f"Calling LLM (streaming) — query: '{query}'")
        try:
            prompt = self._build_prompt(query, context, history)
            logger.debug(f"Full Prompt:\n{prompt}")
            for chunk in self.llm.stream(prompt):
                if chunk.content:
                    yield chunk.content
            logger.info("LLM streaming response completed")
        except Exception as exc:
            logger.error(f"Error calling LLM (streaming): {exc}")
            raise

    async def call_llm_streaming_async(
        self, query: str, context: str, history: List[Dict[str, str]] | None = None
    ) -> AsyncGenerator[str, None]:
        """Yield LLM response tokens in an async context."""
        logger.info(f"Calling LLM (async streaming) — query: '{query}'")
        try:
            prompt = self._build_prompt(query, context, history)
            #Explicitly print to stdout for user visibility
            '''print("\n" + "="*10)
            print("FULL PROMPT SENT TO LLM:")
            print(prompt)
            print("="*10 + "\n")'''
            
            logger.debug(f"Full Prompt:\n{prompt}")
            for chunk in self.llm.stream(prompt):
                if chunk.content:
                    yield chunk.content
            logger.info("LLM async streaming response completed")
        except Exception as exc:
            logger.error(f"Error calling LLM (async streaming): {exc}")
            raise
