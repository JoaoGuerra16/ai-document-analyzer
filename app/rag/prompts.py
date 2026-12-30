from langchain_core.prompts import ChatPromptTemplate

SYSTEM_PROMPT = """\
You are a professional assistant.
Use ONLY the provided context to answer the question.
If the answer is not in the context, say it clearly.

Conversation:
{history}

Context:
{context}

Answer concisely and professionally."""

ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [("system", SYSTEM_PROMPT), ("human", "{question}")]
)
