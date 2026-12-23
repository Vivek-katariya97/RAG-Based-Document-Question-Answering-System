"""Conversational, grounded question answering over a vector store."""

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.vectorstores import VectorStore

# The model is told to reply with exactly this when the context lacks the answer.
NO_ANSWER = "I don't know based on the provided documents."

ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You answer questions using ONLY the numbered context passages below.\n"
            "Rules:\n"
            "1. Use only facts stated in the context. Do not use outside knowledge.\n"
            "2. Cite the passages you used with their numbers, like [1] or [2][3].\n"
            f'3. If the context does not contain the answer, reply exactly: "{NO_ANSWER}"\n'
            "4. Be concise.\n\n"
            "Context:\n{context}",
        ),
        ("human", "{question}"),
    ]
)

CONDENSE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Rewrite the user's latest question as a standalone question that can be understood "
            "without the chat history. Resolve pronouns like 'it' or 'they'. "
            "Return only the rewritten question.",
        ),
        ("human", "Chat history:\n{history}\n\nLatest question: {question}"),
    ]
)


@dataclass
class Source:
    text: str
    source: str
    page: Optional[int]
    score: float


@dataclass
class Answer:
    answer: str
    sources: List[Source] = field(default_factory=list)
    refused: bool = False
    standalone_question: str = ""


def is_no_answer(text: str) -> bool:
    """True if the model gave the agreed refusal, with straight or curly apostrophes."""
    return NO_ANSWER.lower().rstrip(".") in text.lower().replace("\u2019", "'")


def format_context(sources: Sequence[Source]) -> str:
    blocks = []
    for i, s in enumerate(sources, start=1):
        location = s.source + (f", page {s.page}" if s.page else "")
        blocks.append(f"[{i}] ({location})\n{s.text}")
    return "\n\n".join(blocks)


class RAGPipeline:
    """retrieve -> relevance gate -> grounded answer, with optional chat history."""

    def __init__(
        self,
        store: VectorStore,
        llm: BaseChatModel,
        top_k: int = 4,
        min_relevance: float = 0.3,
    ):
        self.store = store
        self.llm = llm
        self.top_k = top_k
        self.min_relevance = min_relevance
        self._answer_chain = ANSWER_PROMPT | llm | StrOutputParser()
        self._condense_chain = CONDENSE_PROMPT | llm | StrOutputParser()

    def retrieve(self, question: str) -> List[Source]:
        """Top-k chunks by cosine similarity, dropping those below min_relevance."""
        results = self.store.similarity_search_with_score(question, k=self.top_k)
        sources = [
            Source(
                text=doc.page_content,
                source=doc.metadata.get("source", "unknown"),
                page=doc.metadata.get("page"),
                score=float(score),
            )
            for doc, score in results
            if score >= self.min_relevance
        ]
        return sorted(sources, key=lambda s: s.score, reverse=True)

    def condense(self, question: str, history: Sequence[Tuple[str, str]]) -> str:
        """Turn a follow-up like 'what about its limits?' into a standalone question."""
        if not history:
            return question
        transcript = "\n".join(f"{role}: {text}" for role, text in history[-6:])
        rewritten = self._condense_chain.invoke({"history": transcript, "question": question})
        return rewritten.strip() or question

    def ask(self, question: str, history: Sequence[Tuple[str, str]] = ()) -> Answer:
        standalone = self.condense(question, history)
        sources = self.retrieve(standalone)

        # Refuse before calling the LLM if nothing relevant was retrieved.
        if not sources:
            return Answer(answer=NO_ANSWER, refused=True, standalone_question=standalone)

        text = self._answer_chain.invoke(
            {"context": format_context(sources), "question": standalone}
        ).strip()
        refused = is_no_answer(text)
        return Answer(
            answer=text,
            sources=[] if refused else sources,
            refused=refused,
            standalone_question=standalone,
        )
