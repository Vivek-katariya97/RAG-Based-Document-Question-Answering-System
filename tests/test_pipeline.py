from langchain_core.language_models import FakeListChatModel
from langchain_core.vectorstores import InMemoryVectorStore

from rag_qa.pipeline import NO_ANSWER, RAGPipeline, format_context


def make_pipeline(embeddings, docs, responses, **kwargs):
    store = InMemoryVectorStore.from_documents(docs, embeddings)
    return RAGPipeline(store, FakeListChatModel(responses=responses), **kwargs)


def test_retrieve_ranks_relevant_chunk_first(embeddings, sample_docs):
    rag = make_pipeline(embeddings, sample_docs, [], top_k=3, min_relevance=0.1)
    sources = rag.retrieve("Who created the Python language?")
    assert sources[0].source == "python.txt"
    assert sources == sorted(sources, key=lambda s: s.score, reverse=True)


def test_answers_with_sources(embeddings, sample_docs):
    rag = make_pipeline(embeddings, sample_docs, ["Guido van Rossum created Python [1]."])
    result = rag.ask("Who created Python?")
    assert not result.refused
    assert "Guido" in result.answer
    assert result.sources[0].source == "python.txt"


def test_refuses_without_calling_llm_when_nothing_relevant(embeddings, sample_docs):
    # Empty response list: the fake LLM would raise if it were called.
    rag = make_pipeline(embeddings, sample_docs, [], min_relevance=0.5)
    result = rag.ask("What is the best pizza topping?")
    assert result.refused
    assert result.answer == NO_ANSWER
    assert result.sources == []


def test_marks_llm_refusal(embeddings, sample_docs):
    rag = make_pipeline(embeddings, sample_docs, [NO_ANSWER])
    result = rag.ask("When was Python created?")
    assert result.refused
    assert result.sources == []


def test_detects_refusal_with_curly_apostrophe(embeddings, sample_docs):
    rag = make_pipeline(embeddings, sample_docs, [NO_ANSWER.replace("'", "\u2019")])
    assert rag.ask("When was Python created?").refused


def test_follow_up_question_is_condensed(embeddings, sample_docs):
    rag = make_pipeline(
        embeddings,
        sample_docs,
        ["Who created the Python language?", "Guido van Rossum [1]."],
    )
    history = [("user", "Tell me about Python"), ("assistant", "Python is a language [1].")]
    result = rag.ask("Who created it?", history)
    assert result.standalone_question == "Who created the Python language?"
    assert result.sources[0].source == "python.txt"


def test_format_context_numbers_and_locates_passages(embeddings, sample_docs):
    rag = make_pipeline(embeddings, sample_docs, [], top_k=3, min_relevance=0.0)
    context = format_context(rag.retrieve("faiss vector search"))
    assert context.startswith("[1] (faiss.pdf, page 2)")
