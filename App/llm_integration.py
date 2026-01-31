def create_qa_prompt(question, context_chunks):
    if not context_chunks:
        return None
    
    context = "\n\n".join([
        f"Context {i+1}:\n{chunk['text']}"
        for i, chunk in enumerate(context_chunks)
    ])
    
    prompt = f"""Answer the following question based on the provided context. 
If the context doesn't contain relevant information, say "I don't have enough information to answer this question."

Context:
{context}

Question: {question}

Answer:"""
    
    return prompt


def generate_answer(question, context_chunks):
    if not context_chunks:
        return "I couldn't find any relevant information to answer this question."
    
    prompt = create_qa_prompt(question, context_chunks)
    
    answer = f"Based on the documents, {context_chunks[0]['text'][:300]}..."
    
    return answer


def format_answer_with_sources(answer, sources):
    formatted = f"{answer}\n\n"
    
    if sources:
        formatted += "Sources:\n"
        for i, source in enumerate(sources, 1):
            formatted += f"{i}. Score: {source['score']:.3f}\n"
    
    return formatted
