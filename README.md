# RAG-Based Document Question Answering System

This project implements a Retrieval-Augmented Generation (RAG) system that answers user questions based strictly on the content of uploaded documents.

## What this project does
- Converts documents into embeddings for semantic search  
- Retrieves the most relevant chunks using similarity search  
- Uses prompt templates to generate grounded answers from retrieved context  
- Provides a simple interface to upload documents and ask questions interactively  

## Key design choices
- Chunk size tuning to balance context coverage and precision  
- Retrieval-first approach to minimize hallucinations  
- Prompt structure that restricts answers to provided document context  

## Why I built this
The goal of this project was to understand how document retrieval and LLM generation work together to produce accurate, explainable answers instead of free-form responses.

## Tech stack
- Large Language Models (LLMs)  
- Embeddings and vector similarity search  
- Prompt engineering  
- Python  

## Notes
This system focuses on correctness and relevance, making it suitable for document-heavy use cases such as knowledge bases, internal tools, and research assistants.
