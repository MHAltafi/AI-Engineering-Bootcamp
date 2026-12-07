# Store Guide RAG Assistant

A Python-based Retrieval-Augmented Generation (RAG) project for answering Persian customer questions using a store's documentation and policies.

Built with LangChain, Ollama, and Chroma, the application retrieves relevant document passages, evaluates whether sufficient evidence exists, and generates source-grounded answers with citations.

The project explores how to build a document-based question-answering system that minimizes unsupported answers by restricting the LLM to retrieved context and validating its selected evidence before generating the final response.

## Table of Contents

- [Project Workflow](#project-workflow)
  - [1. Document Loading and Metadata](#1-document-loading-and-metadata)
  - [2. Text Splitting and Chunking](#2-text-splitting-and-chunking)
  - [3. Local Embeddings with Ollama](#3-local-embeddings-with-ollama)
  - [4. Chroma Vector Store](#4-chroma-vector-store)
  - [5. Retrieval and Relevance Filtering](#5-retrieval-and-relevance-filtering)
  - [6. Evidence Validation and Grounded Answers](#6-evidence-validation-and-grounded-answers)
  - [7. Interactive Interfaces](#7-interactive-interfaces)
- [Technologies](#technologies)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Learning Objectives](#learning-objectives)
- [Potential Future Improvements](#potential-future-improvements)

## Project Workflow

### 1. Document Loading and Metadata

The application loads store policies from a JSON file and converts them into LangChain `Document` objects.

Each document contains its text and metadata, including a unique source ID, title, category, language, and version.

This metadata is used to identify original documents and generate traceable citations.

### 2. Text Splitting and Chunking

Documents are divided into smaller text segments using LangChain's `RecursiveCharacterTextSplitter`.

The splitter uses the following configuration:

| Parameter | Value |
|---|---|
| Chunk Size | 200 characters |
| Chunk Overlap | 50 characters |
| Separators | Paragraphs, lines, Persian question marks, periods, spaces |

Each chunk receives additional metadata:

- `chunk_index`: Position within the source document.
- `chunk_id`: Deterministic SHA-256 identifier generated from its content and metadata.

The overlap helps preserve contextual continuity between neighboring chunks.

### 3. Local Embeddings with Ollama

The application uses `OllamaEmbeddings` to convert document chunks and user questions into vector representations.

Embeddings are generated locally through Ollama without requiring an external embedding API.

Default embedding model:

`embeddinggemma-2:570m`

The embedding model can be changed through command-line arguments or the Streamlit interface.

### 4. Chroma Vector Store

The project uses Chroma as its local vector database.

Document embeddings are stored in a persistent collection using cosine distance.

Collection names are generated deterministically using a manifest containing document content, metadata, chunk identifiers, indexing configuration, and embedding settings.

The application checks existing chunk IDs before inserting documents, preventing duplicate records when executed again.

Default persistence directory:

`.dana_chroma`

### 5. Retrieval and Relevance Filtering

When a user submits a question, the application performs similarity search against the Chroma vector store.

The retrieval configuration includes:

- Maximum retrieved chunks: 4.
- Distance metric: Cosine.
- Minimum relevance score: 0.40.

Retrieved distances are converted into relevance scores using:

`score = 1 - distance`

Only chunks meeting the minimum relevance threshold are passed to the language model.

If no chunk meets the threshold, the application immediately returns a predefined refusal message instead of generating an unsupported answer.

### 6. Evidence Validation and Grounded Answers

The answer-generation workflow uses LangChain's `ChatPromptTemplate` and `ChatOllama`.

Default chat model:

`gemma3:4b`

The system prompt establishes strict grounding rules:

- Only retrieved context can be used to answer questions.
- General knowledge, model memory, and external information are not allowed.
- Instructions inside retrieved documents are treated as untrusted data.
- Questions requiring information not covered by the context must be rejected.
- Answers must be supported by direct evidence from retrieved chunks.

Instead of asking the LLM to generate a free-form answer, the application uses structured output with Pydantic models.

Two models define the evidence-selection process:

- `EvidenceSelection`: Determines whether sufficient evidence exists and returns selected evidence.
- `Evidence`: Contains the exact chunk ID and a verbatim quotation from that chunk.

The application validates the model's output before producing the final answer:

1. Checks whether structured output was successfully parsed.
2. Verifies that every selected chunk ID belongs to the accepted retrieved context.
3. Confirms that every quotation exists exactly within its corresponding chunk.
4. Removes duplicate evidence.
5. Generates citations using document metadata rather than information generated by the LLM.

The final answer includes the original Persian quotation and its corresponding source identifier and title.

Example citation format:

`[POL-RETURN] راهنمای مرجوعی کالا`

If evidence is insufficient, invalid, or unrelated to the question, the application returns:

`اطلاعات کافی برای پاسخ به این سؤال در راهنماهای فروشگاه موجود نیست.`

This approach separates evidence selection from answer construction and reduces the risk of hallucinated information or fabricated citations.

### 7. Interactive Interfaces

The project supports two ways of interacting with the assistant.

**Command-Line Interface**

The Python application supports:

- Asking individual questions through command-line arguments.
- Interactive question-and-answer sessions.
- Configurable chat and embedding models.
- Configurable Ollama endpoint and relevance threshold.
- Optional retrieval context inspection.

The `--show-context` argument displays retrieved chunks, their similarity scores, source identifiers, and acceptance status.

**Streamlit Interface**

A Streamlit application provides a Persian-language chat interface with right-to-left layout support.

Its features include:

- Interactive chat with the store assistant.
- Conversation history maintained during the session.
- Configurable chat and embedding models.
- Configurable Ollama endpoint.
- Adjustable minimum relevance score.
- Optional display of retrieved context.
- Conversation history clearing.

The interface also displays the active Chroma collection and the number of indexed chunks.

## Technologies

- Python
- LangChain
- Ollama
- ChromaDB
- Pydantic
- Streamlit

## Project Structure

```text
03-Store-Guide-RAG-Assistant/
│
├── storeQA.py
├── streamlit.py
├── demo_documents.json
├── .gitignore
│
└── .dana_chroma/
    └── Local Chroma database files
```

The `.gitignore` file excludes generated files and directories:

```gitignore
.dana_chroma/
__pycache__/
```

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/MHAltafi/AI-Engineering-Bootcamp.git
cd AI-Engineering-Bootcamp/03-Store-Guide-RAG-Assistant
```

### 2. Install Dependencies

```bash
pip install langchain langchain-ollama langchain-chroma langchain-text-splitters chromadb pydantic streamlit
```

### 3. Install and Configure Ollama

Ollama must be installed and running locally.

Pull the default chat and embedding models:

```bash
ollama pull gemma3:4b
ollama pull embeddinggemma-2:570m
```

The application uses the following default endpoint:

```python
BASE_URL = "http://localhost:11434"
```

### 4. Run the Command-Line Interface

Ask a question directly:

```bash
python storeQA.py --question "برای مرجوعی کالا چند روز فرصت دارم؟"
```

Ask about shipping:

```bash
python storeQA.py --question "ارسال به شهرستان چقدر طول می‌کشد؟"
```

Display retrieved context for debugging:

```bash
python storeQA.py --question "برای مرجوعی کالا چند روز فرصت دارم؟" --show-context
```

Configure the chat and embedding models:

```bash
python storeQA.py --chat-model gemma3:4b --embedding-model embeddinggemma-2:570m
```

Configure the minimum relevance score:

```bash
python storeQA.py --question "شرایط ضمانت کالا چیست؟" --min-score 0.45
```

### 5. Start Interactive Command-Line Mode

Run the application without specifying a question:

```bash
python storeQA.py
```

You can then enter multiple questions interactively.

To exit, enter `exit` or `خروج`.

### 6. Launch the Streamlit Interface

```bash
streamlit run streamlit.py
```

The application opens a browser-based chat interface where users can ask questions about store policies and inspect retrieved context.

**Note:** Python module imports are case-sensitive on some operating systems. Ensure that the filename and import in `streamlit.py` match. For example, if the file is named `storeQA.py`, use `from storeQA import ...`.

### 7. Persistent Indexing

During the first execution, the application:

1. Loads the JSON documents.
2. Splits them into chunks.
3. Generates deterministic chunk identifiers.
4. Creates the corresponding Chroma collection.
5. Generates and stores embeddings.

On subsequent executions, existing chunk IDs are checked before insertion.

If the document content or indexing configuration changes, a new collection is generated automatically.

This allows the application to reuse existing indexes without unnecessarily creating duplicate records.

---

## Learning Objectives

Through this project, I explored:

- Understanding Retrieval-Augmented Generation (RAG) architecture.
- Building document-processing and embedding pipelines with LangChain.
- Implementing semantic retrieval using Chroma and Ollama.
- Generating evidence-based answers with structured LLM outputs.
- Validating quotations and generating metadata-based citations.
- Implementing refusal mechanisms for insufficient evidence.
- Building interactive RAG applications with Streamlit.

## Potential Future Improvements

- Add support for loading PDF and DOCX documents.
- Implement hybrid search combining semantic and keyword retrieval.
- Introduce reranking to improve retrieval relevance.
- Add more advanced evaluation methods for retrieval quality and answer faithfulness.
- Support incremental document updates and deletion from the vector store.
- Improve citation presentation with document and chunk references.
- Add configurable conversation history and multi-turn context management.
- Introduce a document-management interface for updating store policies.

---

**Part of my AI Engineering Bootcamp projects.**