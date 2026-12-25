

\# 🧠 Deep RAG Engine



An advanced Retrieval-Augmented Generation (RAG) platform for intelligent document understanding, semantic retrieval, and evidence-based question answering.



!\[Python](https://img.shields.io/badge/Python-3.12-blue)

!\[FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688)

!\[Streamlit](https://img.shields.io/badge/Streamlit-Frontend-FF4B4B)

!\[FAISS](https://img.shields.io/badge/FAISS-Vector\_Search-orange)

!\[Gemini](https://img.shields.io/badge/Gemini-Generative\_AI-blue)

!\[Render](https://img.shields.io/badge/Render-Deployed-success)



\## 🌐 Live Demo



\- \*\*Application:\*\* https://deep-rag-engine1.streamlit.app/

\- \*\*Backend:\*\* https://deep-rag-engine-1.onrender.com/

\- \*\*Cloud deployment branch:\*\* `cloud-optimization`



Demo access may be restricted to authorized users.



\## 📖 Project Overview



Deep RAG Engine is an end-to-end document intelligence system that enables users to upload documents, retrieve relevant information, and generate context-aware answers supported by source citations.



Unlike conventional chatbots that rely solely on pretrained knowledge, Deep RAG Engine retrieves relevant information from indexed documents before generating responses.



The system integrates semantic search, keyword-based retrieval, intelligent document chunking, query rewriting, citation validation, and claim-level grounding verification within a modular architecture.



\## 🎯 Project Objectives



\- Enable intelligent interaction with unstructured documents.

\- Improve retrieval through semantic and keyword-based search.

\- Reduce unsupported AI-generated responses.

\- Provide transparent answers with source citations.

\- Detect duplicate documents and avoid redundant indexing.

\- Support lightweight and cost-efficient cloud deployment.



\## ✨ Key Features



\### Document Intelligence



\- PDF, DOCX, and TXT document support.

\- Automated text extraction and preprocessing.

\- Sentence-aware document chunking.

\- Overlapping context preservation.

\- File-level and content-level duplicate detection.



\### Advanced Retrieval



\- Dense vector embeddings.

\- FAISS similarity search.

\- BM25 keyword retrieval.

\- Hybrid retrieval using Reciprocal Rank Fusion (RRF).

\- Intelligent query rewriting.

\- Optional Cross-Encoder reranking in local mode.



\### Answer Generation and Validation



\- Gemini-powered answer generation.

\- Context-aware question answering.

\- Source citations with document and page references.

\- Citation normalization and structural validation.

\- Claim-level grounding verification.

\- Abstention when sufficient supporting evidence is unavailable.



\### Interactive Dashboard



\- Document upload and indexing.

\- Chat-based document interaction.

\- Configurable retrieval settings.

\- Supporting evidence visualization.

\- Citation and grounding analytics.

\- Document statistics.

\- Index saving and restoration.



\## 🏗️ System Architecture



```mermaid

flowchart TD

&#x20;   A\[User] --> B\[Streamlit Frontend]

&#x20;   B --> C\[FastAPI Backend]



&#x20;   C --> D\[Document Upload]

&#x20;   D --> E\[Text Extraction]

&#x20;   E --> F\[Text Cleaning]

&#x20;   F --> G\[Intelligent Chunking]

&#x20;   G --> H\[Embedding Generation]



&#x20;   H --> I\[FAISS Vector Index]

&#x20;   G --> J\[BM25 Keyword Index]



&#x20;   C --> K\[User Query]

&#x20;   K --> L\[Query Rewriting]



&#x20;   L --> M\[Semantic Retrieval]

&#x20;   L --> N\[Keyword Retrieval]



&#x20;   I --> M

&#x20;   J --> N



&#x20;   M --> O\[Hybrid Retrieval - RRF]

&#x20;   N --> O



&#x20;   O --> P\[Optional Local Reranking]

&#x20;   P --> Q\[Context Construction]



&#x20;   Q --> R\[Gemini LLM]

&#x20;   R --> S\[Citation Validation]

&#x20;   S --> T\[Grounding Verification]

&#x20;   T --> U\[Answer with Supporting Evidence]

&#x20;   U --> B

```



\## 🛠️ Technology Stack



| Category | Technologies |

|---|---|

| Programming Language | Python |

| Document Processing | PyMuPDF, python-docx |

| Data Processing | NumPy, Pandas |

| Local Embeddings | Sentence Transformers, MiniLM |

| Cloud Embeddings | Gemini Embedding API |

| Vector Search | FAISS |

| Keyword Search | BM25 |

| Hybrid Retrieval | Reciprocal Rank Fusion |

| Local Reranking | Cross-Encoder |

| Generative AI | Google Gemini API |

| Backend | FastAPI, Uvicorn |

| Frontend | Streamlit |

| Visualization | Plotly |

| Version Control | Git, GitHub |

| Cloud Hosting | Render, Streamlit Community Cloud |



\## 📂 Project Structure



```text

Deep-RAG-Engine/

│

├── backend/

│   ├── main.py

│   ├── config.py

│   ├── schemas.py

│   ├── routes/

│   └── services/

│

├── core/

│   ├── document\_loader.py

│   ├── text\_cleaner.py

│   ├── chunking.py

│   ├── smart\_chunking.py

│   ├── embeddings.py

│   ├── vector\_store.py

│   ├── keyword\_search.py

│   ├── hybrid\_search.py

│   ├── retriever.py

│   ├── reranker.py

│   ├── query\_rewriter.py

│   ├── relevance\_filter.py

│   ├── duplicate\_detector.py

│   ├── citation\_validator.py

│   ├── citation\_normalizer.py

│   ├── grounding\_validator.py

│   ├── llm.py

│   └── rag\_pipeline.py

│

├── frontend/

│   ├── app.py

│   ├── api\_client.py

│   └── styles.css

│

├── evaluation/

├── tests/

├── requirements.txt

├── requirements-dev.txt

├── .gitignore

└── README.md

```



\## ⚙️ How It Works



\### 1. Document Ingestion



Uploaded documents are processed to extract textual content and preserve source metadata.



\### 2. Intelligent Chunking



Extracted text is cleaned and divided into overlapping, sentence-aware chunks to preserve contextual information.



\### 3. Embedding and Indexing



Document chunks are converted into dense numerical embeddings and indexed using FAISS. A BM25 keyword index is maintained alongside the vector index.



\### 4. Query Processing



User questions are rewritten when appropriate to improve retrieval while preserving the original intent.



\### 5. Hybrid Retrieval



Semantic and keyword search results are combined using Reciprocal Rank Fusion. Optional Cross-Encoder reranking is available in local mode.



\### 6. Answer Generation



Retrieved document excerpts are supplied to Gemini to generate context-aware answers.



\### 7. Response Validation



Generated answers undergo citation validation and claim-level grounding verification before being presented to the user.



\## 🚀 Local and Cloud Execution Modes



| Feature | Local Mode | Cloud Mode |

|---|---|---|

| Embeddings | Sentence Transformers | Gemini API |

| Embedding Dimension | 384 | 768 |

| Vector Search | FAISS | FAISS |

| Keyword Search | BM25 | BM25 |

| Hybrid Retrieval | Enabled | Enabled |

| Cross-Encoder Reranking | Enabled | Disabled |

| Query Rewriting | Enabled | Enabled |

| Citation Validation | Enabled | Enabled |

| Grounding Verification | Enabled | Enabled |

| Backend Upload Limit | 20 MB | 5 MB |



The cloud configuration replaces resource-intensive local embedding models with API-based embeddings, allowing the application to operate on resource-constrained hosting infrastructure.



Local and cloud embedding indexes are maintained separately because their embedding dimensions and models differ.



\## 📈 Cloud Optimization



The original application used locally hosted embedding and reranking models, which increased memory consumption.



To support free-tier cloud deployment:



\- Replaced local embeddings with Gemini API embeddings.

\- Disabled Cross-Encoder reranking in cloud mode.

\- Removed heavyweight deep learning dependencies from cloud requirements.

\- Introduced lazy loading for local models.

\- Limited cloud document and index capacity.

\- Restricted numerical computation threads.

\- Implemented shared-token backend authentication.



\### Observed Local Memory Readings



| Measurement | Memory |

|---|---:|

| Original pipeline after retrieval | 735.89 MiB |

| Optimized cloud-mode initialization | 119.04 MiB |



These measurements represent different workload stages and are not a controlled peak-memory benchmark.



The optimized application successfully completed live document indexing and question answering on a Render instance with a 512 MB memory limit.



\## 🔌 REST API Endpoints



| Method | Endpoint | Description |

|---|---|---|

| GET | `/` | API information |

| GET | `/health` | Health status |

| POST | `/documents/upload` | Upload and index documents |

| GET | `/documents` | Retrieve indexed documents |

| GET | `/documents/statistics` | Retrieve document statistics |

| POST | `/query` | Document question answering |

| POST | `/index/save` | Save document index |

| POST | `/index/load` | Restore document index |



Cloud-mode protected endpoints require an API authentication token.



\## 💻 Installation and Setup



\### Prerequisites



\- Python 3.12

\- Git

\- Gemini API key



\### 1. Clone the Repository



```bash

git clone https://github.com/DevaHarshini677/Deep-RAG-Engine.git

cd Deep-RAG-Engine

git checkout cloud-optimization

```



\### 2. Create a Virtual Environment



```powershell

python -m venv venv

.\\venv\\Scripts\\Activate.ps1

```



\### 3. Install Dependencies



For lightweight cloud mode:



```bash

pip install -r requirements.txt

```



For local development with embedding and reranking models:



```bash

pip install -r requirements-dev.txt

```



\### 4. Configure Environment Variables



Create a `.env` file in the project root.



```env

GEMINI\_API\_KEY=your\_gemini\_api\_key

GEMINI\_MODEL=gemini-3.5-flash-lite

GEMINI\_EMBEDDING\_MODEL=gemini-embedding-001

DEEP\_RAG\_MODE=cloud

DEEP\_RAG\_API\_TOKEN=your\_private\_api\_token

```



Generate a secure API token:



```bash

python -c "import secrets; print(secrets.token\_hex(32))"

```



Never commit API keys, authentication tokens, uploaded documents, or generated indexes to GitHub.



\### 5. Start the Backend



```bash

python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000

```



\### 6. Start the Frontend



Open a second terminal, activate the virtual environment, and configure the same API token used by the backend.



```powershell

$env:DEEP\_RAG\_MODE = "cloud"

$env:DEEP\_RAG\_API\_TOKEN = "your\_private\_api\_token"

$env:DEEP\_RAG\_API\_URL = "http://127.0.0.1:8000"

```



```bash

python -m streamlit run frontend/app.py --server.maxUploadSize 5

```



Open:



```text

http://localhost:8501

```



\## 🧪 Testing and Functional Validation



The project includes tests covering:



\- Document loading and preprocessing.

\- Document chunking.

\- Embedding generation.

\- Semantic and hybrid retrieval.

\- Duplicate detection.

\- Citation validation.

\- Grounding verification.

\- Backend API functionality.

\- Index persistence.

\- Frontend API integration.



\### Live Deployment Results



| Functionality | Result |

|---|---|

| Backend connectivity | Passed |

| PDF document upload | Passed |

| Document indexing | Passed |

| Question answering | Passed |

| Source citations | Passed |

| Grounding validation | Passed |

| Index saving | Passed |

| Tested answer grounding score | 100% |

| Tested answer citation validity | 100% |



The reported scores apply to the observed demonstration answers and do not represent overall model accuracy or a complete evaluation benchmark.



\## ☁️ Cloud Deployment



The application follows a separated frontend-backend deployment architecture.



```mermaid

flowchart LR

&#x20;   A\[User Browser] --> B\[Streamlit Community Cloud]

&#x20;   B --> C\[FastAPI on Render]

&#x20;   C --> D\[Document Processing]

&#x20;   C --> E\[FAISS and BM25]

&#x20;   C --> F\[Gemini API]

&#x20;   F --> C

&#x20;   C --> B

```



\- \*\*Frontend:\*\* Streamlit Community Cloud

\- \*\*Backend:\*\* Render Free Web Service

\- \*\*Deployment branch:\*\* cloud-optimization

\- \*\*Backend memory limit:\*\* 512 MB



\## 🔐 Security and Privacy



\- API credentials are managed through environment variables.

\- Cloud backend endpoints use shared-token authentication.

\- Sensitive configuration files are excluded from version control.

\- Uploaded document content and indexes are excluded from Git.

\- Document excerpts and queries may be transmitted to Gemini.

\- Saved indexes contain extracted document content without encryption.



The current implementation is intended for controlled portfolio demonstrations rather than public multi-tenant production workloads.



\## ⚠️ Limitations



\- Free hosting instances may experience cold-start delays.

\- Free Render storage is temporary.

\- Cloud mode supports a maximum of 200 chunks per document and 1,000 indexed chunks overall.

\- Scanned PDFs requiring OCR are not currently supported.

\- Cloud mode disables local Cross-Encoder reranking.

\- Gemini API availability and quota limits affect response generation.

\- Automated grounding verification does not guarantee factual correctness.

\- Actual peak cloud memory utilization has not been independently measured.



\## 🔮 Future Enhancements



\- OCR-based scanned document processing.

\- Multilingual document intelligence.

\- Persistent cloud vector storage.

\- User-specific document collections.

\- Role-based authentication.

\- Expanded retrieval and answer-quality evaluation.



\## 👩‍💻 Author



\*\*Deva Harshini Gutta\*\*



B.Tech – Data Science



Vignan Foundation for Science, Technology \& Research



\- GitHub: https://github.com/DevaHarshini677



\## 🙏 Acknowledgements



This project draws architectural inspiration from modern Retrieval-Augmented Generation systems, including RAGFlow.



Deep RAG Engine is implemented as a modular Python-based document intelligence application using open-source retrieval libraries and the Gemini API.



