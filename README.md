Policy Q&A Assistant
An AI assistant that answers questions about a motor insurance policy using only the policy
document. It cites page numbers, and replies "Not found in the policy documents" when the
answer isn't there.
Built as a learning project to practise RAG, LangGraph, FastAPI and Docker.
<img width="908" height="443" alt="AWS_Deployment" src="https://github.com/user-attachments/assets/b342796d-ad0a-4b2d-bae8-2e41e1303c21" />

How it works
1. The policy PDF is split into chunks and stored in a Chroma vector database.
2. For each question, the most relevant chunks are retrieved.
3. An LLM (gpt-4o-mini) writes an answer from those chunks only.
4. A LangGraph step checks the answer is supported, and retries with a wider search if
not.

Tech stack
Python, LangChain, LangGraph, Chroma, OpenAI API, FastAPI, React, TypeScript, Docker,
GitHub Actions

Run it
1. Download the motor insurance policy booklet from Aviva's website and save it in the
documents/ folder.
2. Set your OpenAI key as OPENAI_API_KEY .
3. Build and run with Docker:

docker build -t policy-api .
docker run -p 8000:8000 -e OPENAI_API_KEY=$OPENAI_API_KEY policy-api
4. Open http://127.0.0.1:8000/docs to try it.
The optional chat page is in frontend/ ( npm install , then npm run dev ).

Tests

pytest -q
Every push runs linting, tests and a Docker build through GitHub Actions.
