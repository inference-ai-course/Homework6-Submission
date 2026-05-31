# Week 6 Homework Submission  
**MLE in GenAI – Function Calling for Agents**

**Author:** Wei Yang  
**Notebook:** `WeiYang-HW6-submmit.ipynb`

---

## Overview

This submission completes **Week 6: Function Calling for Agents** for the *MLE in GenAI* course.

The homework extends my **Week 3 voice agent** by adding **tool-augmented reasoning**, where the LLM can decide to call external functions via structured JSON output. The system routes these tool calls, executes them, and returns results to the user as spoken responses.

---

## Objectives Completed

This notebook implements all required Week 6 components:

### 1. Voice Agent Pipeline (from Week 3)
- **ASR:** Speech-to-text using OpenAI Whisper  
- **LLM:** Local inference using Ollama (OpenAI-compatible API)  
- **TTS:** Text-to-speech using OpenAI TTS  
- Maintains short conversation history for context

### 2. Tool Definitions
Two tools are implemented and exposed to the LLM:

- `calculate(expression: str)`  
  - Safely evaluates mathematical expressions  
- `search_arxiv(query: str)`  
  - Searches a document corpus backed by my **Week 5 SQLite chunk database**

### 3. Function Calling & Routing
- The LLM is instructed to either:
  - Respond normally in plain text, or  
  - Output a JSON object of the form:
    ```json
    { "function": "...", "arguments": {...} }
    ```
- A routing layer parses the JSON output and executes the corresponding tool.
- A fallback mechanism ensures correct tool usage when the LLM does not explicitly emit JSON but the query clearly requires a tool.

### 4. Logging & Evaluation
- The notebook includes logs demonstrating **multiple tool calls**, including:
  - Math queries routed to `calculate`
  - Research queries routed to `search_arxiv`
  - Normal conversational responses without tool use
- Logs are printed in both human-readable form and structured JSON.

### 5. API Demonstration (Optional)
- A FastAPI endpoint is included to demonstrate an end-to-end **voice interaction service**:

Audio → ASR → Tool-Augmented LLM → TTS → Audio

- The API code is defined directly in the notebook and is **not required to be deployed for grading**.

---

## Notebook Structure

| Step | Description |
|----|------------|
| 1–2 | Imports and configuration (keys via environment variables) |
| 3 | Conversation memory handling |
| 4 | ASR (speech-to-text) |
| 5 | TTS (text-to-speech) |
| 6 | Tool: `calculate` |
| 7 | Tool: `search_arxiv` (Week 5 SQLite DB) |
| 8 | Tool registry and JSON function-call parsing |
| 9 | LLM function-calling logic with fallback routing |
| 10 | Required logs demonstrating multiple tool calls |
| 11 | FastAPI voice endpoint |
| Final | Run instructions and summary |

---

## How to Run

1. Activate the correct environment:
 ```bash
 conda activate mle_genai

Ensure required services are available:

OPENAI_API_KEY is set as an environment variable

Ollama is running locally (e.g., ollama serve)

Model available: llama3:latest

Launch Jupyter and run the notebook:

jupyter notebook


Then open WeiYang-HW6-submmit.ipynb and Restart & Run All.

The notebook is designed to run end-to-end without modification.

Notes

No API keys are stored in the notebook.

The Week 5 SQLite database is reused for document search.

The FastAPI section is included for demonstration and future reuse; the notebook itself is the primary submission artifact.

Summary

This homework demonstrates a practical tool-augmented voice agent that combines speech processing, local LLM inference, structured function calling, and external tools. It illustrates how agents can reason about when to use tools and how to integrate them into a conversational system.

