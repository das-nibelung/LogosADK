# Logos ADK — Capabilities Reference

This document is a high-level reference for the main capabilities exposed by Logos ADK.
It is intended as a map of the framework surface area rather than a full API specification.

## Table of Contents

1. [Agents](#1-agents)
2. [Tools](#2-tools)
3. [Memory](#3-memory)
4. [Guardrails](#4-guardrails)
5. [RAG](#5-rag)
6. [Workflows](#6-workflows)
7. [Teams](#7-teams)
8. [Providers](#8-providers)
9. [Security](#9-security)
10. [Reliability](#10-reliability)
11. [Observability](#11-observability)
12. [Caching](#12-caching)
13. [Budgeting](#13-budgeting)
14. [Learning](#14-learning)
15. [Events](#15-events)
16. [MCP](#16-mcp)
17. [CLI](#17-cli)
18. [YAML Configuration](#18-yaml-configuration)
19. [Appendices](#19-appendices)

---

## 1. Agents

### Creating an agent

```python
from logos_adk import Agent

agent = Agent("assistant", model="gpt-5.4", system="You are helpful.")

agent = (
    Agent("assistant", model="gpt-5.4")
    .system("You are helpful.")
    .role("Assistant", goal="Help users", backstory="You are experienced.")
    .tools([tool1, tool2])
    .memory(SessionMemory(...))
    .observe(ConsoleExporter())
)
```

### Common `Agent` methods

| Method | Parameters | Description |
|--------|------------|-------------|
| `.model(model)` | `str | Provider` | Set a model or provider instance |
| `.system(prompt)` | `str` | Set the system prompt |
| `.role(role, goal, backstory)` | `str, str, str` | Attach crew-style metadata |
| `.goal(goal)` | `str` | Set the goal |
| `.backstory(backstory)` | `str` | Set the backstory |
| `.tools(tools)` | `list[Tool] | Toolkit` | Attach tools |
| `.artifact_sandbox(root)` | `str` | Set the artifact sandbox root |
| `.mcp(source)` | `str | MCPClient` | Connect an MCP server |
| `.memory(*memories)` | `Memory` | Attach memory backends |
| `.observe(*exporters)` | `Exporter` | Attach observability exporters |
| `.state_backend(store)` | `StateStore` | Configure persistent state |
| `.session_cache(max)` | `int` | Cache session state |
| `.security(...)` | various | Configure security controls |
| `.reliability(...)` | various | Configure retry and timeout behavior |
| `.self_qa(...)` | various | Configure self-check behavior |
| `.fallback(*models)` | `Any` | Configure fallback models |
| `.cost_aware_routing(...)` | various | Route by budget or cost |
| `.budget(...)` | various | Set spend limits |
| `.spend_ledger(ledger)` | `SpendLedger` | Track spending |
| `.model_routing_learning(engine)` | `Any` | Attach model-routing learning |
| `.tool_workflow_learning(engine)` | `Any` | Attach tool/workflow learning |
| `.temporal_autonomy()` | none | Attach temporal tools |
| `.subscribe_topic(...)` | various | Subscribe to events |
| `.on_event(event, handler)` | `str, Any` | Register an event handler |
| `.input_guardrail(guard)` | `Guardrail` | Apply input validation |
| `.output_guardrail(guard)` | `Guardrail` | Apply output validation |
| `.knowledge(kb, mode, limit)` | `KnowledgeBase, str, int` | Attach a knowledge base |

### Running an agent

```python
response = await agent.run("prompt")
print(response.content)

async for chunk in agent.stream("prompt"):
    print(chunk.text)

response = await agent.run("prompt", session_id="user-123")

response = await agent.run(
    "prompt",
    session_id="user-123",
    _trace_id="trace-456",
    _workspace_id="ws-789",
)
```

### `AgentConfig` fields

The main configuration surface includes:

- identity: `name`, `agent_class`, `agent_module`, `agent_factory`
- model/provider selection: `model`, `provider`
- prompting: `system_prompt`, `role`, `goal`, `backstory`
- capabilities: `tools`, `memories`, `mcp_servers`, `observers`
- validation: `output_schema`, `input_guardrails`, `output_guardrails`
- runtime hooks: `event_handlers`, `cache_backend`, `knowledge_base`
- operator subsystems: `learning`, `scaling`, `state`, `security`, `reliability`, `routing`, `self_qa`
- metadata: `metadata`, `disabled_tools`

---

## 2. Tools

### Creating tools

```python
from logos_adk import Toolkit, tool

@tool
async def search(query: str, limit: int = 10) -> str:
    """Search for information."""
    return f"Results for: {query}"

class SearchToolkit(Toolkit):
    def get_tools(self):
        return [search, analyze, summarize]

agent.tools([search])
agent.tools(SearchToolkit())
```

### Tool parameters

```python
@tool(
    name="custom_name",
    description="Description shown to the model",
    tags=["search", "info"],
)
async def my_tool(param: str) -> str:
    ...
```

### Built-in toolkits

```python
from logos_adk import ArtifactToolkit, TemporalToolkit

agent.tools(ArtifactToolkit(root="/artifacts"))
agent.temporal_autonomy()
```

Built-in tool families include:

- artifact tools for file output and artifact storage
- temporal tools for scheduling and cancellation
- CLI-backed tools exposed through the public API

---

## 3. Memory

### `SessionMemory`

```python
from logos_adk import SessionMemory

session = SessionMemory(strategy="sliding_window", max_messages=20)
session = SessionMemory(strategy="summarize", max_messages=50, summary_interval=10)
session = SessionMemory(strategy="token_limit", max_tokens=16000)
```

### `LongTermMemory`

```python
from logos_adk import LongTermMemory
from logos_adk.memory import SQLiteBackend

long_term = LongTermMemory(
    backend=SQLiteBackend("memory.db"),
    retrieval="hybrid",
    limit=5,
    embed_model="sentence-transformers/all-MiniLM-L6-v2",
)
```

### `SharedMemory`

```python
from logos_adk import SharedMemory

shared = SharedMemory(backend=SQLiteBackend("shared.db"), scope="workspace")
```

### Memory backends

- `InMemoryBackend` for tests and local development
- `SQLiteBackend` for local persistent storage
- `PostgreSQLBackend` for shared or production storage
- `ShardedMemoryBackend` for partitioned storage

---

## 4. Guardrails

### Guard types

```python
from logos_adk.guardrails import (
    ContentFilter,
    RegexGuard,
    MaxLengthGuard,
    KeywordGuard,
    ToxicityGuard,
    ContentModerationGuard,
    HallucinationGuard,
)
```

### Typical usage

```python
agent = (
    Agent("assistant", model="gpt-5.4")
    .input_guardrail(
        ContentFilter(blocked=["spam", "abuse"]),
        MaxLengthGuard(max_chars=5000),
    )
    .output_guardrail(
        ToxicityGuard(threshold=2),
        ContentFilter(blocked=["competitor"]),
    )
)
```

### What the guardrail layer covers

- content blocking and keyword-based filtering
- pattern checks with regex
- input and output length caps
- toxicity and moderation checks
- hallucination-oriented validation hooks

---

## 5. RAG

### Document loaders

Examples include:

- `TextLoader`
- `MarkdownLoader`
- `PDFLoader`

### Splitters

Examples include:

- `RecursiveCharacterSplitter`
- configurable chunk size and overlap

### Vector stores

Examples include:

- `InMemoryVectorStore`
- `SQLiteVectorStore`
- PostgreSQL-backed stores where configured

### `KnowledgeBase`

```python
from logos_adk import KnowledgeBase
from logos_adk.rag import RecursiveCharacterSplitter, SQLiteVectorStore

splitter = RecursiveCharacterSplitter(chunk_size=500, chunk_overlap=50)
store = SQLiteVectorStore("rag.db")

kb = KnowledgeBase(
    store=store,
    embed_fn=your_embedding_function,
    splitter=splitter,
)
```

### RAG tool

```python
from logos_adk import rag_tool

agent.tools([rag_tool(kb, limit=5)])
```

### RAG modes

- `memory` to inject retrieved context directly
- `tool` to expose retrieval as an explicit tool call

---

## 6. Workflows

### Graph

```python
from logos_adk import AgentStep, FunctionStep, Graph

graph = Graph("workflow", max_visits=10)
graph.node(AgentStep("analyze", analyst))
graph.node(AgentStep("write", writer))
graph.node(FunctionStep("save", save_function))

graph.edge("analyze", "write", label="ready")
graph.edge("write", "save", when=lambda ctx: ctx["approved"])
graph.edge("write", "analyze", when=lambda ctx: not ctx["approved"])

graph.entrypoint("analyze")
graph.terminal("save")
```

### Pipeline

```python
from logos_adk import Pipeline

pipeline = Pipeline("pipeline", timeout=120.0)
pipeline.step(agent1, name="step1")
pipeline.function(process_fn, name="step2")
pipeline.parallel(agent2, agent3, name="parallel")
pipeline.conditional(lambda ctx: ctx["score"] > 0.8, then=agent_yes, else_=agent_no)
pipeline.loop(agent, until=lambda ctx: ctx["done"], max_iterations=5)
pipeline.approval(name="approval", message="Approve?")
```

### Step types

Common step styles include:

- agent steps
- function steps
- approval steps
- conditional and loop constructs
- parallel sections

---

## 7. Teams

### `Team`

```python
from logos_adk import Agent, Team

team = Team(
    "content-team",
    agents=[researcher, writer, editor],
    orchestrator="researcher",
    topology="mesh",
)
```

### `CrewProcess`

```python
from logos_adk import CrewProcess, CrewTask

tasks = [
    CrewTask(name="research", description="Research the topic", role="researcher"),
    CrewTask(name="write", description="Write the article", role="writer", depends_on=["research"]),
]

crew = CrewProcess(name="content-crew", team=team, tasks=tasks, process="sequential")
```

### Process modes

- `sequential`
- `hierarchical`

### Topologies

Common routing topologies include:

- mesh
- hub-and-spoke
- custom team coordination layers

---

## 8. Providers

### `OpenAIProvider`

Use a current OpenAI model string such as `gpt-5.4`, or pass a configured provider instance.

### `OpenAICompatibleProvider`

Use this for OpenAI-compatible APIs such as:

- Ollama
- LM Studio
- vLLM
- similar compatible endpoints

### `AnthropicProvider`

Use a current Anthropic model string such as `claude-sonnet-4-6`.

### `GeminiProvider`

Use a current Gemini model string such as `gemini-2.5-pro`.

### `MockProvider`

Use the mock provider in tests or deterministic local scenarios.

### Auto-registration

Provider resolution can be inferred from model naming patterns. If you want full control, pass an explicit provider instance instead of a string model name.

---

## 9. Security

### `InputValidator`

Validates prompt length, null bytes, and other input constraints.

### `PromptShield`

Applies prompt-injection-oriented screening and rule-based checks.

### `PIIDetector`

Detects and optionally blocks or redacts sensitive fields.

### `AuditLogger`

Records security-relevant actions and can redact PII in stored logs.

### `RateLimiter`

Supports request throttling and control over abusive traffic.

### `SecurityConfig`

Security config combines:

- input validation
- prompt shielding
- PII detection
- audit logging
- rate limiting

---

## 10. Reliability

### `RetryPolicy`

Controls retry count, backoff policy, and retry timing.

### `CircuitBreaker`

Protects providers or subsystems after repeated failures.

### `ProviderHealth`

Tracks provider status and contributes to failover decisions.

### `ReliabilityConfig`

Reliability config combines:

- retries
- provider timeouts
- circuit breaker thresholds
- fallback models

---

## 11. Observability

### `ConsoleExporter`

Prints trace data in the local process.

### `InMemoryExporter`

Stores spans and metrics in memory for tests or local inspection.

### `OpenTelemetryExporter`

Sends traces to OTLP endpoints.

### `LangfuseExporter`

Sends traces to Langfuse.

### Native observability

The project also includes native observability components used by the HTTP surface and operator workflows.

---

## 12. Caching

### Exact cache

Caches exact prompt/request matches.

### Semantic cache

Caches semantically similar requests using embeddings.

Caching can be applied to:

- repeated prompts
- tool-heavy workloads
- higher-latency provider requests

---

## 13. Budgeting

### Budget controls

Use budget APIs to cap spend per task, team, or workflow.

### Cost-aware routing

Route requests to different providers or models based on configured cost policy.

### Spend ledger

Track usage and recorded spend over time with in-memory, SQLite, or PostgreSQL-backed ledgers.

---

## 14. Learning

Learning components cover:

- model-routing learning
- tool/workflow learning
- retrieval learning
- evaluation loops
- prompt evolution and improvement support

These systems are exposed both in Python and through CLI/operator surfaces.

---

## 15. Events

Event-driven capabilities include:

- event subscription
- event publication
- scheduling and temporal follow-up
- agent-to-agent communication patterns

The event bus powers swarm-style orchestration and other asynchronous coordination flows.

---

## 16. MCP

### Connecting MCP servers

```python
agent.mcp("http://localhost:3000/sse")
agent.mcp("npx @server-github")
```

MCP support can be configured through Python or YAML.

---

## 17. CLI

Key CLI entry points include:

```bash
logos-adk chat agent.yaml
logos-adk run agent.yaml "Hello"
logos-adk validate agent.yaml
logos-adk test agent.yaml
logos-adk serve --agents agent.yaml --port 8000
logos-adk project --help
logos-adk upgrade --help
logos-adk evaluation --help
logos-adk retrieval --help
logos-adk tool-workflow --help
logos-adk model-routing --help
```

The CLI is split into root commands and operator groups so public contracts stay explicit.

---

## 18. YAML Configuration

### Agent

```yaml
name: assistant
model: claude-sonnet-4-6
system_prompt: |
  You are a helpful assistant.

security:
  input_validation_enabled: true
  prompt_shield_enabled: true

reliability:
  timeout_seconds: 60.0
  retry_max_attempts: 3
```

### Graph

```yaml
name: workflow
max_visits: 10
entrypoint: step1
terminal_nodes: [step3]

nodes:
  - name: step1
    agent: agent1
  - name: step2
    approval:
      message: Approve?
  - name: step3
    function: my_function
```

### Team

```yaml
name: content_team
agents:
  - name: researcher
    role: researcher
    model: claude-sonnet-4-6
  - name: writer
    role: writer
    model: gpt-5.4

orchestrator: researcher
topology: mesh
```

---

## 19. Appendices

### A. Production examples

See:

- [docs/examples.md](docs/examples.md)
- [docs/production.md](docs/production.md)
- [docs/http-api.md](docs/http-api.md)

### B. Production guide

The production guide documents deployment, storage, observability, and upgrade considerations for public installations.

### C. Examples

The examples documentation contains copy-paste-ready public examples for common patterns.
