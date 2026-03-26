# Swarm — Event-Driven Agent Orchestration

**Swarm** is a lightweight event-driven orchestration layer built on top of an `EventBus`.
Unlike `Graph` and `Pipeline`, Swarm is asynchronous and processes queued events.

## Overview

Swarm is designed for:

- asynchronous event handling
- scalable orchestration across many agents
- loose coupling between components
- background task processing

## Architecture

```
┌─────────────┐     publish      ┌─────────────┐
│   Graph     │ ───────────────> │  EventBus   │
│  Pipeline   │                  │  (Queue)    │
│   Agent     │ <──────────────── │             │
└─────────────┘      claim       └──────┬──────┘
                                        │
                                        │ subscribe
                                        ▼
                                 ┌─────────────┐
                                 │    Swarm    │
                                 │             │
                                 │ - drain()   │
                                 │ - dispatch()│
                                 └─────────────┘
```

## Quick Start

### Basic example

```python
from logos_adk import Agent
from logos_adk.event_bus import InMemoryEventBus
from logos_adk.swarm import Swarm

bus = InMemoryEventBus()
swarm = Swarm("seo-swarm", event_bus=bus)

agent = Agent("seo_expert", model="gpt-5.4", system="You are an SEO expert.")

swarm.subscribe(
    "need_seo",
    agent,
    publish_to="seo_done",
)

bus.publish(
    "need_seo",
    {"prompt": "Optimize this headline: Summer sale"},
    correlation_id="task-123",
)

processed = await swarm.drain()
print(f"Processed events: {processed}")
```

## API

### Creating a swarm

```python
from logos_adk.event_bus import InMemoryEventBus, SQLiteEventBus
from logos_adk.swarm import Swarm

bus = InMemoryEventBus()
bus = SQLiteEventBus("events.db")

swarm = Swarm(
    "my-swarm",
    event_bus=bus,
    retry_delay_seconds=5.0,
    lease_seconds=60.0,
)
```

### Subscribing to events

```python
swarm.subscribe(
    "need_seo",
    agent,
    name="seo_handler",
    publish_to="seo_done",
)

async def my_handler(event):
    return {"result": "done"}

swarm.subscribe(
    "need_copy",
    my_handler,
    publish_to=lambda event, payload: f"{event.topic}_done",
)
```

### Event handlers

#### Agent as a handler

```python
agent = Agent("writer", model="gpt-5.4")
swarm.subscribe("need_text", agent, publish_to="text_done")
```

The agent automatically receives `event.payload["prompt"]` when present.

#### Function as a handler

```python
async def transform(event: EventRecord) -> dict:
    """Transform one event payload."""
    prompt = event.payload.get("prompt", "")
    result = f"Processed: {prompt}"
    return {"content": result}

swarm.subscribe("process", transform, publish_to="processed")
```

#### Runnable as a handler

```python
from logos_adk import Graph

graph = Graph("workflow")
# configure the graph

swarm.subscribe("complex_task", graph, publish_to="done")
```

### Publishing events

```python
event = bus.publish(
    "topic_name",
    {"prompt": "Task", "extra": "data"},
    correlation_id="corr-123",
    run_id="run-456",
    publisher="my-service",
)

event = bus.publish(
    "topic_name",
    payload,
    campaign_id="campaign-789",
)
```

### Processing events

#### `drain()`

```python
processed = await swarm.drain()
processed = await swarm.drain(max_events=10)
```

#### `drain_once()`

```python
processed = await swarm.drain_once()
```

#### `dispatch()`

```python
response = await swarm.dispatch(
    prompt="Optimize this headline",
    request_topic="need_seo",
    response_topic="seo_done",
    payload={"extra": "data"},
    session_id="session-123",
    correlation_id="corr-456",
    max_events=10,
)

print(response.content)
print(response.raw["swarm_dispatch"])
```

## Usage Patterns

### 1. Sequential processing

```python
swarm = Swarm("pipeline-swarm", event_bus=bus)

swarm.subscribe("step1", agent1, publish_to="step2")
swarm.subscribe("step2", agent2, publish_to="step3")
swarm.subscribe("step3", agent3, publish_to="done")

await swarm.dispatch(
    prompt="Start processing",
    request_topic="step1",
    response_topic="done",
)
```

### 2. Parallel processing

```python
swarm = Swarm("parallel-swarm", event_bus=bus)

swarm.subscribe("analyze", agent1, publish_to="results")
swarm.subscribe("analyze", agent2, publish_to="results")
swarm.subscribe("analyze", agent3, publish_to="results")

async def aggregate(event):
    results = bus.list_events(topic="results", correlation_id=event.correlation_id)
    return {"aggregated": [r.payload for r in results]}

swarm.subscribe("aggregate", aggregate, publish_to="done")
```

### 3. Fan-out / fan-in

```python
swarm = Swarm("fan-swarm", event_bus=bus)

swarm.subscribe("start", agent1, publish_to="branch_a")
swarm.subscribe("start", agent2, publish_to="branch_b")
swarm.subscribe("start", agent3, publish_to="branch_c")

async def fan_in(event):
    branches = ["branch_a", "branch_b", "branch_c"]
    results = []
    for branch in branches:
        events = bus.list_events(topic=branch, correlation_id=event.correlation_id)
        results.extend(events)
    return {"results": results}

swarm.subscribe("finalize", fan_in, publish_to="done")
```

### 4. Retry and error handling

```python
swarm = Swarm(
    "reliable-swarm",
    event_bus=bus,
    retry_delay_seconds=10.0,
    lease_seconds=120.0,
)
```

On failure, the event is re-queued with a delay.

### 5. Conditional routing

```python
async def router(event):
    payload = event.payload
    if "urgent" in payload.get("priority", ""):
        return {"route": "urgent_queue"}
    return {"route": "normal_queue"}

swarm.subscribe("incoming", router, publish_to=lambda e, p: p.get("route", "default"))
```

## YAML Configuration

### Swarm in team config

```yaml
name: seo_team
agents:
  - name: seo_expert
    role: seo
    model: gpt-5.4
  - name: copywriter
    role: writer
    model: claude-sonnet-4-6

event_bus:
  backend: sqlite
  path: .logos_adk/events.db

subscriptions:
  - agent_name: seo_expert
    topic: need_seo
    publish_to: seo_done

  - agent_name: copywriter
    topic: need_copy
    publish_to: copy_done

departments:
  - name: seo_swarm
    kind: swarm
    description: Event-driven swarm for SEO
    topics:
      - need_seo
    handler:
      name: seo_handler
      publish_to: seo_done
```

### Programmatic setup

```python
from logos_adk import Team
from logos_adk.event_bus import SQLiteEventBus
from logos_adk.swarm import Swarm

bus = SQLiteEventBus("events.db")

swarm = Swarm("seo-swarm", event_bus=bus)
swarm.subscribe("need_seo", agent1, publish_to="seo_done")
swarm.subscribe("need_copy", agent2, publish_to="copy_done")

team = Team("content_team", agents=[agent1, agent2], event_bus=bus)
```

## Monitoring

### Event status

```python
event = bus.get_event(event_id)
print(event.status)  # queued, processing, completed, failed

events = bus.list_events(topic="need_seo")
events = bus.list_events(correlation_id="corr-123")
```

### Metrics

```python
processed = await swarm.drain()
stats = bus.get_stats(topic="need_seo")
```

## Production Example: Marketplace SEO Swarm

```python
from logos_adk import Agent
from logos_adk.event_bus import SQLiteEventBus
from logos_adk.swarm import Swarm

bus = SQLiteEventBus("marketplace_events.db")

seo_agent = Agent(
    "seo_expert",
    model="gpt-5.4",
    system="You are an SEO specialist for a marketplace.",
)

copy_agent = Agent(
    "copywriter",
    model="claude-sonnet-4-6",
    system="You are a marketplace copywriter.",
)

quality_agent = Agent(
    "quality_analyst",
    model="gpt-5-mini",
    system="You review content quality.",
)

seo_swarm = Swarm("seo-swarm", event_bus=bus)
seo_swarm.subscribe("need_seo", seo_agent, publish_to="need_copy")
seo_swarm.subscribe("need_copy", copy_agent, publish_to="need_quality")
seo_swarm.subscribe("need_quality", quality_agent, publish_to="publish_ready")

async def process_listing(prompt: str):
    response = await seo_swarm.dispatch(
        prompt=prompt,
        request_topic="need_seo",
        response_topic="publish_ready",
        max_events=3,
    )
    return response.content

result = await process_listing("Sell an iPhone 15 Pro")
print(result)
```

## Comparison With Other Orchestrators

| Characteristic | Swarm | Graph | Pipeline |
|----------------|-------|-------|----------|
| Model | Event-driven | Stateful graph | Linear steps |
| Execution | Asynchronous | Synchronous | Synchronous |
| Scaling | High | Medium | Low |
| Complexity | Low | Medium | Low |
| Best fit | Background tasks | Conditional workflows | Sequential steps |

## Best Practices

### 1. Topic naming

```python
# Good
"need_seo" -> "seo_done"
"step1" -> "step2" -> "step3"

# Bad
"process" -> "result"
```

### 2. Event correlation

```python
bus.publish(
    "topic",
    payload,
    correlation_id=session_id or uuid4().hex,
)
```

### 3. Error handling

```python
swarm = Swarm(
    "reliable-swarm",
    event_bus=bus,
    retry_delay_seconds=30.0,
    lease_seconds=300.0,
)
```

### 4. Monitoring

```python
async def logged_handler(event):
    print(f"Processing {event.id} from {event.publisher}")
    result = await handler(event)
    print(f"Completed {event.id}")
    return result
```

## Resources

- [Event Bus Package](../logos_adk/event_bus/__init__.py)
- [Swarm Implementation](../logos_adk/swarm.py)
- [Team Config](../logos_adk/team_config.py)
