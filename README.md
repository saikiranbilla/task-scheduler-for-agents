# C++ Multi-Agent Task Scheduler

![C++17](https://img.shields.io/badge/C%2B%2B-17-blue?style=flat-square&logo=c%2B%2B)
![Python](https://img.shields.io/badge/Python-3.9%2B-blue?style=flat-square&logo=python&logoColor=white)
![pybind11](https://img.shields.io/badge/pybind11-bridge-lightgrey?style=flat-square)
![Status](https://img.shields.io/badge/Status-Active%20Development-orange?style=flat-square)

---

## Abstract

Python's Global Interpreter Lock (GIL) is a fundamental bottleneck in multi-agent orchestration: even with `threading`, only one thread executes Python bytecode at a time. Frameworks that schedule AI agents purely in Python therefore cannot exploit true parallelism, forcing sequential execution of workloads that are logically independent.

This project pushes the orchestration layer into C++17. Agent workflows are modeled as **Directed Acyclic Graphs (DAGs)**, dependency resolution is performed via **Kahn's Algorithm** in O(V+E), and execution is driven by a **custom C++ thread pool** backed by bounded queues. Python agents are invoked as callbacks through a **pybind11 bridge**, with explicit GIL lifecycle management ensuring thread safety across the language boundary.

The result is a scheduler that reasons about agent dependencies, saturates available CPU cores, and protects system memory under heavy load — all while exposing a clean Python API to the end user.

---

## System Architecture

```mermaid
graph TD
    subgraph Python_User_Space ["Python User Space"]
        A["Agent Definitions\n(Python callables)"]
        B["DAG Builder API\n.add_node() / .add_edge()"]
        C[".execute() call"]
        A --> B --> C
    end

    subgraph Pybind11_Bridge ["pybind11 Bridge Layer"]
        D["Type Marshalling\n& GIL Management"]
        C --> D
    end

    subgraph CPP_Core ["C++ Core Engine"]
        E["DAG Resolver\nKahn's Algorithm\nTopological Sort → O(V+E)"]
        F["Task Queue\nBounded MPMC Queue\nback-pressure / OOM guard"]
        G["Thread Pool\nstd::thread workers\nstd::mutex + std::condition_variable"]
        H1["Worker Thread 0\nAcquire GIL → run callback → release GIL"]
        H2["Worker Thread 1\nAcquire GIL → run callback → release GIL"]
        H3["Worker Thread N\nAcquire GIL → run callback → release GIL"]

        D --> E
        E --> F
        F --> G
        G --> H1
        G --> H2
        G --> H3
    end

    subgraph Results ["Result Propagation"]
        I["Completion Callbacks\n& DAG Node State Update"]
        H1 --> I
        H2 --> I
        H3 --> I
        I --> F
    end
```

---

## Core Components

### 1. DAG Resolution — Kahn's Algorithm

Agent workflows are expressed as Directed Acyclic Graphs where each **node** is an agent task and each **directed edge** encodes a dependency (`A → B` means B cannot begin until A completes).

At execution time the engine runs Kahn's Algorithm for topological ordering:

1. Compute the **in-degree** of every node.
2. Enqueue all nodes with in-degree `0` — these are the initial ready tasks.
3. As each task completes, decrement the in-degree of its successors. Any successor that reaches in-degree `0` is immediately enqueued.
4. If the final count of processed nodes is less than `|V|`, a cycle was detected and execution is aborted with a descriptive error.

**Complexity:** O(V + E) time, O(V) auxiliary space — optimal for sparse agent graphs.

This approach yields **maximal parallelism by design**: a task is dispatched the instant its last dependency resolves, with no polling or periodic re-evaluation.

---

### 2. Custom Thread Pool & Bounded Queues

#### Thread Pool

The pool is constructed with a fixed number of `std::thread` worker objects (defaulting to `std::thread::hardware_concurrency()`). Each worker runs a tight loop:

```
loop:
    acquire task_queue mutex
    wait on condition_variable until queue non-empty OR shutdown signalled
    pop task from front of queue
    release mutex
    execute task (Python callback, GIL managed internally)
    signal completion → DAG resolver updates in-degrees
```

Synchronization relies entirely on `std::mutex` and `std::condition_variable` — no spinlocks, no busy-waiting. Worker threads block when the queue is empty and are woken precisely when work arrives.

#### Bounded Queue & OOM Prevention

The task queue has a compile-time or constructor-configured **maximum capacity**. The producer side (DAG resolver enqueuing newly-ready tasks) blocks when the queue is at capacity. This applies **back-pressure** through the system:

- Prevents unbounded memory growth under throughput spikes.
- Eliminates OOM crashes when the ready-task frontier expands faster than workers can drain it.
- Keeps latency predictable by limiting in-flight work to a controllable window.

The bounded queue is implemented as a circular buffer protected by the same mutex/condvar pair, keeping the critical section minimal.

---

### 3. pybind11 Integration & GIL Lifecycle

Crossing the C++/Python boundary under multithreading requires explicit GIL management. The integration follows this protocol:

**At module load time:**
- `PyEval_InitThreads()` is called once to enable Python's thread state machinery.
- The main thread releases the GIL immediately after (`PyEval_SaveThread()`), allowing C++ worker threads to compete for it independently.

**Per task execution (inside each worker thread):**
```
PyGILState_STATE gstate = PyGILState_Ensure();   // acquire GIL
// --- call Python agent callback ---
py::object result = py_callback(*args, **kwargs);
// ----------------------------------
PyGILState_Release(gstate);                       // release GIL
```

**Key trade-off:** Because the GIL serializes concurrent Python callbacks, throughput for pure-Python agents is bounded by GIL contention. The scheduler's advantage is realized when agents spend significant time in I/O, native extensions (NumPy, PyTorch, etc.), or C-level code that releases the GIL internally — which is the dominant profile for AI inference and data-processing agents.

---

## API Design (Target Interface)

The following pseudo-code illustrates the intended Python-facing API. This is the design contract the C++ core is being built to satisfy.

```python
import task_scheduler  # pybind11 extension module

# --- Define agents as plain Python callables ---
def fetch_data(ctx):
    ...

def preprocess(ctx):
    ...

def run_inference(ctx):
    ...

def postprocess(ctx):
    ...

# --- Build the workflow DAG ---
scheduler = task_scheduler.Scheduler(num_workers=8, queue_capacity=64)

scheduler.add_node("fetch",       fetch_data)
scheduler.add_node("preprocess",  preprocess)
scheduler.add_node("inference",   run_inference)
scheduler.add_node("postprocess", postprocess)

# fetch must complete before preprocess; preprocess before inference, etc.
scheduler.add_edge("fetch",      "preprocess")
scheduler.add_edge("preprocess", "inference")
scheduler.add_edge("inference",  "postprocess")

# --- Execute: blocks until all nodes complete or an error is raised ---
results = scheduler.execute()
```

`Scheduler.execute()` internally triggers Kahn's topological sort, enqueues the zero-in-degree frontier, and drives the thread pool to completion. A cycle in the defined edges raises a `CyclicDependencyError` before any execution begins.

---

## Current Development Status

| Component | Status |
|---|---|
| System architecture & API contract | Finalized |
| DAG data structure & Kahn's Algorithm | In progress |
| Bounded MPMC task queue | In progress |
| Thread pool (mutex / condvar) | In progress |
| pybind11 bridge & GIL management | Planned |
| Python API surface (`Scheduler` class) | Planned |
| Test suite (unit + integration) | Planned |
| Benchmarks vs. Python-native schedulers | Planned |

The architectural design is finalized. Core C++ concurrency engine — task queue, thread pool, and DAG resolver — is under active implementation.

---

## Engineering Trade-offs

| Decision | Rationale |
|---|---|
| C++17 over C++20 | Broader compiler support; `std::jthread` / `std::latch` conveniences not required for this scope |
| Kahn's vs DFS topological sort | Kahn's maps directly onto an incremental enqueue model; in-degree counters double as the readiness signal |
| Bounded queue over unbounded | Explicit memory ceiling is non-negotiable for production scheduler correctness |
| pybind11 over raw C-API | Reduces GIL management boilerplate and handles reference counting automatically |
| Fixed thread count over work-stealing | Simpler invariants during initial implementation; work-stealing is a planned optimization |

---

## License

To be determined.
