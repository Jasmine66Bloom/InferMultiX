# InferMultiX · Single-Code Multi-Instance Inference

InferMultiX enables **one codebase** to deploy across multi-GPU, multi-replica, and multi-instance setups. Built on FastAPI + asyncio, it provides instance pool scheduling, batching, monitoring, and unified data contracts—taking models from experiment to production with minimal configuration.

## Highlights

- **One-Code Multi-Replica**: `ModelInstancePool` automatically scales models across GPUs and replicas with built-in load balancing and batching
- **Unified Service Layer**: `ServiceApp`/`ModelService` provide HTTP/WebSocket endpoints, rate limiting, caching, monitoring, and health checks
- **Async High-Throughput**: Full asyncio pipeline + worker pools supporting direct, batch, parallel, and streaming inference modes
- **Standardized Schemas**: Pydantic-based request/response, error codes, and result structures for easy integration
- **Developer-Friendly**: Complete examples ready to adapt; `pip install infermultix` to get started

## Installation

```bash
pip install infermultix            # PyPI release
# or
git clone https://github.com/Jasmine66Bloom/InferMultiX.git
cd InferMultiX
pip install -e ".[dev]"
```

> Requirements: Python ≥3.8, PyTorch ≥1.12, FastAPI ≥0.95, aiohttp ≥3.8

## Quick Start

```python
from infermultix.deployment.pool import ModelInstancePool
from infermultix.server.config.settings import ModelConfig, ResourceConfig, ServiceConfig
from infermultix.server.service.model import ModelService

# Create instance pool (2 GPUs × 2 replicas = 4 instances)
pool = ModelInstancePool(
    model_cls=MyModel,
    model_kwargs={"model_path": "weights/model.pt"},
    devices=["cuda:0", "cuda:1"],
    num_instances=4,
)
await pool.initialize()
results = await pool.parallel_predict(image_bytes, batch_size=8)

# Create HTTP service
service = ModelService(
    model_class=MyModel,
    model_config=ModelConfig(name="demo", version="1.0.0"),
    service_config=ServiceConfig(
        resource=ResourceConfig(devices=["cuda:0", "cuda:1"], num_replicas=2)
    ),
)
```

For complete end-to-end examples, see [`examples/detection`](examples/detection) (YOLOv8 multi-instance inference with 3.11× throughput gain) and [`examples/api_server`](examples/api_server) (production HTTP service).

## Key Capabilities

| Module | Description |
|--------|-------------|
| `infermultix/deployment` | Instance pool, task scheduling, worker management, parallel/streaming inference |
| `infermultix/server` | FastAPI wrapper, config management, middleware, monitoring |
| `infermultix/schemas` | Request/response, results, error codes, type definitions |
| `examples/` | Best practices for detection, api_server, classification, segmentation |

Project structure:

```
InferMultiX/
├─ infermultix/            # Core library
│  ├─ deployment/          # Multi-instance scheduling
│  ├─ server/              # Service layer
│  ├─ schemas/             # Data models
│  └─ utils/               # Utilities
├─ examples/               # Examples (detection, api_server, etc.)
├─ docs/                   # Architecture/deployment/API docs
├─ tests/                  # Tests (planned)
└─ setup.py
```

## Documentation & Resources

- Architecture: [docs/architecture](docs/architecture)
- Deployment: [docs/deployment](docs/deployment)
- Deep Dive (Multi-Instance Inference): [docs/blog_how_to_build_ai_service_framework.md](docs/blog_how_to_build_ai_service_framework.md)

## Contributing

1. Fork & clone the repository
2. Create a branch: `git checkout -b feature/awesome`
3. Install dependencies: `pip install -e ".[dev]"`
4. Run tests with `pytest` / linting with `ruff` (optional)
5. Submit a PR

## License & Support

- License: MIT (see [LICENSE](LICENSE))
- Issues / Discussions: See repository homepage for links
- GitHub: https://github.com/Jasmine66Bloom/InferMultiX
