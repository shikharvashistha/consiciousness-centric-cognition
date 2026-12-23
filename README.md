# Consciousness-Centric Cognition

A Python AGI framework where consciousness measurement drives decision-making. Instead of treating consciousness as a side-effect, this system calculates Integrated Information (Phi) from neural activity and feeds it back into every step of the cognitive loop.

## What it does

The system runs a 7-step cognitive cycle for any given goal:

1. **Perceive** — encodes input through a PyTorch neural substrate (transformer-based, uses `sentence-transformers/all-MiniLM-L6-v2`)
2. **Orient** — calculates consciousness metrics: Phi (integrated information), criticality, phenomenal richness, coherence. Uses scipy signal processing (Welch PSD, coherence analysis) on neural activation patterns
3. **Decide** — retrieves relevant memories via semantic similarity search + generates a creative solution using evolutionary algorithms and conceptual blending
4. **Ethical Review** — evaluates the plan against utilitarian, deontological, virtue, and care ethics frameworks. Runs bias detection and risk assessment
5. **Act** — decomposes the plan into parallel subtasks and executes them concurrently (uses `ProcessPoolExecutor` + async)
6. **Reflect** — introspects on performance: code quality, efficiency, resource usage
7. **Learn** — stores the full experience in semantic memory for future recall

```python
import asyncio
from agi import AGI

async def main():
    system = AGI()
    result = await system.process_goal("Design an efficient caching system")
    print(result['success'])           # True
    print(result['consciousness_level'])  # Phi value
    await system.shutdown()

asyncio.run(main())
```

## What it doesn't do

- No pre-trained large language model inside — the "intelligence" comes from the architecture (transformers for embedding, not generation)
- Phi calculation is a simplified approximation of IIT, not the full combinatorial computation (which is NP-hard for large systems)
- The ethical governor scores plans heuristically, it doesn't have real-world moral reasoning
- ChromaDB vector store is optional — falls back to in-memory similarity search if not installed

## Setup

```bash
conda create -n cognition python=3.11 -y
conda activate cognition
pip install -r requirements.txt
pip install -e .
```

Needs PyTorch, numpy, scipy, scikit-learn, sentence-transformers, networkx, pandas. CUDA optional for GPU.

## Project layout

```
agi/
  core/           Orchestrator, consciousness core (IIT), neural substrate (PyTorch)
  engines/        Perfect recall (memory), creative, parallel execution, introspection, adaptation
  governance/     Ethical governor (multi-framework analysis, bias detection)
  schemas/        Dataclasses for consciousness state, cognitive cycle, memory, neural state
  learning/       Reinforcement learner
  perception/     Feature extraction
  reasoning/      Pattern recognition
tests/            Test suite (pytest, async)
benchmarks/       Performance benchmarks, ARC Prize integration
docs/             Architecture docs, deployment guide, reports
references/       Earlier prototype implementations
training_datasets/ Processed JSONL datasets (alpaca, gsm8k, wikitext, codesearchnet, openwebtext)
```

## Tests

```bash
conda activate cognition
python -m pytest tests/ -v
```

## Docs

- [Architecture](docs/AGI_ARCHITECTURE.md) — how components interact, data flow
- [Project Structure](docs/AGI_PROJECT_STRUCTURE.md) — file-by-file API documentation
- [Deployment](docs/DEPLOYMENT_GUIDE.md) — Docker setup, environment variables
- [ARC Prize Results](docs/ARC_PRIZE_INTEGRATION_REPORT.md) — benchmark against ARC Prize tasks
- [Critical Analysis](docs/CRITICAL_ANALYSIS_REPORT.md) — honest evaluation of limitations

## Docker

```bash
docker-compose up --build
```

## Website

A single static page in `website/public`, deployed with `netlify.toml`. [This site is powered by Netlify](https://www.netlify.com/).

## Contributing

Issues and pull requests are welcome. Everyone taking part follows the [Code of Conduct](CODE_OF_CONDUCT.md). This is a non-commercial project.

## License

The code is under the [MIT License](LICENSE). The files in `training_datasets/` are derived from third-party datasets and keep their original licenses.
