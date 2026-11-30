# Qwen3.5-4B AWQ INT4 + MTP runtime

The Modal research worker now serves the research graph through a local vLLM 0.32.0 OpenAI-compatible server.

## Runtime configuration

- Model: `axteam/Qwen3.5-4B-AWQ-4bit`
- Quantization: AWQ INT4 (W4A16, compressed-tensors)
- Activations and MTP head: BF16
- Serving engine: vLLM 0.32.0, CUDA 13 image
- Speculative decoding: `qwen3_next_mtp`, 2 speculative tokens
- Text-only: `--language-model-only`
- Context: 32,768 tokens
- Max active sequences: 8 per GPU worker
- GPU: Modal L4 (one GPU per Modal worker)
- GPU memory target: 88%

The checkpoint keeps the MTP head, embedding tables, LM head, normalization layers and other selected sensitive tensors in BF16 while quantizing the main linear weights to 4-bit. The vision encoder is skipped by the text-only runtime. This reduces the memory footprint without quantizing the MTP head itself.

## Why the server is local to the worker

The vLLM server is launched inside each existing Modal GPU worker. The LangGraph graph calls it at `http://127.0.0.1:8000/v1`. This retains the existing GCP-to-Modal API route, progress events, Tavily integration and Langfuse tracing. It also gives vLLM access to concurrent agent requests so its scheduler can batch them.

The sentence-transformer semantic scorer and cross-encoder are loaded on CPU so they do not compete with vLLM for L4 memory. This can increase retrieval-reranking latency; measure it against the existing retrieval evaluation set before tuning.

## Startup and safety checks

Before a research graph is constructed, the worker:

1. Resolves the requested Hugging Face revision to an immutable commit SHA.
2. Starts vLLM with the AWQ checkpoint, BF16 compute, text-only loading, Qwen3.5 MTP and prefix caching.
3. Waits for the server health endpoint.
4. Sends a small non-thinking chat completion request.
5. Commits the Hugging Face cache volume after successful startup.

A server startup or smoke-test failure fails the worker explicitly rather than silently falling back to the previous Transformers model. The previous Transformers adapter remains in `research_core/llm.py` for controlled fallback or comparison, but it is not the active Modal runtime.

## GitHub Actions defaults

The Modal deploy workflow sets these defaults:

| Variable | Default |
|---|---:|
| `MODAL_RESEARCH_MODEL_ID` | `axteam/Qwen3.5-4B-AWQ-4bit` |
| `MODAL_RESEARCH_MODEL_REVISION` | `main` (pinned to a resolved SHA at startup) |
| `MODAL_RESEARCH_MAX_MODEL_LEN` | `32768` |
| `MODAL_RESEARCH_MAX_NUM_SEQS` | `8` |
| `MODAL_RESEARCH_MAX_NEW_TOKENS` | `4096` |
| `MODAL_RESEARCH_SPECULATIVE_TOKENS` | `2` |
| `MODAL_RESEARCH_GPU_MEMORY_UTILIZATION` | `0.88` |
| `MODAL_RESEARCH_LLM_TIMEOUT_SECONDS` | `180` |
| `MODAL_RESEARCH_VLLM_STARTUP_TIMEOUT_SECONDS` | `600` |

Do not install a separate `transformers` or `compressed-tensors` version into the vLLM image. vLLM pins compatible versions of these packages; overriding them can break checkpoint loading.

## Evaluation plan

Compare the new runtime with the previous Qwen3-1.7B Transformers baseline using the same research questions, Tavily results, graph limits and retrieval settings. Record:

- answer relevance, factual correctness and faithfulness;
- source quality, citation integrity and claim-verification precision/recall;
- TTFT, tokens/second, end-to-end report time and p95 latency;
- GPU memory, vLLM sequence utilization and MTP acceptance rate where exposed;
- cost per completed report.

The AWQ model card's reported benchmark results are maintainer-reported model-level measurements, not a guarantee of equal quality on this research workload. Use the project's own human-adjudicated evaluation set to decide whether AWQ is sufficiently close to BF16.
