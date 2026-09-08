# verl-MuPO environment

The upstream repository is pinned in `UPSTREAM_VERL_COMMIT`.  The intended
GPU image is `verlai/verl:vllm024.dev2`, matching the checked-in upstream
`Dockerfile.stable.vllm`; build `Dockerfile.mupo` after the compute registry is
reachable.

For a CPU/development checkout:

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e .
python -m pip install -r requirements-mupo.txt
pytest -q tests/trainer/ppo/test_mupo.py
```

The first milestone intentionally does not require CUDA, vLLM, Ray, or a
model checkpoint for its unit tests.
