# Setting up the `jaxstack` environment on this node

This guide rebuilds the `jaxstack` mamba environment from the project's
`environment.yml` / `requirements.txt` (originally exported from a different
node running CUDA 12.9) onto **this** node.

> **Why a separate guide?** The source files cannot be replayed verbatim. The
> source node was CUDA 12.9; this node has an **RTX 5090 (Blackwell, sm_120)**
> with driver 590 / CUDA 13.1. Several pinned wheels (`torch==2.5.1+cu124`,
> `jax==0.5.3` with the bundled CUDA 12 plugin, all `nvidia-*-cu12==12.4.*`)
> have **no kernels for sm_120** and will fail with
> `CUDA error: no kernel image is available for execution on the device`.
> This guide installs Blackwell-capable replacements without breaking any other
> pin.

## 0. Node fingerprint (verify before starting)

```bash
nvidia-smi              # expect Driver >= 570, CUDA Version >= 12.8
uname -a                # expect Linux 6.x x86_64
cat /etc/os-release     # expect Ubuntu 22.04 / 24.04
```

If `nvidia-smi` reports a driver older than **570.x**, stop and update the
driver first — torch 2.8 cu128 wheels and JAX 0.5.3 cuda12 wheels both require
driver ≥ 570.

## 1. Install Miniforge (provides `mamba` + conda-forge by default)

```bash
cd /tmp
curl -L -O "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh"
bash Miniforge3-Linux-x86_64.sh -b -p "$HOME/miniforge3"
source "$HOME/miniforge3/etc/profile.d/conda.sh"
source "$HOME/miniforge3/etc/profile.d/mamba.sh"
conda init bash       # open a new shell or `exec bash` after this
```

## 2. Create the conda env from the trimmed spec

The trimmed spec is at the project root: [environment-jaxstack.yml](../environment-jaxstack.yml).
It keeps the C/C++ toolchain and OS libs (Qt, Cairo, X11, freetype, openblas,
zeromq, …) but **drops every `cuda-*` package** — we use the system driver +
pip's CUDA-runtime wheels instead.

```bash
cd /home/molefe/PhD/neurips2026
mamba env create -f environment-jaxstack.yml
mamba activate jaxstack
python --version    # 3.11.x
```

## 3. Install Python dependencies (Blackwell-capable wheels)

The sanitized pip spec is [requirements-jaxstack.txt](../requirements-jaxstack.txt).
It strips the `@ file:///home/conda/feedstock_root/...` lines from the original
(those local paths exist only on the export node) and replaces the GPU pins.

**Step 3a — install torch / torchvision / torchaudio from the cu128 index:**

```bash
pip install --index-url https://download.pytorch.org/whl/cu128 \
    torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0
```

**Step 3b — install everything else from PyPI:**

```bash
pip install -r requirements-jaxstack.txt
```

`requirements-jaxstack.txt` already pins the same torch/jax versions, so
re-running it is a no-op for those; the explicit step 3a is just to force the
cu128 index for the torch trio.

## 4. Smoke tests (run in order)

### 4a. Torch sees Blackwell

```bash
python - <<'PY'
import torch
print("torch:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
print("device:", torch.cuda.get_device_name(0))
print("capability:", torch.cuda.get_device_capability(0))   # expect (12, 0)
a = torch.randn(1024, 1024, device="cuda")
b = torch.randn(1024, 1024, device="cuda")
print("matmul OK, sum =", (a @ b).sum().item())
PY
```

If you see `no kernel image is available`, your torch wheel is not cu128 —
re-run step 3a.

### 4b. JAX sees Blackwell

```bash
python - <<'PY'
import jax, jax.numpy as jnp
print("jax:", jax.__version__)
print("devices:", jax.devices())                           # expect CudaDevice
x = jnp.ones((4096, 4096))
print("matmul OK, sum =", float((x @ x).sum()))
PY
```

If JAX still NaNs or errors on Blackwell, bump the pin in
`requirements-jaxstack.txt` to a newer `jax[cuda12]` (latest 0.5.x or 0.6.x)
and reinstall: `pip install -U "jax[cuda12]"`. Note: bumping JAX may force
matching bumps to `chex`, `flax`, `optax`, `diffrax`, `equinox` — bump those
together if needed.

### 4c. Project imports

```bash
python -c "import diffusers, transformers, flax, optax, equinox, diffrax, chex, einops, albumentations, open_clip, timm; print('imports OK')"
```

## 5. Pre-download HuggingFace models

The project loads these models (found by grepping `from_pretrained` /
`snapshot_download` across `scripts/`, `prototypes/`, `rebuild/`,
`visualize_attention_maps.py`):

| Repo ID | Used by |
|---|---|
| `stabilityai/stable-diffusion-xl-base-1.0` | primary SDXL pipeline (oracle_gap_sdxl, tweedie_disagreement_sdxl, taxonomy runs) |
| `stabilityai/stable-diffusion-3.5-medium` | SD3.5 comparison / interaction-gap bundle |
| `CompVis/stable-diffusion-v1-4` | legacy SD baseline |
| `openai/clip-vit-large-patch14` | CLIP semantic-gap evals |
| `openai/clip-vit-base-patch32` | lighter CLIP probe |
| `Salesforce/blip2-opt-2.7b` | VLM probe (`eval_vlm_probes.py`) |
| `Salesforce/blip-vqa-base` | BLIP VQA eval (`eval_blip_vqa.py`) |

**5a. Authenticate (SDXL and SD3.5 are gated — accept their licenses on
huggingface.co first):**

```bash
huggingface-cli login    # paste an HF token with read access
```

**5b. (optional) Point HF at a large-disk cache before downloading:**

```bash
export HF_HOME="/home/molefe/PhD/neurips2026/.hf_cache"
mkdir -p "$HF_HOME"
# add the export to ~/.bashrc to make it permanent
```

**5c. Pre-fetch all models:**

```bash
huggingface-cli download stabilityai/stable-diffusion-xl-base-1.0
huggingface-cli download stabilityai/stable-diffusion-3.5-medium
huggingface-cli download CompVis/stable-diffusion-v1-4
huggingface-cli download openai/clip-vit-large-patch14
huggingface-cli download openai/clip-vit-base-patch32
huggingface-cli download Salesforce/blip2-opt-2.7b
huggingface-cli download Salesforce/blip-vqa-base
```

Total disk: ~60 GB (SDXL ~14 GB, SD3.5-medium ~15 GB, BLIP2 ~15 GB, others
small).

## 6. End-to-end check

Run the canonical SDXL load step described in
[../rebuild/01_environment_and_sdxl_loading.md](../rebuild/01_environment_and_sdxl_loading.md):
load `stabilityai/stable-diffusion-xl-base-1.0` and confirm it lands on
`cuda:0` in `torch.float16` without errors.

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `CUDA error: no kernel image is available for execution on the device` | torch wheel is not cu128 (Blackwell-capable) | re-run step 3a with `--index-url https://download.pytorch.org/whl/cu128` |
| `Could not find a version that satisfies the requirement nvidia-cublas-cu12==12.4.5.8` | leftover line from the original `requirements.txt` | use `requirements-jaxstack.txt` (those lines are removed) |
| `pip install` fails on `argon2-cffi @ file:///home/conda/...` | local-path pin from the source node | use `requirements-jaxstack.txt` (those lines are removed) |
| JAX shows `CpuDevice` only | `jax[cuda12]` extra didn't pull GPU plugin (driver too old, or CUDA env var override) | check `nvidia-smi` driver ≥ 570; `unset XLA_FLAGS CUDA_VISIBLE_DEVICES` and retry; reinstall with `pip install -U --force-reinstall "jax[cuda12]"` |
| Qt / matplotlib backend errors when running headless | missing X libs | the conda env already includes them; if still failing, set `MPLBACKEND=Agg` |
| `tensorflow_cpu` warns about protobuf 7.x | known cosmetic warning | safe to ignore |

## What was deliberately changed vs the source files

- `environment.yml` → [environment-jaxstack.yml](../environment-jaxstack.yml):
  removed every `cuda-*`, `cuda-cudart*`, `cuda-nvcc*`, `cuda-nvvm*`,
  `libnvptxcompiler*` package; removed `pyside6` (handled by pip); removed leaf
  Python packages whose versions we want pip to pick (matplotlib, scipy,
  jupyter_*, etc.).
- `requirements.txt` → [requirements-jaxstack.txt](../requirements-jaxstack.txt):
  stripped all `@ file:///home/conda/feedstock_root/...` lines; removed
  `nvidia-*-cu12==12.4.*` pins; bumped `torch`/`torchvision`/`torchaudio` to
  the cu128 line (2.8.x); replaced `jax==0.5.3` + `jax-cuda12-pjrt` +
  `jax-cuda12-plugin` + `jaxlib` with the single PyPI extras spec
  `jax[cuda12]==0.5.3`.

The original `environment.yml` and `requirements.txt` are kept untouched as a
record of the source node.
