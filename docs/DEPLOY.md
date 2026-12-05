# Deploy / share the prototype

Timestral needs PyTorch + ~840 MB of weights, so Vercel / Cloudflare free tiers don't fit
(function size limits, no torch). Two options that do:

## 1. Quick tunnel from your laptop (day-of, 1 minute)

```bash
brew install cloudflared
just app
just share   # prints a public https://….trycloudflare.com URL
```
Free, no account. Lives as long as your laptop does. Set `APP_PASSWORD` in `.env` first.

## 2. Hugging Face Space (persistent, free CPU: 2 vCPU / 16 GB)

```bash
uv tool install huggingface_hub
hf auth login                                   # write token
just deploy <hf-user>/<space-name>              # creates a private Docker Space and uploads
```
Then in the Space → Settings → Variables and secrets, set everything from `.env`
(`MISTRAL_*`, `CLICKHOUSE_*`, `LANGFUSE_*`) plus `APP_PASSWORD`. First build takes ~5–10 min;
the image bakes in the Timestral weights so cold starts are fast.

The same `Dockerfile` runs anywhere: `docker build -t pharmacast . && docker run --env-file .env -p 8501:8501 pharmacast`.
