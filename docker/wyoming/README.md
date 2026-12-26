# Wyoming Protocol adapter for piper-plus

Home Assistant Wyoming Protocol TTS adapter.  Exposes piper-plus as a TTS
provider that Home Assistant discovers automatically.

## Quick start

```bash
cd docker/wyoming
docker compose up -d
```

The default model (`tsukuyomi`) is downloaded from HuggingFace on first
startup.  Subsequent starts use the cached model.

With the Tsukuyomi-chan model the server prints its terms to the log
(stderr) once at startup: the credit "Piper Plus:つくよみちゃん" is required
when you use the generated audio. See the
[model page](https://huggingface.co/ayousanz/piper-plus-tsukuyomi-chan) for
prohibited uses. Set `PIPER_PLUS_DISABLE_MODEL_NOTICE=1` to hide the notice;
the terms still apply.

## Home Assistant setup

1. Open **Settings > Devices & Services > Add Integration**.
2. Search for **Wyoming Protocol**.
3. Enter the Docker host IP and port `10200`.
4. The TTS provider appears as "piper-plus" with per-language voices.

## Environment variables

Copy `.env.example` to `.env` to customise:

| Variable | Default | Description |
|----------|---------|-------------|
| `PIPER_MODEL` | `tsukuyomi` | Model alias, HuggingFace repo ID, or path |
| `PIPER_LANGUAGE` | `ja` | Default language (`ja`, `en`, `zh`, `es`, `fr`, `pt`) |
| `PIPER_SPEAKER_ID` | `0` | Speaker ID for multi-speaker models |
| `PIPER_PORT` | `10200` | Host port mapping |
| `PIPER_NOISE_SCALE` | unset: the model config's `inference.noise_scale`, else `0.4` | Generator noise for every request (`--noise-scale`) |
| `PIPER_LENGTH_SCALE` | unset: the model config's `inference.length_scale`, else `1.0` | Phoneme length / speed (`--length-scale`) |
| `PIPER_NOISE_W` | unset: the model config's `inference.noise_w` (or `noise_scale_w`), else `0.5` | Phoneme width noise (`--noise-w`) |

`python -m piper_wyoming` reads every variable above (and `PIPER_DEVICE`)
when the matching flag (`--model`, `--language`, `--speaker-id`, `--device`,
`--port`) is not given; a flag wins over its variable, and an empty variable
counts as unset. The image's default command passes `--model tsukuyomi` and
`--uri tcp://0.0.0.0:10200`, so `docker run -e PIPER_MODEL=...` needs the
command replaced (the compose file above passes the variables as flags).

## Using a custom / local model

Mount the directory containing your `.onnx` and `config.json` files:

```yaml
services:
  wyoming-piper-plus:
    volumes:
      - ./models:/app/models:ro
    command:
      - --model
      - /app/models/my-model.onnx
      - --uri
      - tcp://0.0.0.0:10200
```

## Build from source

From the project root:

```bash
docker build -t wyoming-piper-plus -f docker/wyoming/Dockerfile .
```

## Supported languages

| Code | Language |
|------|----------|
| `ja` | Japanese |
| `en` | English |
| `zh` | Chinese |
| `es` | Spanish |
| `fr` | French |
| `pt` | Portuguese |

## Troubleshooting

**Container exits immediately** -- Check logs with `docker compose logs`.
The most common cause is a network issue preventing the model download.
Ensure the container can reach `huggingface.co`.

**Home Assistant does not discover the service** -- Verify the port is
reachable: `nc -zv <host> 10200`.  If running on a different machine,
ensure no firewall blocks the port.

**Slow first response** -- The first synthesis after startup includes a
model warmup phase (~1-2 s).  Subsequent requests are faster.
