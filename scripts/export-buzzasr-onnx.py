#!/usr/bin/env python3
"""Export a BuzzASR model (a Whisper-large-v3 fine-tune) to Dictate's ONNX layout.

BuzzASR replaces Whisper's tokenizer, so its special tokens sit at different
ids than whisper.cpp hard-codes; Dictate therefore runs it through ONNX Runtime
instead. This script writes, into --output:

  fp32/encoder.onnx(.data)  fp32: log-mel [1, 128, F] -> cross_k, cross_v
                            [layers, 1, F/2, d_model] (the decoder's
                            cross-attention keys/values, computed once)
  fp32/decoder.onnx(.data)  fp32: tokens [1, n], self_k/self_v cache
                            [layers, 1, T, d_model], cross_k, cross_v
                            -> last-position logits [1, vocab] and the
                            grown cache [layers, 1, T+n, d_model]
  encoder_int8.onnx(.data)  dynamic INT8 versions of both graphs
  decoder_int8.onnx(.data)
  mel_filters.npy           [128, 201] Slaney mel filters (float32)
  tokenizer.json            fast (byte-level BPE) tokenizer
  dictate.json              prompt ids, EOS, decode rules, feature settings

The fp32 graphs are only the quantizer's input; publish the other files.

Usage (needs torch, transformers, onnx, onnxruntime, numpy):
  python3 scripts/export-buzzasr-onnx.py --model BuzzASR/persian --output out/persian
  python3 scripts/export-buzzasr-onnx.py --model BuzzASR/persian --output out/persian --verify clip.wav
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import wave
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

LAYOUT_VERSION = 1


def attention(q, k, v, heads, mask=None):
    """Multi-head attention; `q` is already scaled. q [1, n, D], k/v [1, m, D]."""
    b, n, d = q.shape
    m = k.shape[1]
    hd = d // heads
    q = q.reshape(b, n, heads, hd).transpose(1, 2)
    k = k.reshape(b, m, heads, hd).transpose(1, 2)
    v = v.reshape(b, m, heads, hd).transpose(1, 2)
    weights = torch.matmul(q, k.transpose(-1, -2))
    if mask is not None:
        weights = weights + mask
    out = torch.matmul(torch.softmax(weights, dim=-1), v)
    return out.transpose(1, 2).reshape(b, n, d)


class Encoder(nn.Module):
    """Whisper encoder plus every decoder layer's cross-attention K/V.

    Accepts any even frame count up to 3000 (30 s); Dictate feeds the full
    30 s window, like the reference processor.
    """

    def __init__(self, model):
        super().__init__()
        self.enc = model.model.encoder
        self.cross = nn.ModuleList(layer.encoder_attn for layer in model.model.decoder.layers)
        self.heads = model.config.encoder_attention_heads

    def forward(self, mel):
        enc = self.enc
        x = F.gelu(enc.conv1(mel))
        x = F.gelu(enc.conv2(x))
        x = x.permute(0, 2, 1)
        x = x + enc.embed_positions.weight[: x.shape[1]]
        for layer in enc.layers:
            attn = layer.self_attn
            h = layer.self_attn_layer_norm(x)
            x = x + attn.out_proj(
                attention(attn.q_proj(h) * attn.scaling, attn.k_proj(h), attn.v_proj(h), self.heads)
            )
            h = layer.final_layer_norm(x)
            x = x + layer.fc2(F.gelu(layer.fc1(h)))
        x = enc.layer_norm(x)
        cross_k = torch.stack([c.k_proj(x) for c in self.cross])
        cross_v = torch.stack([c.v_proj(x) for c in self.cross])
        return cross_k, cross_v


class Decoder(nn.Module):
    """One decoder step (or the prompt) with a growing self-attention cache."""

    def __init__(self, model):
        super().__init__()
        self.dec = model.model.decoder
        self.heads = model.config.decoder_attention_heads
        # A separate (untied) copy so dynamic quantization turns the output
        # projection into an INT8 MatMul independently of the token Gather.
        self.proj = nn.Linear(model.config.d_model, model.config.vocab_size, bias=False)
        self.proj.weight = nn.Parameter(model.proj_out.weight.detach().clone())

    def forward(self, tokens, self_k, self_v, cross_k, cross_v):
        dec = self.dec
        past = self_k.shape[2]
        n = tokens.shape[1]
        positions = torch.arange(n, device=tokens.device) + past
        x = dec.embed_tokens(tokens) + dec.embed_positions.weight[positions]
        # Query i (absolute position past + i) sees keys 0..past + i.
        keys = torch.arange(past + n, device=tokens.device)
        mask = torch.where(
            keys[None, :] > positions[:, None],
            torch.tensor(-1e9, dtype=x.dtype),
            torch.tensor(0.0, dtype=x.dtype),
        )
        new_k = []
        new_v = []
        for i, layer in enumerate(dec.layers):
            attn = layer.self_attn
            h = layer.self_attn_layer_norm(x)
            k = torch.cat([self_k[i], attn.k_proj(h)], dim=1)
            v = torch.cat([self_v[i], attn.v_proj(h)], dim=1)
            new_k.append(k)
            new_v.append(v)
            x = x + attn.out_proj(attention(attn.q_proj(h) * attn.scaling, k, v, self.heads, mask))
            cross = layer.encoder_attn
            h = layer.encoder_attn_layer_norm(x)
            x = x + cross.out_proj(
                attention(cross.q_proj(h) * cross.scaling, cross_k[i], cross_v[i], self.heads)
            )
            h = layer.final_layer_norm(x)
            x = x + layer.fc2(F.gelu(layer.fc1(h)))
        x = dec.layer_norm(x[:, -1, :])
        return self.proj(x), torch.stack(new_k), torch.stack(new_v)


def load_model(name: str):
    from transformers import WhisperForConditionalGeneration

    model = WhisperForConditionalGeneration.from_pretrained(name, dtype=torch.float32)
    return model.eval()


def generation_settings(name: str) -> dict:
    """The raw generation_config.json (transformers 5 drops the Whisper keys)."""
    from huggingface_hub import hf_hub_download

    path = Path(name) / "generation_config.json"
    if not path.exists():
        path = Path(hf_hub_download(name, "generation_config.json"))
    return json.loads(path.read_text())


def prompt_ids(gen: dict) -> list[int]:
    """<|startoftranscript|> <|lang|> <|transcribe|> <|notimestamps|>."""
    lang_token = f"<|{gen['language']}|>"
    if lang_token not in gen.get("lang_to_id", {}):
        sys.exit(f"error: generation_config has no language token for {gen['language']!r}")
    return [
        gen["decoder_start_token_id"],
        gen["lang_to_id"][lang_token],
        gen["task_to_id"]["transcribe"],
        gen["no_timestamps_token_id"],
    ]


def check_parity(model, name: str) -> None:
    """The wrappers must match the reference model's logits before export."""
    torch.manual_seed(0)
    mel = torch.randn(1, model.config.num_mel_bins, 3000) * 0.5
    prompt = torch.tensor([prompt_ids(generation_settings(name))])
    with torch.no_grad():
        ref = model(input_features=mel, decoder_input_ids=prompt).logits[:, -1]
        cross_k, cross_v = Encoder(model)(mel)
        layers, d = model.config.decoder_layers, model.config.d_model
        empty = torch.zeros(layers, 1, 0, d)
        decoder = Decoder(model)
        logits, k, v = decoder(prompt[:, :2], empty, empty, cross_k, cross_v)
        logits, k, v = decoder(prompt[:, 2:], k, v, cross_k, cross_v)
    diff = (logits - ref).abs().max().item()
    print(f"parity: max |logit diff| = {diff:.2e}, argmax {logits.argmax().item()} vs {ref.argmax().item()}")
    if diff > 1e-2 or logits.argmax() != ref.argmax():
        sys.exit("error: ONNX wrapper does not match the reference model")


def export_graphs(model, out: Path) -> None:
    out = out / "fp32"
    out.mkdir(parents=True, exist_ok=True)
    layers, d = model.config.decoder_layers, model.config.d_model
    mel = torch.zeros(1, model.config.num_mel_bins, 3000)
    with torch.no_grad():
        torch.onnx.export(
            Encoder(model),
            (mel,),
            str(out / "encoder.onnx"),
            input_names=["mel"],
            output_names=["cross_k", "cross_v"],
            dynamic_axes={"mel": {2: "frames"}, "cross_k": {2: "positions"}, "cross_v": {2: "positions"}},
            opset_version=17,
            dynamo=False,
            external_data=True,
        )
        consolidate(out, "encoder")
        gc.collect()
        cross = torch.zeros(layers, 1, 1500, d)
        past = torch.zeros(layers, 1, 3, d)
        torch.onnx.export(
            Decoder(model),
            (torch.tensor([[1, 2]]), past, past, cross, cross),
            str(out / "decoder.onnx"),
            input_names=["tokens", "self_k", "self_v", "cross_k", "cross_v"],
            output_names=["logits", "new_self_k", "new_self_v"],
            dynamic_axes={
                "tokens": {1: "n"},
                "self_k": {2: "past"},
                "self_v": {2: "past"},
                "cross_k": {2: "positions"},
                "cross_v": {2: "positions"},
                "new_self_k": {2: "total"},
                "new_self_v": {2: "total"},
            },
            opset_version=17,
            dynamo=False,
            external_data=True,
        )
        consolidate(out, "decoder")


def consolidate(out: Path, name: str) -> None:
    """The TorchScript exporter writes one file per weight; keep one .data file."""
    import onnx

    path = out / f"{name}.onnx"
    graph = onnx.load(str(path))
    for stray in out.iterdir():
        if stray.suffix not in (".onnx", ".data"):
            stray.unlink()
    onnx.save_model(
        graph, str(path), save_as_external_data=True, all_tensors_to_one_file=True, location=f"{name}.onnx.data"
    )


def quantize(out: Path) -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    for name in ("encoder", "decoder"):
        quantize_dynamic(
            str(out / "fp32" / f"{name}.onnx"),
            str(out / f"{name}_int8.onnx"),
            weight_type=QuantType.QInt8,
            op_types_to_quantize=["MatMul", "Gather"],
            use_external_data_format=True,
            extra_options={"MatMulConstBOnly": True},
        )


def write_assets(name: str, out: Path) -> None:
    from transformers import WhisperFeatureExtractor, WhisperTokenizerFast

    extractor = WhisperFeatureExtractor.from_pretrained(name)
    filters = np.asarray(extractor.mel_filters, dtype=np.float32).T.copy()
    np.save(out / "mel_filters.npy", filters)

    tokenizer = WhisperTokenizerFast.from_pretrained(name)
    tokenizer.backend_tokenizer.save(str(out / "tokenizer.json"))

    gen = generation_settings(name)
    prompt = prompt_ids(gen)
    max_positions = 448
    meta = {
        "layout": LAYOUT_VERSION,
        "source_model": name,
        "language": gen["language"],
        "prompt_ids": prompt,
        "eos_token_id": gen["eos_token_id"],
        # Whisper's decoder has 448 positions, the prompt included.
        "max_new_tokens": max_positions - len(prompt),
        # Plain greedy decoding. The model card's `generate` call adds
        # repetition_penalty=1.2 and no_repeat_ngram_size=3, but those delete
        # real repeats ("ask what you can do [for] your country") and scored
        # worse in Dictate's check (English 5.4% vs 4.1% WER, Persian 10.6%
        # vs 9.9%). The Rust engine still honors both keys.
        "repetition_penalty": 1.0,
        "no_repeat_ngram_size": 0,
        "suppress_tokens": list(gen.get("suppress_tokens") or []),
        "begin_suppress_tokens": list(gen.get("begin_suppress_tokens") or []),
        "sampling_rate": extractor.sampling_rate,
        "n_fft": extractor.n_fft,
        "hop_length": extractor.hop_length,
        "num_mel_bins": extractor.feature_size,
        "chunk_length_s": extractor.chunk_length,
        "overlap_chunk_second": 5,
        "min_energy_window_samples": 1600,
        # Whisper fine-tunes invent text for silence and noise, so Dictate
        # decodes a window only when the voice detector hears at least this
        # much speech in it.
        "min_speech_ms": 100,
        "decoder_layers": 32,
        "d_model": 1280,
    }
    (out / "dictate.json").write_text(json.dumps(meta, indent=2) + "\n")


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path)) as wav:
        if wav.getframerate() != 16000 or wav.getnchannels() != 1 or wav.getsampwidth() != 2:
            sys.exit(f"error: {path} must be 16 kHz mono 16-bit WAV")
        data = np.frombuffer(wav.readframes(wav.getnframes()), dtype=np.int16)
    return data.astype(np.float32) / 32768.0


def ort_transcribe(out: Path, samples: np.ndarray, suffix: str) -> str:
    """Reference ONNX Runtime decode, mirroring Dictate's Rust engine."""
    import onnxruntime as ort
    from transformers import WhisperFeatureExtractor, WhisperTokenizerFast

    meta = json.loads((out / "dictate.json").read_text())
    extractor = WhisperFeatureExtractor(feature_size=meta["num_mel_bins"])
    mel = extractor(samples, sampling_rate=16000, return_tensors="np").input_features.astype(np.float32)
    enc = ort.InferenceSession(str(out / f"encoder{suffix}.onnx"))
    dec = ort.InferenceSession(str(out / f"decoder{suffix}.onnx"))
    cross_k, cross_v = enc.run(None, {"mel": mel})
    ids = list(meta["prompt_ids"])
    empty = np.zeros((meta["decoder_layers"], 1, 0, meta["d_model"]), dtype=np.float32)
    k, v = empty, empty
    feed = ids
    generated: list[int] = []
    for step in range(meta["max_new_tokens"]):
        logits, k, v = dec.run(
            None,
            {"tokens": np.array([feed], dtype=np.int64), "self_k": k, "self_v": v, "cross_k": cross_k, "cross_v": cross_v},
        )
        logits = logits[0].astype(np.float64)
        logits = apply_rules(logits, ids, step, meta)
        nxt = int(np.argmax(logits))
        if nxt == meta["eos_token_id"]:
            break
        generated.append(nxt)
        ids.append(nxt)
        feed = [nxt]
    tokenizer = WhisperTokenizerFast(tokenizer_file=str(out / "tokenizer.json"))
    return tokenizer.decode(generated, skip_special_tokens=True).strip()


def apply_rules(logits, ids, step, meta):
    penalty = meta["repetition_penalty"]
    for token in set(ids):
        logits[token] = logits[token] / penalty if logits[token] > 0 else logits[token] * penalty
    n = meta["no_repeat_ngram_size"]
    if n > 0 and len(ids) + 1 >= n:
        prefix = tuple(ids[len(ids) - n + 1 :])
        for i in range(len(ids) - n + 1):
            if tuple(ids[i : i + n - 1]) == prefix:
                logits[ids[i + n - 1]] = -np.inf
    for token in meta["suppress_tokens"]:
        logits[token] = -np.inf
    if step == 0:
        for token in meta["begin_suppress_tokens"]:
            logits[token] = -np.inf
    return logits


def verify(name: str, out: Path, wavs: list[Path]) -> None:
    """Compare the INT8 graphs with transformers. The reference model is freed
    before ONNX Runtime loads, so both never sit in memory together."""
    from transformers import WhisperProcessor

    meta = json.loads((out / "dictate.json").read_text())
    model = load_model(name)
    processor = WhisperProcessor.from_pretrained(name)
    references = []
    for wav in wavs:
        feats = processor(read_wav(wav), sampling_rate=16000, return_tensors="pt").input_features
        with torch.no_grad():
            ids = model.generate(
                feats,
                num_beams=1,
                no_repeat_ngram_size=meta["no_repeat_ngram_size"],
                repetition_penalty=meta["repetition_penalty"],
            )
        references.append(processor.batch_decode(ids, skip_special_tokens=True)[0].strip())
    del model
    gc.collect()
    same = 0
    for wav, reference in zip(wavs, references):
        onnx_text = ort_transcribe(out, read_wav(wav), "_int8")
        same += onnx_text == reference
        print(f"{wav.name}\n  transformers: {reference}\n  onnx int8:    {onnx_text}")
    print(f"identical transcripts: {same}/{len(wavs)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="Hugging Face id, e.g. BuzzASR/persian")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--verify", nargs="*", type=Path, help="16 kHz mono WAVs to compare against transformers")
    parser.add_argument("--skip-export", action="store_true", help="only verify an existing export")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.skip_export:
        model = load_model(args.model)
        check_parity(model, args.model)
        export_graphs(model, args.output)
        del model
        gc.collect()
        quantize(args.output)
        write_assets(args.model, args.output)
        print(f"wrote {args.output}")
    if args.verify:
        verify(args.model, args.output, args.verify)


if __name__ == "__main__":
    main()
