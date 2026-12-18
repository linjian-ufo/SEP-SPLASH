"""Build a local, decoder-free Qwen4 acoustic adapter. No network access.

Input files and licenses are listed in docs/AUDIO.md. The offline conversion
uses a Qwen4 embedding table and a fixed alignment vocabulary. Neither a tokenizer
nor a decoder is included in the output. No user audio is used for conversion.
"""
import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import sentencepiece as spm
from safetensors import safe_open
from tokenizers import Tokenizer

from fetch_audio import EXPECTED

HEADER = struct.Struct("<8sIIIIQ32s")
VOICE_DIM = 25056
EVENT_DIM = 528
EVENT_SLOTS = 4


def read_embeddings(path):
    if path.suffix.lower() == ".gguf":
        import gguf
        reader = gguf.GGUFReader(str(path))
        tensor = next(t for t in reader.tensors if t.name == "token_embd.weight")
        if int(tensor.shape[0]) != 2048 or int(tensor.shape[1]) < 248000:
            raise ValueError("A Qwen4-35B-A3B embedding table is required")
        return lambda ids: gguf.quants.dequantize(tensor.data[ids], tensor.tensor_type)

    # Read only the BF16 embedding slice. No loading model code or pickle.
    with path.open("rb") as fp:
        length, = struct.unpack("<Q", fp.read(8))
        if length > 100_000_000:
            raise ValueError("Invalid safetensors header length")
        header = json.loads(fp.read(length))
    table = next(t for name, t in header.items() if name.endswith(".embed_tokens.weight"))
    if table["dtype"] != "BF16" or table["shape"] != [248320, 2048]:
        raise ValueError("Expected the BF16 Qwen4-35B-A3B embedding shard")
    start, end = table["data_offsets"]
    if start < 0 or end - start != 248320 * 2048 * 2 or length + 8 + end > path.stat().st_size:
        raise ValueError("Invalid Qwen4 embedding offsets")
    data = np.memmap(path, mode="r", dtype="<u2", offset=8 + length + start, shape=(248320, 2048))
    return lambda ids: (data[ids].astype("<u4") << 16).view("<f4")


def matrices(root, qwen, tokenizer):
    """Construct a dense soft projection once. No labels are selected during inference."""
    read = read_embeddings(qwen)
    tok = Tokenizer.from_file(str(tokenizer))
    if tok.token_to_id("<|im_end|>") != 248046:
        raise ValueError("Expected a compatible Qwen4 tokenizer")
    vocab = spm.SentencePieceProcessor(
        model_file=str(root / "sense-info/chn_jpn_yue_eng_ko_spectok.bpe.model"))
    if vocab.get_piece_size() != 25055:
        raise ValueError("Unexpected acoustic basis")
    phrases = [vocab.id_to_piece(i).replace("▁", " ") for i in range(3, 24880)]
    symbols = [x.ids for x in tok.encode_batch(phrases, add_special_tokens=False)]
    labels = json.loads((root / "ast/config.json").read_text(encoding="utf-8"))["id2label"]
    event = [tok.encode(" " + labels[str(i)].split(",")[0].strip().lower(),
                        add_special_tokens=False).ids[:EVENT_SLOTS] for i in range(527)]
    space = tok.encode(" ", add_special_tokens=False).ids[0]
    ids = sorted({space} | {v for a in symbols + event for v in a})
    if not ids or ids[0] < 0 or ids[-1] >= 248045:
        raise ValueError("Invalid control ID in projection")
    values = read(ids)
    if values.shape != (len(ids), 2048) or not np.isfinite(values).all():
        raise ValueError("Invalid Qwen embedding data")
    lookup = dict(zip(ids, values))
    voice = np.zeros((VOICE_DIM, 2048), np.float32)
    for i, group in enumerate(symbols, 3):
        if group:
            voice[i] = np.mean([lookup[j] for j in group], axis=0)
    env = np.zeros((EVENT_DIM, EVENT_SLOTS, 2048), np.float32)
    for i, group in enumerate(event):
        for k in range(EVENT_SLOTS):
            env[i, k] = lookup[group[k] if k < len(group) else space]
    # A joint projection for adjacent speech frames. All paths are retained,
    # including uncertain alternatives. No words are selected during inference.
    char_index = {vocab.id_to_piece(i): i for i in range(3, 24880)
                  if len(vocab.id_to_piece(i)) == 1}
    both = []
    for i in range(248045):
        string = tok.decode([i])
        if 2 <= len(string) <= 4 and all("\u4e00" <= c <= "\u9fff" and c in char_index for c in string):
            both.append((i, [char_index[c] for c in string]))
    both.sort(key=lambda row: len(row[1]))
    if [sum(len(s) == n for _, s in both) for n in [2, 3, 4]] != [28200, 11824, 6408]:
        raise ValueError("Incompatible joint acoustic basis in tokenizer")
    links = np.zeros((len(both), 4), dtype="<u2")
    for i, (_, path) in enumerate(both):
        links[i, :len(path)] = path
    return voice, env, links, read([i for i, _ in both])


def mel_bank(mels):
    def mel(f):
        return 1127.0 * np.log1p(f / 700.0)
    bins = np.linspace(mel(20), mel(8000), mels + 2)
    v = (mel(np.arange(257) * 16000 / 512)[:, None] - bins[1:-1]) / (bins[1] - bins[0])
    return np.maximum(1.0 - np.abs(v), 0.0).T.astype("<f4")


def pack(root, qwen, tokenizer, out):
    for relative, digest in EXPECTED.items():
        with (root / relative).open("rb") as fp:
            if hashlib.file_digest(fp, "sha256").hexdigest() != digest:
                raise ValueError(f"Unexpected weights or metadata in {relative}")
    if out.exists():
        raise FileExistsError(f"Choose a new adapter path or move {out} aside first")
    out.parent.mkdir(parents=True, exist_ok=True)
    voice, env, links, joint = matrices(root, qwen, tokenizer)
    sha = hashlib.sha256()
    with out.open("xb") as fp:
        fp.write(bytes(HEADER.size))

        def emit(x, full=False):
            x = np.ascontiguousarray(x, dtype="<f4")
            if not np.isfinite(x).all():
                raise ValueError("Non-finite parameter")
            if full:
                raw = x.tobytes()
            else:
                bits = x.view("<u4")
                raw = ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype("<u2").tobytes()
            fp.write(raw)
            sha.update(raw)

        basis = -2 * np.pi / 512 * np.outer(np.arange(400), np.arange(257))
        emit(np.stack((np.cos(basis), np.sin(basis)), axis=-1), full=True)
        emit(np.stack((np.hamming(400), np.hanning(400))), full=True)
        emit(mel_bank(80), full=True)
        emit(mel_bank(128), full=True)
        cmvn = (root / "sense-info/am.mvn").read_text(encoding="utf-8").splitlines()
        for i in (4, 6):
            v = cmvn[i].split()[3:-1]
            if len(v) != 560:
                raise ValueError("Unexpected CMVN shape")
            emit(v, full=True)
        times = np.arange(1, 513)[:, None] * np.exp(-np.arange(280) * np.log(10000.0) / 279)
        emit(np.concatenate((np.sin(times), np.cos(times)), 1), full=True)

        with safe_open(root / "sense/model.safetensors", framework="np") as sv:
            def pair(key):
                emit(sv.get_tensor(key + ".weight"))
                emit(sv.get_tensor(key + ".bias"))

            emit(sv.get_tensor("embed.weight")[[0, 1, 2, 15]], full=True)
            for i in range(70):
                if i == 50:
                    pair("encoder.after_norm")
                block = "encoders0.0" if i == 0 else (
                    f"encoders.{i-1}" if i < 50 else f"tp_encoders.{i-50}")
                key = f"encoder.{block}."
                pair(key + "norm1")
                pair(key + "self_attn.linear_q_k_v")
                emit(sv.get_tensor(key + "self_attn.fsmn_block.weight"))
                pair(key + "self_attn.linear_out")
                pair(key + "norm2")
                pair(key + "feed_forward.w_1")
                pair(key + "feed_forward.w_2")
            pair("encoder.tp_norm")
            emit(np.pad(sv.get_tensor("ctc.ctc_lo.weight"), ((0, 1), (0, 0))))
            emit(np.pad(sv.get_tensor("ctc.ctc_lo.bias"), (0, 1), constant_values=-1e4))
            emit(voice)
        with safe_open(root / "ast/model.safetensors", framework="np") as ast:
            def tensor(key):
                return ast.get_tensor("audio_spectrogram_transformer." + key)

            def params(key):
                emit(tensor(key + ".weight"))
                emit(tensor(key + ".bias"))

            params("embeddings.patch_embeddings.projection")
            emit(tensor("embeddings.cls_token"))
            emit(tensor("embeddings.distillation_token"))
            emit(tensor("embeddings.position_embeddings"))
            for i in range(12):
                key = f"encoder.layer.{i}."
                params(key + "layernorm_before")
                for field in ("weight", "bias"):
                    emit(np.concatenate([tensor(key + "attention.attention." + part + "." + field)
                                         for part in ("query", "key", "value")]))
                params(key + "attention.output.dense")
                params(key + "layernorm_after")
                params(key + "intermediate.dense")
                params(key + "output.dense")
            params("layernorm")
            emit(ast.get_tensor("classifier.layernorm.weight"))
            emit(ast.get_tensor("classifier.layernorm.bias"))
            emit(np.pad(ast.get_tensor("classifier.dense.weight"), ((0, 1), (0, 0))))
            emit(np.pad(ast.get_tensor("classifier.dense.bias"), (0, 1), constant_values=-1e4))
            emit(env)
        raw = links.tobytes()
        fp.write(raw)
        sha.update(raw)
        emit(joint)
        total = fp.tell()
        fp.seek(0)
        fp.write(HEADER.pack(b"SPLAUD03", 16000, VOICE_DIM, EVENT_DIM, 2048, total, sha.digest()))
    print("Created local audio adapter", total, "bytes. Payload SHA-256", sha.hexdigest())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--sources", required=True, type=Path)
    cli.add_argument("--qwen", required=True, type=Path, help="Qwen4 embedding shard or first GGUF shard")
    cli.add_argument("--tokenizer", required=True, type=Path, help="Compatible Qwen4 tokenizer.json")
    cli.add_argument("--out", type=Path, default=Path("qwen4-direct-audio.bin"))
    args = cli.parse_args()
    pack(args.sources, args.qwen, args.tokenizer, args.out)
