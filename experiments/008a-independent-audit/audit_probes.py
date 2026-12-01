"""Bounded input, lifecycle, interactive, numerical and tokenizer checks on a built baseline."""

import argparse
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile


MODEL = "build/models/SmolLM2-135M-Instruct-Q4_0.gguf"


def forth(root, directory, module, source, *, model=False):
    script = directory / "probe.fs"
    open_model = f's" {MODEL}" brain-open\n' if model else ""
    script.write_text(f's" {root / "src" / module}" included\n{open_model}{source}\nbye\n')
    run = subprocess.run(
        ["gforth-fast", str(script)], cwd=root, env=dict(os.environ, FORTHBRAIN_LIBDIR=str(root / "build")),
        capture_output=True, text=True, timeout=30,
    )
    if run.returncode:
        raise RuntimeError(run.stderr + run.stdout)
    return [line.rstrip() for line in run.stdout.splitlines() if line.startswith("AUDIT ")]


def gguf_string(data):
    return struct.pack("<Q", len(data)) + data


def gguf(root, name, metadata, tensors=()):
    header = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(metadata)))
    for key, kind, value in metadata:
        header.extend(gguf_string(key.encode()) + struct.pack("<I", kind) + value)
    payload = bytearray()
    for key, dims, kind, size in tensors:
        header.extend(gguf_string(key.encode()))
        header.extend(struct.pack("<I", len(dims)))
        header.extend(struct.pack("<" + "Q" * len(dims) + "IQ", *dims, kind, len(payload)))
        payload.extend(bytes((size + 31) // 32 * 32))
    header.extend(bytes(-len(header) % 32))
    path = root / name
    path.write_bytes(header + payload + bytes(32))
    return path


def input_checks(root, directory):
    broken = directory / "short-header.gguf"
    broken.write_bytes(b"GGUF\x03\x00\x00\x00")
    truncation = forth(root, directory, "brain.fs", f"""
: open-test s" {broken}" brain-open ;
' open-test catch ." AUDIT short_header " 0<> . brain-open? . cr
""")
    # Small short array with known extra bytes fully inside this mapping.
    # Reject it by type/length before any tokenizer processing uses adjacent bytes.
    vocab = [(b"a", b"b"), (b"a b",)]
    tokenizer = gguf(directory, "metadata.gguf", [
        ("tokenizer.ggml.model", 8, gguf_string(b"gpt2")),
        ("tokenizer.ggml.pre", 8, gguf_string(b"smollm")),
        ("tokenizer.ggml.tokens", 9, struct.pack("<IQ", 8, 2) + b"".join(map(gguf_string, vocab[0]))),
        ("tokenizer.ggml.merges", 9, struct.pack("<IQ", 8, 1) + gguf_string(vocab[1][0])),
        ("tokenizer.ggml.token_type", 9, struct.pack("<IQi", 5, 1, 1)),
    ])
    tokenizer_result = forth(root, directory, "tokenizer.fs", f"""
s" {tokenizer}" brain-open
' tok-init catch ." AUDIT short_token_type_array " 0<> . tok-ready @ . cr
tok-free brain-close
""")
    # Stop at a boundary spy before any projection sees the incompatible descriptor.
    dims = {"block_count": 1, "embedding_length": 32, "feed_forward_length": 32,
            "attention.head_count": 1, "attention.head_count_kv": 1, "rope.dimension_count": 32}
    metadata = [("general.architecture", 8, gguf_string(b"llama"))]
    metadata += [(f"llama.{key}", 4, struct.pack("<I", val)) for key, val in dims.items()]
    metadata.extend([
        ("llama.attention.layer_norm_rms_epsilon", 6, struct.pack("<f", 1e-5)),
        ("llama.rope.freq_base", 6, struct.pack("<f", 100000)),
    ])
    tensors = [(f"blk.0.{name}.weight", (32,), 0, 128) for name in ("attn_norm", "ffn_norm")]
    tensors.extend((f"blk.0.{name}.weight", (32, 32), 2, 32 * 18) for name in (
        "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down",
    ))
    tensors.append(("blk.0.attn_q.weight", (32, 31), 2, 31 * 18))
    matrix = gguf(directory, "matrix.gguf", metadata, tensors)
    matrix_result = forth(root, directory, "transformer-block.fs", f"""
s" {matrix}" brain-open 1 tb-alloc
create hidden-in 128 allot hidden-in 128 erase
create hidden-out 128 allot
: reached-projection {{ w x y m k }}
  ." AUDIT dispatched_projection_m_k " m . k . cr -4101 throw ;
' reached-projection matvec-use
: test-block hidden-in hidden-out 0 1 0 transformer-block-forward ;
' test-block catch ." AUDIT block_status " . cr
matvec-restore tb-free brain-close
""")
    return truncation + tokenizer_result + matrix_result


def pool_check(root, directory):
    return forth(root, directory, "interactive-gemv.fs", """
create w 18 allot w 18 erase
create x 34 allot x 34 erase
create y 4 allot
: failing-kernel { w x y m k } m if -4102 throw then ;
1 pool-init
' failing-kernel matvec-parallel-kernel
: submit w x y 1 32 pool-gemv ;
' submit catch ." AUDIT pool_fault_and_busy " . pool-busy @ . cr
' submit catch ." AUDIT pool_retry_rejected " 0<> . cr
pool-destroy
""")


def cache_checks(root, directory):
    return forth(root, directory, "generate-cached.fs", """
8 cgen-alloc
0 cgen-stream-on !
create ids 504 , 3575 , 282 ,
: force-260 2drop 260 ;
' force-260 sampler-use
ids 3 1 cgen-from-tokens drop
." AUDIT initial_history_pending " kv-length . cgen-pending-tok @ . cr
action-of op-transformer-block-cached constant original-block
variable fail-at-one
: fault-in-replay { inp out pos layer }
  fail-at-one @ pos 1 = and layer 0= and if -4103 throw then
  inp out pos layer original-block execute ;
' fault-in-replay is op-transformer-block-cached
." AUDIT stale_xt " kv-valid? . cr
: attempt-step 260 0 model-cached-step ;
' attempt-step catch ." AUDIT stale_step_rejected " 0<> . cr
: rebuild cgen-logits-buf kv-rebuild ;
rebuild
." AUDIT successful_rebuild " kv-length . kv-valid? . cr
1 fail-at-one ! kv-invalidate
' rebuild catch ." AUDIT failed_rebuild " . kv-length . kv-valid? . cgen-pending-tok @ . cr
0 fail-at-one !
: show-history kv-history dup . 0 ?do dup i cells + @ . loop drop cr ;
1 cgen-continue ." AUDIT continued_count_and_history " . show-history
cgen-free brain-close
""", model=True)


def interactive_checks(root, directory):
    return forth(root, directory, "act-probe.fs", f"""
s" {root / "src/sampler.fs"}" included
1 model-alloc 8 kv-alloc
create ids 504 , 3575 , 282 ,
model-vocab-size 4 * constant out-size
create baseline out-size allot
create changed out-size allot
create check-out out-size allot
: prefill-into {{ out }} kv-reset ids 3 out model-cached-prefill ;
: same-logits? out-size rot out-size compare 0= ;
baseline prefill-into
model-use-portable attn-use-portable
." AUDIT portable_invalidates " kv-valid? 0= . cr
check-out kv-rebuild
." AUDIT portable_finite_top " check-out model-vocab-size sample-greedy . cr
model-use-native attn-use-neon-stages
check-out kv-rebuild
." AUDIT restored_native_bytes " baseline check-out same-logits? . cr
action-of op-silu-mul constant old-silu
variable called
fvariable gain
0.5e gain f!
: new-silu {{ g u dst n }}
  g u dst n old-silu execute  1 called +!
  dst sf@ gain f@ f* dst sf! ;
' new-silu is op-silu-mul
." AUDIT user_xt_invalidates " kv-valid? 0= . cr
changed kv-rebuild
." AUDIT custom_used_and_changed " called @ . changed baseline same-logits? 0= . cr
0e gain f!
." AUDIT same_xt_unobserved " kv-valid? . cr
kv-invalidate check-out kv-rebuild
." AUDIT mutable_rebuild_changed " changed check-out same-logits? 0= . cr
changed prefill-into
." AUDIT replays_equal " changed check-out same-logits? . cr
old-silu is op-silu-mul
act-obs-alloc 2 act-obs-enable changed prefill-into
22 75 act-obs@ fconstant observed
." AUDIT observation_preserves_logits " changed baseline same-logits? . cr
22 75 ACT-OP-ADD ACT-POS-EXACT 2 0.25e act-int-set
check-out kv-rebuild
." AUDIT local_delta_and_changed_logits " 22 75 act-obs@ observed f- f. check-out baseline same-logits? 0= . cr
0 0.5e act-int-val!
." AUDIT builtin_mutation_invalidates " kv-valid? 0= . cr
act-int-clear act-restore
check-out kv-rebuild
." AUDIT restored_activation_bytes " check-out baseline same-logits? . cr
: custom-token 2drop 260 ;
' custom-token sampler-use
." AUDIT sampler_keeps_valid_cache " kv-valid? . check-out model-vocab-size op-select-token . cr
sampler-restore
." AUDIT sampler_restored " sampler-current ' sample-greedy = . cr
brain-gen-id @ constant previous-brain
brain-close
s" {MODEL}" brain-open
." AUDIT reopen_id_and_stale " brain-gen-id @ previous-brain - . kv-valid? . cr
act-obs-free kv-free model-free brain-close
""", model=True)


def streaming_check(root, directory):
    return forth(root, directory, "generate-cached.fs", """
8 cgen-alloc
create ids 504 ,
create a $c3 c,  create b $a9 c,
create pieces 2 cells allot
a 1 pieces 1 false false tok-encode drop
b 1 pieces cell+ 1 false false tok-encode drop
variable picked
: force-pieces 2drop pieces picked @ cells + @ 1 picked +! ;
' force-pieces sampler-use
." AUDIT one_shot [" ids 1 2 cgen-from-tokens drop ." ]" cr
0 picked !
." AUDIT split [" ids 1 1 cgen-from-tokens drop 1 cgen-continue drop ." ]" cr
." AUDIT split_pending_length " cgen-pending-tok @ . kv-length . cr
cgen-free brain-close
""", model=True)


def numerical_checks(root, directory):
    return forth(root, directory, "model-forward.fs", """
create input 128 allot
create portable 36 allot
create native 36 allot
create w 20 allot
: fp32-input { x } 32 0 do x s>f input i 4 * + sf! loop ;
: quantize
  input portable 32 quantize-f32>q8_1-scalar
  input native 32 quantize-f32>q8_1-forth-neon ;
: print-scales ( a -- ) dup u16@ . 2 + u16@ . ;
2047 fp32-input quantize
." AUDIT near_s_overflow_portable_native " portable print-scales native print-scales cr
2048 fp32-input quantize
." AUDIT s_overflow_portable_native " portable print-scales native print-scales cr
w 20 $11 fill $3c00 w u16! 0 w 2 + u16!
." AUDIT finite_input_dot " w native 32 dot-q4_1-q8_1 f. cr
1 fp32-input $7fc00000 input l!
quantize
." AUDIT nan_portable_native " portable print-scales native print-scales
portable 5 + s8@ . native 5 + s8@ . cr
""")


def tokenizer_checks(root, directory):
    reference = root / "build/llama-capture-tok-gen"
    # The pinned Unicode splitter may group unassigned codepoints differently.
    cases = {
        "case_and_apostrophe": "I'll, I'LL, I’ll; we're, WE'RE".encode(),
        "mixed_separators": "alpha\u00a0beta\u2009 \r\n\tgamma\u2028δ".encode(),
        "unicode_numbers": "Ⅻ₀٣ 𝟡 ²42４".encode(),
        "joiners_and_marks": "👩🏽‍💻e\u0301|한☃️".encode(),
        "unassigned": " !\u0378!!x|\U0010ffff??".encode(),
        "control_in_text": b"a <|im_end|><repo_name><reponame>  b",
        "invalid_utf8_diagnostic": b"a\x00 \xc0\xaf \xed\xa0\x80 \xe2\x82Z \xff",
        "long_word_limit": b"a" * 4097,
        "positive": b" positive",
        "negative": b" negative",
        "positive_in_context": b"The sentiment is positive",
        "negative_in_context": b"The sentiment is negative",
        "answer_prefix": b"The sentiment is",
        "generosity_ids": b" A B generous selfish",
    }
    results = {}
    for name, text in cases.items():
        parse = name == "control_in_text"
        data = directory / "token-input.txt"
        data.write_bytes(text)
        ll = subprocess.run(
            [str(reference), "--encode", MODEL, "0", str(int(parse)), str(data)],
            cwd=root, capture_output=True, text=True, timeout=15, check=True,
        )
        ll_lines = dict(line.split("=", 1) for line in ll.stdout.splitlines() if "=" in line)
        observed = forth(root, directory, "tokenizer.fs", f"""
tok-init
create txt {len(text)} allot create ids {len(text) + 1} cells allot
s" {data}" r/o open-file throw constant input-file
txt {len(text)} input-file read-file throw constant size
input-file close-file throw
: encode txt size ids {len(text) + 1} {"true" if parse else "false"} false tok-encode ;
: print-tokens ['] encode catch ?dup if ." AUDIT rejected " . cr exit then
  ." AUDIT ids " 0 ?do ids i cells + @ . loop cr ;
print-tokens tok-free brain-close
""", model=True)
        ref_ids = [int(item) for item in ll_lines["IDS"].split(",") if item]
        result = observed[0].split()[1:]
        actual = list(map(int, result[1:])) if result[0] == "ids" else None
        results[name] = dict(
            input_hex=text.hex() if len(text) < 100 else None, input_bytes=len(text),
            parse_special=parse, forth=actual, llama_cpp=ref_ids if len(ref_ids) < 60 else None,
            llama_cpp_count=len(ref_ids), ids_equal=actual == ref_ids,
            rejection=result[1] if actual is None else None,
        )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    args = parser.parse_args()
    root = args.checkout.resolve()
    with tempfile.TemporaryDirectory(prefix="fb-audit-probes-") as folder:
        directory = Path(folder)
        results = {
            "public_input_and_mapped_boundaries": input_checks(root, directory),
            "pool_fault": pool_check(root, directory),
            "cache_rebuild_fault": cache_checks(root, directory),
            "interactive": interactive_checks(root, directory),
            "streaming": streaming_check(root, directory),
            "numeric_ranges": numerical_checks(root, directory),
            "tokenizer": tokenizer_checks(root, directory),
        }
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
