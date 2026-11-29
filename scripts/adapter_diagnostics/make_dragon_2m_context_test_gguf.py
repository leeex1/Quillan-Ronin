#!/usr/bin/env python3
"""Create a TEST-ONLY context-extended copy of the clean Dragon GGUF.

Does not modify the delivered Ollama blob or any Modelfile. Patches only GGUF KV
metadata on a copy so llama-server will not cap the slot context to 8192, allowing
a full canonical-system identity probe on this box.
"""

import gc
from pathlib import Path
from typing import Any

import gguf


def copy_gguf_field(writer: gguf.GGUFWriter, key: str, field: Any) -> None:
    val = field.contents()
    ftype = field.types[0] if field.types else None
    if ftype == gguf.GGUFValueType.ARRAY:
        writer.add_array(key, val)
    elif ftype == gguf.GGUFValueType.STRING:
        writer.add_string(key, str(val))
    elif ftype == gguf.GGUFValueType.BOOL:
        writer.add_bool(key, bool(val))
    elif ftype == gguf.GGUFValueType.UINT8:
        writer.add_uint8(key, int(val))
    elif ftype == gguf.GGUFValueType.INT8:
        writer.add_int8(key, int(val))
    elif ftype == gguf.GGUFValueType.UINT16:
        writer.add_uint16(key, int(val))
    elif ftype == gguf.GGUFValueType.INT16:
        writer.add_int16(key, int(val))
    elif ftype == gguf.GGUFValueType.UINT32:
        writer.add_uint32(key, int(val))
    elif ftype == gguf.GGUFValueType.INT32:
        writer.add_int32(key, int(val))
    elif ftype == gguf.GGUFValueType.FLOAT32:
        writer.add_float32(key, float(val))
    elif ftype == gguf.GGUFValueType.UINT64:
        writer.add_uint64(key, int(val))
    elif ftype == gguf.GGUFValueType.INT64:
        writer.add_int64(key, int(val))
    elif ftype == gguf.GGUFValueType.FLOAT64:
        writer.add_float64(key, float(val))
    else:
        raise RuntimeError(f"unsupported GGUF field type for {key}: {ftype}")


SRC = Path(
    r"C:\Users\Admin\.ollama\models\blobs"
    r"\sha256-89056211c7c712d163f68242223aaf2fee22bef5c6388d0971c131142f25bc01"
)
DST = Path(
    r"F:\02_QUILLAN\exports\diagnostics"
    r"\test_only_dragon_clean_weights_ctx262144_yarn32.gguf"
)
TARGET_CTX = 262144
ORIG_CTX = 8192
FACTOR = TARGET_CTX / ORIG_CTX


def main() -> int:
    if not SRC.exists():
        print(f"source_missing={SRC}")
        return 2
    if DST.exists():
        print(f"refusing_existing={DST}")
        return 2

    reader = gguf.GGUFReader(str(SRC))
    arch = reader.fields["general.architecture"].contents()
    writer = gguf.GGUFWriter(str(DST), arch=arch)
    ctx_key = f"{arch}.context_length"
    rope_type = f"{arch}.rope.scaling.type"
    rope_factor = f"{arch}.rope.scaling.factor"
    rope_orig = f"{arch}.rope.scaling.original_context_length"
    yarn_fast = f"{arch}.rope.scaling.yarn_beta_fast"
    yarn_slow = f"{arch}.rope.scaling.yarn_beta_slow"
    override = {
        "GGUF.version",
        "GGUF.tensor_count",
        "GGUF.kv_count",
        "general.architecture",
        ctx_key,
        rope_type,
        rope_factor,
        rope_orig,
        yarn_fast,
        yarn_slow,
    }

    for key, field in reader.fields.items():
        if key in override:
            continue
        copy_gguf_field(writer, key, field)

    writer.add_uint32(ctx_key, TARGET_CTX)
    writer.add_string(rope_type, "yarn")
    writer.add_float32(rope_factor, FACTOR)
    writer.add_uint32(rope_orig, ORIG_CTX)
    writer.add_float32(yarn_fast, 32.0)
    writer.add_float32(yarn_slow, 1.0)

    for tensor in reader.tensors:
        writer.add_tensor(tensor.name, tensor.data, raw_dtype=tensor.tensor_type)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    mmap_obj = getattr(getattr(reader, "data", None), "_mmap", None)
    del reader
    gc.collect()
    if mmap_obj is not None:
        mmap_obj.close()

    print(f"written={DST}")
    print(f"bytes={DST.stat().st_size}")
    print(f"context_length={TARGET_CTX}")
    print(f"rope_type=yarn factor={FACTOR} orig={ORIG_CTX} beta_fast=32 beta_slow=1")
    print("delivered_blob_unchanged=true")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
