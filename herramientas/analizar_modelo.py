"""Extracts the TFLite model embedded in an Edge Impulse .h file and prints
per-layer shapes and MAC counts. Uses only the standard library."""
import re
import struct
import sys

header_path = sys.argv[1]
src = open(header_path, encoding="utf-8").read()
body = src[src.index("[] = {") : ]
body = body[: body.index("};")]
data = bytes(int(h, 16) for h in re.findall(r"0x([0-9a-fA-F]{2})", body))
print(f"model bytes: {len(data)}  identifier: {data[4:8]}")

u8 = lambda p: data[p]
i8 = lambda p: struct.unpack_from("<b", data, p)[0]
u16 = lambda p: struct.unpack_from("<H", data, p)[0]
i32 = lambda p: struct.unpack_from("<i", data, p)[0]
u32 = lambda p: struct.unpack_from("<I", data, p)[0]


def field(table, idx):
    vt = table - i32(table)
    vt_size = u16(vt)
    off_pos = 4 + 2 * idx
    if off_pos >= vt_size:
        return None
    off = u16(vt + off_pos)
    return table + off if off else None


def ref(pos):
    return pos + u32(pos)


def vec(table, idx):
    p = field(table, idx)
    if p is None:
        return None, 0
    v = ref(p)
    return v + 4, u32(v)


def vec_tables(table, idx):
    start, n = vec(table, idx)
    return [ref(start + 4 * k) for k in range(n)] if start else []


def vec_i32(table, idx):
    start, n = vec(table, idx)
    return [i32(start + 4 * k) for k in range(n)] if start else []


def string(table, idx):
    start, n = vec(table, idx)
    return data[start : start + n].decode(errors="replace") if start else ""


def scalar(table, idx, reader, default=0):
    p = field(table, idx)
    return reader(p) if p is not None else default


OPS = {0: "ADD", 1: "AVERAGE_POOL_2D", 2: "CONCATENATION", 3: "CONV_2D",
       4: "DEPTHWISE_CONV_2D", 6: "DEQUANTIZE", 9: "FULLY_CONNECTED",
       17: "MAX_POOL_2D", 18: "MUL", 22: "RESHAPE", 25: "SOFTMAX",
       40: "MEAN", 114: "QUANTIZE"}
TYPES = {0: "f32", 2: "i32", 3: "u8", 7: "i16", 9: "i8"}
PAD = {0: "SAME", 1: "VALID"}
ACT = {0: "-", 1: "RELU", 2: "RELU_N1_TO_1", 3: "RELU6"}

model = u32(0)
opcodes = []
for oc in vec_tables(model, 1):
    dep = scalar(oc, 0, i8)
    new = scalar(oc, 3, i32)
    opcodes.append(max(dep, new))

subgraph = vec_tables(model, 2)[0]
tensors = []
for t in vec_tables(subgraph, 0):
    tensors.append({"shape": vec_i32(t, 0), "type": TYPES.get(scalar(t, 1, u8), "?"),
                    "name": string(t, 3)})

total_macs = 0
print(f"\n{'#':>2} {'op':<18} {'entrada':<16} {'salida':<16} {'kernel':<10} {'stride':<6} {'pad':<5} {'tipo':<4} {'MMAC':>8}")
for k, op in enumerate(vec_tables(subgraph, 3)):
    code = opcodes[scalar(op, 0, u32)]
    name = OPS.get(code, f"op{code}")
    ins = vec_i32(op, 1)
    outs = vec_i32(op, 2)
    x = tensors[ins[0]]
    y = tensors[outs[0]]
    kernel = stride = pad = ""
    macs = 0
    if name in ("CONV_2D", "DEPTHWISE_CONV_2D"):
        w = tensors[ins[1]]["shape"]
        opts = ref(field(op, 4))
        pad = PAD.get(scalar(opts, 0, i8), "?")
        stride = f"{scalar(opts, 1, i32)}x{scalar(opts, 2, i32)}"
        kh, kw = w[1], w[2]
        kernel = f"{kh}x{kw}"
        oh, ow, oc_ = y["shape"][1], y["shape"][2], y["shape"][3]
        if name == "CONV_2D":
            macs = oh * ow * oc_ * kh * kw * x["shape"][3]
        else:
            macs = oh * ow * oc_ * kh * kw
    elif name == "FULLY_CONNECTED":
        w = tensors[ins[1]]["shape"]
        macs = w[0] * w[1]
    elif name == "MAX_POOL_2D":
        opts = ref(field(op, 4))
        pad = PAD.get(scalar(opts, 0, i8), "?")
        stride = f"{scalar(opts, 1, i32)}x{scalar(opts, 2, i32)}"
        kernel = f"{scalar(opts, 3, i32)}x{scalar(opts, 4, i32)}"
    total_macs += macs
    shape = lambda s: "x".join(map(str, s[1:])) if s else ""
    print(f"{k:>2} {name:<18} {shape(x['shape']):<16} {shape(y['shape']):<16} {kernel:<10} {stride:<6} {pad:<5} {x['type']:<4} {macs/1e6:>8.2f}")

print(f"\nTOTAL: {total_macs/1e6:.1f} MMAC")
