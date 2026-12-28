// Only adapt the exact FP32 step graph exported by NealCaren. The graph
// header precedes the initializers. Its digest pins every node and constant,
// including the rotary dimensions and the 1/8 attention scale.
const MODEL_BYTES = 395687970;
const PREFIX_BYTES = 862539;
// The graph field starts at 20 with a five-byte length. After the last
// node are the graph name and first initializer tag. The opset follows it.
const GRAPH_LENGTH_OFFSET = 20;
const NODES_START = 25;
const NODES_END = PREFIX_BYTES - 15;
const OPSET_BYTES = 4;
const PREFIX_SHA256 = "9594fbbf0b971dba59e81a111462415bb6d2528763d73f9dfd7ae8525016b52b";
const text = new TextDecoder();
const utf8 = new TextEncoder();

function varint(n) {
    const bytes = [];
    while (n >= 128) {
        bytes.push(128 | (n & 127));
        n >>>= 7;
    }
    return [...bytes, n];
}

function field(tag, value) {
    const bytes = typeof value === "string" ? utf8.encode(value) : value;
    return [tag, ...varint(bytes.length), ...bytes];
}

function readUint(bytes, cursor) {
    let n = 0;
    for (let shift = 0; shift <= 28 && cursor.pos < bytes.length; shift += 7) {
        const b = bytes[cursor.pos++];
        n += (b & 127) * 2 ** shift;
        if (b < 128) return n;
    }
    throw new Error("Invalid ONNX integer");
}

// The nodes and graph fields used here have single-byte tags and length-delimited values.
function* fields(bytes) {
    const cursor = { pos: 0 };
    while (cursor.pos < bytes.length) {
        const start = cursor.pos;
        const tag = bytes[cursor.pos++];
        if (tag >= 128 || (tag & 7) !== 2) throw new Error("Unexpected ONNX field");
        const size = readUint(bytes, cursor);
        const end = cursor.pos + size;
        if (end > bytes.length) throw new Error("Truncated ONNX field");
        yield [tag, bytes.subarray(cursor.pos, end), start];
        cursor.pos = end;
    }
}

async function sha256(bytes) {
    const digest = await crypto.subtle.digest("SHA-256", bytes);
    return Array.from(new Uint8Array(digest), v => v.toString(16).padStart(2, "0")).join("");
}

function parseNode(bytes) {
    const node = { inputs: [], outputs: [], extra: [], name: "" };
    for (const [tag, value] of fields(bytes)) {
        if (tag === 10) node.inputs.push(text.decode(value));
        else if (tag === 18) node.outputs.push(text.decode(value));
        else {
            if (tag === 26) node.name = text.decode(value);
            node.extra.push(...field(tag, value));
        }
    }
    return node;
}

function encodeNode({ inputs, outputs, extra }) {
    return field(10, [...inputs.flatMap(s => field(10, s)), ...outputs.flatMap(s => field(18, s)), ...extra]);
}

// TensorProto: INT64 indices and shapes, or FP32 coefficients.
function constant(name, dims, float = false) {
    const data = new Uint8Array(dims.length * (float ? 4 : 8));
    const view = new DataView(data.buffer);
    if (float) dims.forEach((v, i) => view.setFloat32(i * 4, v, true));
    else dims.forEach((v, i) => view.setBigInt64(i * 8, BigInt(v), true));
    const tensor = [8, dims.length, 16, float ? 1 : 7, ...field(74, data)];
    const attribute = [...field(10, "value"), ...field(42, tensor), 160, 1, 4];
    return { inputs: [], outputs: [name], extra: [...field(34, "Constant"), ...field(42, attribute)] };
}

function operator(type, inputs, output, extra = []) {
    return { inputs, outputs: [output], extra: [...field(34, type), ...extra] };
}

// The fused operator reads one sine/cosine value per pair of channels.
// Reuse the model's original positions and frequencies for every layer.
function rotary(node, output) {
    const heads = [...field(10, "num_heads"), 24, 8, 160, 1, 2]; // AttributeProto INT
    return operator("RotaryEmbedding", [node.outputs[0], "/Unsqueeze_output_0", "cos", "sin"],
        output, [...field(42, heads), ...field(58, "com.microsoft")]);
}

// Rotate [batch, time, heads, 64] before the transpose. For each pair
// (a,b), compute (a*c - b*s, b*c + a*s). All 62 rotations can share
// the signed sine table. Keep both products separate from the addition.
function sharedRotation(node, output) {
    const input = node.inputs[0];
    const axis = [...field(10, "axis"), 24, 3, 160, 1, 2];
    const result = [operator("Gather", [input, "swap_halves"], output + "_swap", field(42, axis))];
    // Place the shared tables at first use. ORT then schedules the position
    // upload before the projections, keeping the last large buffers reusable.
    if (node.name === "/m/audio_tower/layers.0/self_attn/Transpose") {
        result.push(constant("angle_shape", [1, -1, 1, 64]),
            operator("Reshape", ["/m/audio_tower/rotary_emb/Cast_2_output_0", "angle_shape"], "cos"),
            operator("Reshape", ["/m/audio_tower/rotary_emb/Cast_3_output_0", "angle_shape"], "sin"),
            operator("Mul", ["sin", "sign"], "signed_sin"));
    }
    result.push(
        operator("Mul", [input, "cos"], output + "_cos"),
        operator("Mul", [output + "_swap", "signed_sin"], output + "_sin"),
        operator("Add", [output + "_cos", output + "_sin"], output + "_rotated"),
        { ...node, inputs: [output + "_rotated"], outputs: [output] },
    );
    return result;
}

function simplify(nodes, rotation) {
    const fused = rotation === "fused";
    const shared = rotation === "shared";
    const aliases = new Map();
    const result = [constant("split_heads", [0, 0, 8, 64]), constant("join_heads", [0, 0, 512]), constant("half", [32])];
    if (shared) {
        result.push(constant("swap_halves", Array.from({ length: 64 }, (_, i) => i ^ 32)),
            constant("sign", Array.from({ length: 64 }, (_, i) => i < 32 ? -1 : 1), true));
    }
    let score;
    for (const node of nodes) {
        const op = node.name.split("/self_attn/")[1];
        if (fused && node.name === "/m/audio_tower/rotary_emb/Concat_1") {
            result.push(constant("angles", [-1, 32]),
                operator("Reshape", [node.inputs[0], "angles"], "freq"),
                operator("Cos", ["freq"], "cos"), operator("Sin", ["freq"], "sin"));
            continue;
        }
        if ((fused || shared) && (op === "Transpose" || op === "Transpose_1")) {
            const output = node.name.slice(0, node.name.lastIndexOf("/") + 1) +
                (op === "Transpose" ? "Add_output_0" : "Add_1_output_0");
            if (shared) result.push(...sharedRotation(node, output));
            else result.push(node, rotary(node, output));
            continue;
        }
        if ((fused || shared) && (op === "Add" || op === "Add_1")) continue;
        // Zeros copy batch and time from the input, including the final short step.
        if (["Reshape", "Reshape_1", "Reshape_2"].includes(op)) node.inputs[1] = "split_heads";
        if (op === "Reshape_3") node.inputs[1] = "join_heads";
        // Rotary embedding spans all 64 channels. Drop the empty suffix and
        // its concatenation. Each half of the rotation has exactly 32 channels.
        if (["Slice", "Slice_2", "Concat_5", "Concat_6"].includes(op))
            aliases.set(node.outputs[0], node.inputs[0]);
        if (op === "Slice_4" || op === "Slice_6") node.inputs[2] = "half";
        if (op === "Slice_5" || op === "Slice_7") node.inputs[1] = "half";
        // Scale the 64-wide query by a power of two before QK^T. This avoids
        // reading and writing every element of the much larger score matrix.
        if (op === "MatMul") {
            score = node;
            continue;
        }
        if (op === "Mul_4") {
            if (node.inputs[0] !== score.outputs[0]) throw new Error("Unexpected attention input");
            node.inputs[0] = score.inputs[0];
            [node.outputs, score.outputs] = [score.outputs, node.outputs];
            score.inputs[0] = node.outputs[0];
            result.push(node, score);
            score = null;
            continue;
        }
        result.push(node);
    }
    // Follow the remaining dependencies backwards to remove unused shape work.
    const needed = new Set(["logits"]), kept = [];
    for (const node of result.reverse()) {
        if (!node.outputs.some(name => needed.has(name))) continue;
        node.inputs = node.inputs.map(name => aliases.get(name) ?? name);
        for (const name of node.inputs) needed.add(name);
        kept.push(encodeNode(node));
    }
    return kept.reverse();
}

export async function optimizeNemotron(bytes, fused = false) {
    if (bytes.length !== MODEL_BYTES || !globalThis.crypto?.subtle) return null;
    const prefix = bytes.subarray(0, PREFIX_BYTES);
    if (await sha256(prefix) !== PREFIX_SHA256)
        return null;

    const nodes = Array.from(fields(prefix.subarray(NODES_START, NODES_END)), ([, body]) => parseNode(body));
    const encoded = simplify(nodes, fused ? "fused" : "original");
    // Insert the extra operator set before the graph to avoid moving weights.
    const opset = fused ? field(66, [...field(10, "com.microsoft"), 16, 1]) : [];
    const saved = NODES_END - NODES_START - encoded.reduce((size, n) => size + n.length, 0);
    const header = new Uint8Array(PREFIX_BYTES - saved + opset.length);
    header.set(opset);
    header.set(prefix.subarray(0, GRAPH_LENGTH_OFFSET), opset.length);
    header.set(varint(MODEL_BYTES - NODES_START - OPSET_BYTES - saved), GRAPH_LENGTH_OFFSET + opset.length);
    let pos = NODES_START + opset.length;
    for (const node of encoded) {
        header.set(node, pos);
        pos += node.length;
    }
    header.set(prefix.subarray(NODES_END), pos);
    // The fetched buffer is private to this model load. Keep a small backup
    // for fallback and reuse the original 395 MB of initializer data in place.
    const backup = Uint8Array.from(prefix);
    const model = bytes.subarray(saved - opset.length);
    model.set(header);
    return { model, restore: () => bytes.set(backup) };
}

export async function createStepSession(bytes, create, fused = false) {
    let optimized;
    try {
        optimized = await optimizeNemotron(bytes, fused);
        if (optimized) return { session: await create(optimized.model), graph: fused ? "fused" : "optimized" };
    } catch (error) {
        optimized?.restore();
        console.warn("Using the original Nemotron graph", error);
    }
    return { session: await create(bytes), graph: "original" };
}

// ORT otherwise copies the complete serialized model into the WASM heap
// before parsing its initializers. Keep large tensors in the fetched file
// and pass ORT a small graph whose external_data entries point into it.
const GRAPH_TAIL_FIELDS = 1 + 415 + 2; // Graph name, initializers, input and output.
const EXTERNAL_PATH = "step.bin";
// Covers the nodes, small constants, every tensor's metadata and all ranges.
const EXTERNAL_SHA256 = "b991ec172f468793410eff91543fa89fbc3763c3b632b6734cac1fe2d917f582";

function property(key, value) {
    return field(106, [...field(10, key), ...field(18, String(value))]);
}

function externalTensor(tensor, offset) {
    // This export stores unpacked dimensions, FLOAT, name, then raw_data.
    const cursor = { pos: 0 };
    while (tensor[cursor.pos] === 8) {
        cursor.pos++;
        readUint(tensor, cursor);
    }
    if (tensor[cursor.pos++] !== 16 || tensor[cursor.pos++] !== 1 || tensor[cursor.pos++] !== 66)
        throw new Error("Unexpected Nemotron initializer");
    const nameLength = readUint(tensor, cursor);
    cursor.pos += nameLength;
    const meta = tensor.subarray(0, cursor.pos);
    if (meta.length > 1024 || tensor[cursor.pos++] !== 74) throw new Error("Missing tensor data");
    const length = readUint(tensor, cursor);
    if (cursor.pos + length !== tensor.length) throw new Error("Invalid tensor length");
    return field(42, [
        ...meta, ...property("location", EXTERNAL_PATH),
        ...property("offset", offset + cursor.pos), ...property("length", length),
        112, 1, // TensorProto.data_location = EXTERNAL
    ]);
}

async function externalGraph(bytes, shared) {
    const tail = bytes.subarray(NODES_END, MODEL_BYTES - OPSET_BYTES);
    const parts = [bytes.subarray(NODES_START, NODES_END)];
    for (const [tag, value, start] of fields(tail)) {
        if (parts.length > GRAPH_TAIL_FIELDS) return null;
        const end = value.byteOffset - tail.byteOffset + value.length;
        parts.push(tag === 42 && value.length >= 65536
            ? externalTensor(value, value.byteOffset - bytes.byteOffset)
            : tail.subarray(start, end));
    }
    const original = serializeGraph(bytes, parts);
    if (!original || await sha256(original) !== EXTERNAL_SHA256) return null;
    if (!shared) return original;
    // Verify all node names and external tensor ranges before rewriting.
    const nodes = Array.from(fields(parts[0]), ([, body]) => parseNode(body));
    return serializeGraph(bytes, [...simplify(nodes, "shared"), ...parts.slice(1)]);
}

function serializeGraph(bytes, parts) {
    const size = parts.reduce((n, part) => n + part.length, 0);
    if (size > 2 * 1024 * 1024) return null;
    const header = varint(size);
    const model = new Uint8Array(GRAPH_LENGTH_OFFSET + header.length + size + OPSET_BYTES);
    let pos = 0;
    for (const part of [bytes.subarray(0, GRAPH_LENGTH_OFFSET), header, ...parts, bytes.subarray(-OPSET_BYTES)]) {
        model.set(part, pos);
        pos += part.length;
    }
    return model;
}

// Takes ownership of a private model file. ORT has finished consuming its
// external data when create resolves. A failed attempt still needs the file.
export async function createExternalStepSession(bytes, create, shared = false) {
    if (bytes.length === MODEL_BYTES && globalThis.crypto?.subtle) {
        try {
            const model = await externalGraph(bytes, shared);
            if (model) {
                const session = await create(model, [{ path: EXTERNAL_PATH, data: bytes }]);
                if (bytes.byteLength === bytes.buffer.byteLength) {
                    try { bytes.buffer.transfer?.(0); }
                    catch { /* Non-transferable buffers are collected normally. */ }
                }
                return session;
            }
        } catch (error) {
            console.warn("Using embedded Nemotron weights", error);
        }
    }
    return create(bytes);
}
