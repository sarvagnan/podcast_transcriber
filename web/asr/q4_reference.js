// MatMulNBitsWideTile emitted by ONNX Runtime Web 1.31.1 for Nano.
// Preserve the exact source, including whitespace. This is also the
// compatibility check for the shader compiled during real inference.
/*
MIT License

Copyright (c) Microsoft Corporation

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/
// The runtime emits two variants of the same kernel. Keep their shared
// bindings and load/store code together so both exact matches stay auditable.
function wideTile(subgroups, accumulate) {
    return `enable f16;
${subgroups ? "enable subgroups;\n" : ""}const workgroup_size_x: u32 = 128;
const workgroup_size_y: u32 = 1;
const workgroup_size_z: u32 = 1;
@group(0) @binding(0) var<storage, read> input_a: array<vec4<f16>>;
@group(0) @binding(1) var<storage, read> input_b: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> scales: array<f16>;
@group(0) @binding(3) var<storage, read> zero_points: array<u32>;
@group(0) @binding(4) var<storage, read_write> output: array<f16>;
struct Uniforms {
  Batch: u32,
  M: u32,
  N: u32,
  K_of_a: u32,
  K_of_b: u32,
  n_blocks_per_col: u32,
  zero_blocks_per_col: u32,
  num_N_tile: u32,
  num_M_tile: u32,
  weight_idx: u32
};
@group(0) @binding(5) var<uniform> uniforms: Uniforms;

alias input_a_value_t = vec4<f16>;
alias input_a_element_t = f16;
alias input_b_value_t = vec4<u32>;
alias input_b_element_t = u32;
alias scales_value_t = f16;
alias scales_element_t = f16;
alias zero_points_value_t = u32;
alias zero_points_element_t = u32;
alias output_value_t = f16;
alias output_element_t = f16;

const KAVecSizeForBlock32 = 8u;

const kTileM : u32 = 32;
const kTileN : u32 = 128;

alias acc_element_t = output_element_t;
fn load_zero(row : u32, col : u32, r_dim : u32, c_dim : u32) -> output_element_t {
  const elements_in_uint32 = 8u;
  const bits : u32 = 4;

  if (row < r_dim && col < c_dim) {
    let offset = row * c_dim + col;
    let array_index = offset / elements_in_uint32;
    let component_index = offset % elements_in_uint32;
    let packed_value = zero_points[array_index];

    let shift_amount = component_index * bits;

    let masked_value = (packed_value >> shift_amount) & 0xF;
    return output_element_t(masked_value);
  }

  return output_element_t();
}
fn load_a(batch : u32, row : u32, col : u32) -> input_a_value_t {
  if (batch < uniforms.Batch && row < uniforms.M && col < uniforms.K_of_a) {
    let offset = batch * uniforms.M * uniforms.K_of_a + row * uniforms.K_of_a + col;
    return input_a[offset];
  }
  return input_a_value_t();
}

fn load_scale(row : u32, block_idx : u32) -> output_element_t {
  if (row < uniforms.N && block_idx < uniforms.n_blocks_per_col) {
    let offset = row * uniforms.n_blocks_per_col + block_idx;
    return scales[offset];
  }
  return output_element_t();
}

fn write_output(batch : u32, row : u32, col : u32, value : output_element_t) {
  if (batch < uniforms.Batch && row < uniforms.M && col < uniforms.N) {
    let offset = batch * uniforms.M * uniforms.N + row * uniforms.N + col;
    output[offset]=value;;
  }
}

fn load_b(row : u32, block_idx : u32) -> vec4<input_b_element_t> {
  if (row < uniforms.N && block_idx < uniforms.K_of_b) {
    let offset = row * uniforms.K_of_b + block_idx;
    return input_b[offset];
  }
  return vec4<input_b_element_t>();
}

fn dequantize(packed_data : u32,
              zero_point : output_element_t,
              scale : output_element_t) -> mat2x4<output_element_t> {
  let lower : vec4<u32> = unpack4xU8(packed_data & 0x0F0F0F0Fu);
  let upper : vec4<u32> = unpack4xU8((packed_data >> 4u) & 0x0F0F0F0Fu);

  let zero_matrix : mat2x4<output_element_t> = mat2x4<output_element_t>(
                        zero_point, zero_point, zero_point, zero_point,
                        zero_point, zero_point, zero_point, zero_point);

  var dequantized_values : mat2x4<output_element_t> = mat2x4<output_element_t>(
                               output_element_t(lower[0]), output_element_t(upper[0]),
                               output_element_t(lower[1]), output_element_t(upper[1]),
                               output_element_t(lower[2]), output_element_t(upper[2]),
                               output_element_t(lower[3]), output_element_t(upper[3]));

  dequantized_values = (dequantized_values - zero_matrix) * scale;
  return dequantized_values;
}
var<workgroup> a_data_tile : array<array<array<input_a_value_t, 2u>, kTileM>, KAVecSizeForBlock32 / 2u>;


@compute @workgroup_size(workgroup_size_x, workgroup_size_y, workgroup_size_z)
fn main(@builtin(global_invocation_id) global_id : vec3<u32>,
        @builtin(workgroup_id) workgroup_id : vec3<u32>,
        @builtin(local_invocation_index) local_idx : u32,
        @builtin(local_invocation_id) local_id : vec3<u32>,
${subgroups ? `        @builtin(subgroup_invocation_id) sg_id : u32,
        @builtin(subgroup_size) sg_size : u32,
` : ""}        @builtin(num_workgroups) num_workgroups : vec3<u32>) {
  let workgroup_idx = workgroup_id.z * num_workgroups[0] * num_workgroups[1] + workgroup_id.y * num_workgroups[0] + workgroup_id.x;
  let global_idx = workgroup_idx * (workgroup_size_x * workgroup_size_y * workgroup_size_z) + local_idx;

  let batch = workgroup_idx / (uniforms.num_M_tile * uniforms.num_N_tile);
  let row = ((workgroup_idx / uniforms.num_N_tile) % uniforms.num_M_tile) * kTileM;
  let col = (workgroup_idx % uniforms.num_N_tile) * kTileN;

${subgroups ? "  let capped_sg_id = min(sg_id, kTileM - 1u);\n" : ""}  var results : array<acc_element_t, kTileM>;
  for (var block_idx = 0u; block_idx < uniforms.n_blocks_per_col; block_idx++) {

    for (var a_row_base = 0u; a_row_base < kTileM; a_row_base += workgroup_size_x / KAVecSizeForBlock32) {
      let a_row_idx = a_row_base + local_idx / KAVecSizeForBlock32;
      let a_col_idx = local_idx % KAVecSizeForBlock32;
      a_data_tile[a_col_idx / 2u][a_row_idx][a_col_idx % 2u] = load_a(batch,
                                                                      row + a_row_idx,
                                                                      block_idx * KAVecSizeForBlock32 + a_col_idx);
    }
    workgroupBarrier();

    let b_row = col + local_idx;
    let scale = load_scale(b_row, block_idx);
    let zero_point = load_zero(b_row, block_idx, uniforms.N, uniforms.zero_blocks_per_col);
    let b_data = load_b(b_row, block_idx);

    for (var b_idx = 0u; b_idx < KAVecSizeForBlock32 / 2u; b_idx++) {
      let b_dequantized = dequantize(b_data[b_idx], zero_point, scale);
${accumulate}
    }
    workgroupBarrier();
  }

  for (var m_idx = 0u; m_idx < kTileM; m_idx++) {
    write_output(batch, row + m_idx, col + local_idx, output_element_t(results[m_idx]));
  }

}
`;
}

export const ortShader = wideTile(true, `      let a = a_data_tile[b_idx][capped_sg_id];
      for (var m_idx = 0u; m_idx < kTileM; m_idx++) {

        results[m_idx] += dot(vec4<acc_element_t>(subgroupShuffle(a[0], m_idx)), vec4<acc_element_t>(b_dequantized[0])) +
                          dot(vec4<acc_element_t>(subgroupShuffle(a[1], m_idx)), vec4<acc_element_t>(b_dequantized[1]));
      }`);

function accumulate(row) {
    return `        let a = a_data_tile[b_idx][${row}];
        results[${row}] += dot(vec4<acc_element_t>(a[0]), vec4<acc_element_t>(b_dequantized[0])) +
                          dot(vec4<acc_element_t>(a[1]), vec4<acc_element_t>(b_dequantized[1]));`;
}

export const portableShader = wideTile(false, `      for (var m_idx = 0u; m_idx < kTileM; m_idx++) {
${accumulate("m_idx")}
      }`);

// Constant indices let the compiler keep the 32 accumulators in registers.
// Only unroll across independent rows, preserving each FP16 reduction.
export const unrolledShader = wideTile(false, Array.from({ length: 32 }, (_, i) =>
    `      {
${accumulate(i + "u")}
      }`).join("\n"));
