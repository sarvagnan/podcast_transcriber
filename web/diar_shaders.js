// ONNX Runtime Web 1.31.1 FP32 MatMul. The dense and eight-head
// variants use the same tile but different shape and batch indexing.
// Keep whitespace identical to the runtime for the exact source check.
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

const stock = `      for (var i = 0; i < rowPerThread; i = i + 1) {
        let ACached = mm_Asub[tileRow + i][k];
        acc[i] = BCached0 * ACached.x + acc[i];
        acc[i] = BCached1 * ACached.y + acc[i];
        acc[i] = BCached2 * ACached.z + acc[i];
        acc[i] = BCached3 * ACached.w + acc[i];
      }`;

// Keep the four multiplies per row in order. Give each accumulator
// a constant index so the GPU compiler can keep it in registers.
const expanded = Array.from({ length: 4 }, (_, row) => `      {
        let ACached = mm_Asub[tileRow + ${row}][k];
        acc[${row}] = BCached0 * ACached.x + acc[${row}];
        acc[${row}] = BCached1 * ACached.y + acc[${row}];
        acc[${row}] = BCached2 * ACached.z + acc[${row}];
        acc[${row}] = BCached3 * ACached.w + acc[${row}];
      }`).join("\n");

function matmul(batched, tile) {
    return `const workgroup_size_x: u32 = 8;
const workgroup_size_y: u32 = 8;
const workgroup_size_z: u32 = 1;
@group(0) @binding(0) var<storage, read> a: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> b: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> output: array<vec4<f32>>;
struct Uniforms {
${batched ? `  a_shape: vec4<u32>,
  a_stride: vec3<u32>,
  b_shape: vec4<u32>,
  b_stride: vec3<u32>,` : `  a_shape: vec3<u32>,
  a_stride: vec2<u32>,
  b_shape: vec2<u32>,
  b_stride: u32,`}
  output_shape: vec3<u32>,
  output_stride: vec2<u32>,
${batched ? `  batch_dims_shape: vec2<u32>,
  batch_dims_stride: u32,` : `  batch_dims_shape: u32,`}
  dim_a_outer: u32,
  dim_b_outer: u32,
  dim_inner: u32,
  logical_dispatch_x: u32,
  logical_dispatch_y: u32,
  logical_dispatch_z: u32,
  splits_per_batch: u32
};
@group(0) @binding(3) var<uniform> uniforms: Uniforms;

alias a_value_t = vec4<f32>;
${batched ? `alias a_indices_t = vec4<u32>;` : `alias a_indices_t = vec3<u32>;`}
alias a_element_t = f32;
fn i2o_a(indices : a_indices_t)->u32 {
${batched ? `  return indices[0] * uniforms.a_stride[0] + indices[1] * uniforms.a_stride[1] + indices[2] * uniforms.a_stride[2] + indices[3];` : `  return indices[0] * uniforms.a_stride[0] + indices[1] * uniforms.a_stride[1] + indices[2];`}
}
fn get_a_by_indices(indices_fnarg: a_indices_t)->a_value_t {
  return a[i2o_a(indices_fnarg)];
}
alias b_value_t = vec4<f32>;
${batched ? `alias b_indices_t = vec4<u32>;` : `alias b_indices_t = vec2<u32>;`}
fn i2o_b(indices : b_indices_t)->u32 {
${batched ? `  return indices[0] * uniforms.b_stride[0] + indices[1] * uniforms.b_stride[1] + indices[2] * uniforms.b_stride[2] + indices[3];` : `  return indices[0] * uniforms.b_stride + indices[1];`}
}
fn get_b_by_indices(indices_fnarg: b_indices_t)->b_value_t {
  return b[i2o_b(indices_fnarg)];
}
alias output_value_t = vec4<f32>;
alias output_indices_t = vec3<u32>;
alias output_element_t = f32;
fn i2o_output(indices : output_indices_t)->u32 {
  return indices[0] * uniforms.output_stride[0] + indices[1] * uniforms.output_stride[1] + indices[2];
}
fn set_output_by_indices(indices: output_indices_t, value: output_value_t) {
  output[i2o_output(indices)]=value;
}
${batched ? `alias batch_dims_indices_t = vec2<u32>;
fn o2i_batch_dims(offset : u32)->batch_dims_indices_t {
  var indices: batch_dims_indices_t;
  var current = offset;
  indices[0] = current / uniforms.batch_dims_stride;
  current = current % uniforms.batch_dims_stride;
  indices[1] = current;
  return indices;
}` : `alias batch_dims_indices_t = u32;`}

fn mm_readA(batch: i32, row: i32, colIn: i32 , batch_indices: batch_dims_indices_t) -> vec4<output_element_t> {
     var value = vec4<output_element_t>(0);
    let col = colIn * 4;
    if(row < i32(uniforms.dim_a_outer) && col < i32(uniforms.dim_inner)) {
        var a_indices: a_indices_t;
if (uniforms.a_shape[0] != 1) {
${batched ? `a_indices[0]= batch_indices [0];` : `a_indices[0]= batch_indices ;`}
} else {
a_indices[0]=0;
}
${batched ? `if (uniforms.a_shape[1] != 1) {
a_indices[1]= batch_indices [1];
} else {
a_indices[1]=0;
}
` : ""}
${batched ? `a_indices[2]=u32(row);
a_indices[3]=u32(colIn);` : `a_indices[1]=u32(row);
a_indices[2]=u32(colIn);`}
        value = get_a_by_indices(a_indices);
    }
    return value;
}

fn mm_readB(batch: i32, row: i32, colIn: i32 , batch_indices: batch_dims_indices_t) -> vec4<output_element_t> {
     var value = vec4<output_element_t>(0);
    let col = colIn * 4;
    if(row < i32(uniforms.dim_inner) && col < i32(uniforms.dim_b_outer)) {
        var b_indices: b_indices_t;
${batched ? `if (uniforms.b_shape[0] != 1) {
b_indices[0]= batch_indices [0];
} else {
b_indices[0]=0;
}
if (uniforms.b_shape[1] != 1) {
b_indices[1]= batch_indices [1];
} else {
b_indices[1]=0;
}
` : ""}
${batched ? `b_indices[2]=u32(row);
b_indices[3]=u32(colIn);` : `b_indices[0]=u32(row);
b_indices[1]=u32(colIn);`}
        value = get_b_by_indices(b_indices);
    }
    return value;
}

fn mm_write(batch: i32, row: i32, colIn: i32, valueIn: output_value_t) {
  let col = colIn * 4;
  if(row < i32(uniforms.dim_a_outer) && col < i32(uniforms.dim_b_outer)) {
    var value = valueIn;
    let coords = vec3(u32(batch), u32(row), u32(colIn));
${"    "}
    set_output_by_indices(coords, value);
  }
}

var<workgroup> mm_Asub: array<array<vec4<a_element_t>, 8>, 32>;
var<workgroup> mm_Bsub: array<array<vec4<a_element_t>, 8>, 32>;
const rowPerThread = 4;
const colPerThread = 4;
const innerElementSize = 4;
const tileInner = 32;
@compute @workgroup_size(workgroup_size_x, workgroup_size_y, workgroup_size_z)
fn main(@builtin(global_invocation_id) global_id : vec3<u32>,
        @builtin(workgroup_id) workgroup_id : vec3<u32>,
        @builtin(local_invocation_index) local_idx : u32,
        @builtin(local_invocation_id) local_id : vec3<u32>,
        @builtin(num_workgroups) num_workgroups : vec3<u32>) {
  let workgroup_idx = workgroup_id.z * num_workgroups[0] * num_workgroups[1] + workgroup_id.y * num_workgroups[0] + workgroup_id.x;
  let global_idx = workgroup_idx * (workgroup_size_x * workgroup_size_y * workgroup_size_z) + local_idx;
  let logical_workgroup_id_z = workgroup_idx / (uniforms.logical_dispatch_x * uniforms.logical_dispatch_y);
  let logical_workgroup_id_y = (workgroup_idx % (uniforms.logical_dispatch_x * uniforms.logical_dispatch_y)) / uniforms.logical_dispatch_x;
  let logical_workgroup_id_x = (workgroup_idx % (uniforms.logical_dispatch_x * uniforms.logical_dispatch_y)) % uniforms.logical_dispatch_x;
  let logical_workgroup_id = vec3u(logical_workgroup_id_x, logical_workgroup_id_y, logical_workgroup_id_z);
  const workgroupSize = vec3u(workgroup_size_x, workgroup_size_y, workgroup_size_z);
  let logical_global_id = logical_workgroup_id * workgroupSize + local_id;
  let localRow = i32(local_id.y);
  let tileRow = localRow * rowPerThread;
  let tileCol = i32(local_id.x);
  let globalRow = i32(logical_global_id.y) * rowPerThread;
  let globalCol = i32(logical_global_id.x);
  let globalRowStart = i32(logical_workgroup_id.y) * 32;
  let globalColStart = i32(logical_workgroup_id.x) * 32;
  var acc: array<vec4<a_element_t>, rowPerThread>;
  let num_tiles = (uniforms.dim_inner - 1) / tileInner + 1;
  var kStart = 0;
  let batch = i32(logical_global_id.z);
${batched ? `  let batchIndices = o2i_batch_dims(u32(batch));` : `  let batchIndices = u32(batch);`}
  let tileRowB = localRow * 4;
  for (var t = 0; t < i32(num_tiles); t = t + 1) {
    for (var innerRow = 0; innerRow < rowPerThread; innerRow = innerRow + 1) {
      let inputRow = tileRow + innerRow;
      let inputCol = tileCol;
      mm_Asub[inputRow][inputCol] = mm_readA(batch, globalRow + innerRow, kStart / innerElementSize + inputCol, batchIndices);
    }
    for (var innerRow = 0; innerRow < 4; innerRow = innerRow + 1) {
      let inputRow = tileRowB + innerRow;
      let inputCol = tileCol;
     mm_Bsub[inputRow][inputCol] = mm_readB(batch, kStart + inputRow, globalCol, batchIndices);
    }
    kStart = kStart + tileInner;
    workgroupBarrier();
    for (var k = 0; k < tileInner / innerElementSize; k = k + 1) {
      let BCached0 = mm_Bsub[k * innerElementSize][tileCol];
      let BCached1 = mm_Bsub[k * innerElementSize + 1][tileCol];
      let BCached2 = mm_Bsub[k * innerElementSize + 2][tileCol];
      let BCached3 = mm_Bsub[k * innerElementSize + 3][tileCol];
${tile}
    }
    workgroupBarrier();
  }
  for (var innerRow = 0; innerRow < rowPerThread; innerRow = innerRow + 1) {
    mm_write(batch, globalRow + innerRow, globalCol, acc[innerRow]);
  }

}
`;
}

export const projection = { reference: matmul(false, stock), shader: matmul(false, expanded) };
export const attention = { reference: matmul(true, stock), shader: matmul(true, expanded) };
