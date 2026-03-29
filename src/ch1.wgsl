struct Params {
    m: u32,
    n: u32,
    k: u32,
    _pad: u32,
};

@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> y: array<f32>;
@group(0) @binding(2) var<storage, read_write> result: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size(256, 1)
fn mat_mul_nn(@builtin(global_invocation_id) id: vec3<u32>) {
    let index = id.x;
    if (index >= arrayLength(&result)) {
        return;
    }

    let row_idx = index / params.n;
    let col_idx = index % params.n;

    var acc = 0f;
    for (var i = 0u; i < params.k; i++) {
        let x_index = (row_idx * params.k + i);
        let y_index = (i * params.n + col_idx);
        acc += x[x_index] * y[y_index];
    }
    result[index] = acc;
}
