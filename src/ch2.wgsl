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

var<workgroup> cache: array<f32, 256>;

@compute @workgroup_size(256, 1)
fn mat_mul_nn(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(workgroup_id) workgroup_id: vec3<u32>
) {
    let x_row_idx = global_id.x;
    let y_col_idx = workgroup_id.y;

    var acc = 0f;
    for (var step = 0u; step < params.k; step += 256u) {
        let y_row_idx = step + local_id.x;
        if (y_row_idx < params.k && y_col_idx < params.n) {
            cache[local_id.x] = y[y_row_idx * params.n + y_col_idx];
        } else {
            cache[local_id.x] = 0f;
        }
        workgroupBarrier();

        for (var i = 0u; i < 256; i++) {
            let x_index = x_row_idx * params.k + step + i;
            if (x_row_idx < params.m && step + i < params.k) {
                acc += x[x_index] * cache[i];
            }
        }
        workgroupBarrier();
    }

    if (x_row_idx < params.m && y_col_idx < params.n) {
        let result_index = x_row_idx * params.n + y_col_idx;
        result[result_index] = acc;
    }
}
