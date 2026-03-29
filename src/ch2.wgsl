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

var<workgroup> tile_x: array<f32, 256>;

@compute @workgroup_size(256, 1)
fn mat_mul_nn(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(workgroup_id) workgroup_id: vec3<u32>
) {
    let row_idx = workgroup_id.y; 
    let col_idx = global_id.x;

    var acc = 0f;
    for (var step = 0u; step < params.k; step += 256u) {
        if (row_idx < params.m && (step + local_id.x) < params.k) {
            tile_x[local_id.x] = x[row_idx * params.k + (step + local_id.x)];
        } else {
            tile_x[local_id.x] = 0f;
        }

        workgroupBarrier();

        for (var i = 0u; i < 256u; i++) {
            let k_idx = step + i;
            if (k_idx < params.k && col_idx < params.n) {
                acc += tile_x[i] * y[k_idx * params.n + col_idx];
            }
        }

        workgroupBarrier();
    }

    if (row_idx < params.m && col_idx < params.n) {
        result[row_idx * params.n + col_idx] = acc;
    }
}
