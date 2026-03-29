use compare_mat_mul::{common::{MatMulEngine, ceil, initialize}, gpu::GPUEngine};
use criterion::{BenchmarkGroup, BenchmarkId, Criterion, criterion_group, criterion_main, measurement::Measurement};
use wgpu::{Device, util::DeviceExt};

fn bench_matmul(c: &mut Criterion) {
    let mut group = c.benchmark_group("mat_mul");
    let (device, queue) = initialize();

    let m: u32 = 512;
    let n: u32 = 512;
    let k: u32 = 512;

    bench_enginer(
        "ch1",
        GPUEngine::ch1(&device, &queue),
        MatMulConfig{ m: m, n: n, k: k, repeat: 100, workgroup_size: [ceil(m * n, 256), 1, 1], },
        &device,
        &mut group,
    );

    bench_enginer(
        "ch2",
        GPUEngine::ch2(&device, &queue),
        MatMulConfig{ m: m, n: n, k: k, repeat: 100, workgroup_size: [ceil(m, 256), n, 1], },
        &device,
        &mut group,
    );

    bench_enginer(
        "ch3",
        GPUEngine::ch3(&device, &queue),
        MatMulConfig{ m: m, n: n, k: k, repeat: 100, workgroup_size: [ceil(n, 16), ceil(n, 16), 1], },
        &device,
        &mut group,
    );

    bench_enginer(
        "ch4",
        GPUEngine::ch4(&device, &queue),
        MatMulConfig{ m: m, n: n, k: k, repeat: 100, workgroup_size: [ceil(n, 64), ceil(n, 64), 1], },
        &device,
        &mut group,
    );

    bench_enginer(
        "ch5",
        GPUEngine::ch5(&device, &queue),
        MatMulConfig{ m: m, n: n, k: k, repeat: 100, workgroup_size: [ceil(n, 64), ceil(n, 64), 1], },
        &device,
        &mut group,
    );

    group.finish();
}

struct MatMulConfig {
    m: u32,
    n: u32,
    k: u32,
    repeat: u32,
    workgroup_size: [u32; 3],
}

impl MatMulConfig {
    fn name(&self) -> String {
        format!("m{}_n{}_k{}", self.m, self.n, self.k)
    }
}

fn bench_enginer<T: MatMulEngine, M: Measurement>(
    func_name: &str,
    mut engine: T,
    config: MatMulConfig,
    device: &Device,
    group: &mut BenchmarkGroup<M>,
) {
    let m = config.m;
    let n = config.n;
    let k = config.k;
    let size_x = (m * k) as usize;
    let size_y = (k * n) as usize;
    let size_res = (m * n) as usize;

    let data_x = vec![1.0f32; size_x];
    let data_y = vec![1.0f32; size_y];

    let buffer_x = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("Buffer X"),
        contents: bytemuck::cast_slice(&data_x),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let buffer_y = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("Buffer Y"),
        contents: bytemuck::cast_slice(&data_y),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let buffer_res = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Buffer Result"),
        size: (size_res * 4) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });

    group.bench_with_input(
        BenchmarkId::new(func_name, config.name()),
        &config,
        |b, _| {
            b.iter(|| {
            for _ in 0..config.repeat {
                engine.register(&buffer_x, &buffer_y, m, n, k, config.workgroup_size, &buffer_res);
            }
            engine.execute();
            engine.wait();
        })
    });
}

criterion_group!(benches, bench_matmul);
criterion_main!(benches);
