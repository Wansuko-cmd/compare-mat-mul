use std::sync::Arc;

use wgpu::{Buffer, Device, Queue};

pub trait MatMulEngine {
    fn execute(
        &self,
        x: Buffer, y: Buffer,
        m: u32, n: u32, k:u32,
        result: Buffer,
    );

    fn wait(&self);
}

pub fn initialize() -> (Arc<Device>, Arc<Queue>) {
    pollster::block_on(_initialize())
}

async fn _initialize() -> (Arc<Device>, Arc<Queue>) {
            let instance = wgpu::Instance::default();
        let request = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await;
        let adapter = match request {
            Ok(adapter) => adapter,
            Err(_) => {
                eprintln!("Warning: SW GPU will be used.");
                instance
                    .request_adapter(&wgpu::RequestAdapterOptions {
                        power_preference: wgpu::PowerPreference::HighPerformance,
                        compatible_surface: None,
                        force_fallback_adapter: true,
                    })
                    .await
                    .unwrap()
            },
        };

        let limits = adapter.limits();
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("Runtime:new"),
                required_features: wgpu::Features::empty(),
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
                required_limits: wgpu::Limits {
                    max_storage_buffer_binding_size: limits.max_storage_buffer_binding_size,
                    max_buffer_size: limits.max_buffer_size,
                    ..wgpu::Limits::defaults()
                },
                memory_hints: Default::default(),
                trace: wgpu::Trace::Off,
            })
            .await
            .unwrap();

        (Arc::new(device), Arc::new(queue))
}
