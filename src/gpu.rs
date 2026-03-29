use crate::common::MatMulEngine;

use wgpu::{BindGroupLayout, Buffer, CommandEncoder, ComputePipeline, Device, Queue, util::DeviceExt};

pub struct GPUEngine {
    device: Device,
    queue: Queue,

    mat_mul_nn: ComputePipeline,
    bind_group_layout: BindGroupLayout,
    encoder: Option<CommandEncoder>,
}

impl GPUEngine {
    pub fn ch1(
        device: &Device,
        queue: &Queue,
    ) -> Self {
        Self::new(device, queue, wgpu::ShaderSource::Wgsl(include_str!("ch1.wgsl").into()))
    }

    pub fn ch2(
        device: &Device,
        queue: &Queue,
    ) -> Self {
        Self::new(device, queue, wgpu::ShaderSource::Wgsl(include_str!("ch2.wgsl").into()))
    }

    pub fn ch3(
        device: &Device,
        queue: &Queue,
    ) -> Self {
        Self::new(device, queue, wgpu::ShaderSource::Wgsl(include_str!("ch3.wgsl").into()))
    }

    pub fn ch4(
        device: &Device,
        queue: &Queue,
    ) -> Self {
        Self::new(device, queue, wgpu::ShaderSource::Wgsl(include_str!("ch4.wgsl").into()))
    }

    pub fn ch5(
        device: &Device,
        queue: &Queue,
    ) -> Self {
        Self::new(device, queue, wgpu::ShaderSource::Wgsl(include_str!("ch5.wgsl").into()))
    }

    fn new(
        device: &Device,
        queue: &Queue,
        source: wgpu::ShaderSource,
    ) -> Self {
        let label = Some("Ch1::new");
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: label,
            source: source,
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: label,
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: label,
            bind_group_layouts: &[&bind_group_layout],
            immediate_size: 0,
        });

        Self {
            device: device.clone(),
            queue: queue.clone(),
            mat_mul_nn: device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("mat_mul_nn"),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some("mat_mul_nn"),
                compilation_options: Default::default(),
                cache: None,
            }),
            bind_group_layout: bind_group_layout,
            encoder: Some(device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: label })),
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    m: u32,
    n: u32,
    k: u32,
    _pad: u32,
}

impl Params {
    pub fn as_buffer(&self, device: &Device) -> Buffer {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Params::as_buffer"),
            contents: bytemuck::bytes_of(self),
            usage: wgpu::BufferUsages::UNIFORM,
        })
    }
}

impl MatMulEngine for GPUEngine {
    fn register(
        &mut self,
        x: &Buffer, y: &Buffer,
        m: u32, n: u32, k:u32,
        workgroup_size: [u32; 3],
        result: &Buffer,
    ) {
        let label = Some("Ch1::execute");
        let device = &self.device;
        let params = Params { m: m, n: n, k: k, _pad: 0u32 }.as_buffer(device);

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: label,
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: x.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: y.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: result.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: params.as_entire_binding(),
                },
            ]
        });

        let encoder = self.encoder.get_or_insert_with(|| {
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: label })
        });
        let mut compute_pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: label,
            timestamp_writes: None,
        });

        compute_pass.set_pipeline(&self.mat_mul_nn);
        compute_pass.set_bind_group(0, &bind_group, &[]);
        compute_pass.dispatch_workgroups(workgroup_size[0], workgroup_size[1], workgroup_size[2]);
    }

    fn execute(&mut self) {
        if let Some(encoder) = self.encoder.take() {
            self.queue.submit(Some(encoder.finish()));
        }
    }

    fn wait(&self) {
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
    }
}
