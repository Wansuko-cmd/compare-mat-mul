use wgpu::Buffer;

pub trait MatMulEngine {
    fn execute(
        &self,
        x: Buffer, y: Buffer,
        m: u32, n: u32, k:u32,
        result: Buffer,
    );

    fn wait();
}
