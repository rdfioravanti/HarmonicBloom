mod audio;
mod fft;
mod renderer;

use std::sync::{Arc, Mutex};
use std::time::Instant;
use winit::{
    event::*,
    event_loop::EventLoop,
    window::WindowAttributes,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let event_loop = EventLoop::new()?;
    let window = event_loop.create_window(
        WindowAttributes::default()
            .with_title("Harmonic Bloom")
            .with_inner_size(winit::dpi::PhysicalSize::new(960, 720)),
    )?;

    let (audio_sender, audio_receiver) = std::sync::mpsc::channel::<Vec<f32>>();
    let _capture = audio::start_capture(audio_sender)?;

    let fft_analyzer = Arc::new(Mutex::new(fft::FftAnalyzer::new(2048)));

    let _fft_handle = {
        let receiver = audio_receiver;
        let analyzer = fft_analyzer.clone();
        std::thread::spawn(move || {
            for samples in receiver {
                if let Ok(mut guard) = analyzer.lock() {
                    guard.push_samples(&samples);
                }
            }
        })
    };

    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());

    // SAFETY: The window is owned by the event loop and outlives the surface.
    let surface = unsafe {
        let target = wgpu::SurfaceTargetUnsafe::from_window(&window)?;
        instance.create_surface_unsafe(target)
    }?;

    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: Some(&surface),
        force_fallback_adapter: false,
    }))
    .ok_or("No suitable GPU adapter found")?;

    let (device, queue) = pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: Some("device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: Default::default(),
        },
        None,
    ))?;

    let mut renderer = renderer::Renderer::new(
        &device,
        &queue,
        surface,
        &adapter,
        window.inner_size(),
    );

    let start_time = Instant::now();

    event_loop.run(move |event, elwt| match event {
        Event::AboutToWait => {
            let spectrum = fft_analyzer
                .lock()
                .map(|g| g.get_spectrum())
                .unwrap_or_default();
            let elapsed = start_time.elapsed().as_secs_f32();
            renderer.render(&spectrum, elapsed);
            window.request_redraw();
        }
        Event::WindowEvent {
            ref event,
            window_id,
        } => {
            if window.id() != window_id {
                return;
            }
            match event {
                WindowEvent::CloseRequested => elwt.exit(),
                WindowEvent::Resized(size) => {
                    renderer.resize(size.width, size.height);
                }
                _ => {}
            }
        }
        _ => {}
    })?;

    Ok(())
}