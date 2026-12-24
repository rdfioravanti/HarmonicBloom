use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use std::sync::mpsc::Sender;

/// Start capturing system audio via loopback.
/// Returns a handle that keeps the capture alive.
pub fn start_capture(sender: Sender<Vec<f32>>) -> Result<CaptureHandle, Box<dyn std::error::Error>> {
    let host = cpal::default_host();

    // Get default output device
    let device = host
        .default_output_device()
        .ok_or("No output device found")?;

    println!("Capturing from: {}", device);

    // Get default config and convert to StreamConfig
    let supported_config = device.default_output_config()?;
    let config = supported_config.config();
    let channels = config.channels as usize;

    println!("Sample rate: {}, Channels: {}", config.sample_rate, channels);

    // Build loopback stream
    let stream = device.build_loopback_stream(
        config,
        move |data: &[f32], _: &cpal::CallbackInfo| {
            // Convert interleaved to mono if needed, then send
            let mono: Vec<f32> = if channels == 1 {
                data.to_vec()
            } else {
                data.chunks(channels)
                    .map(|frame| frame.iter().sum::<f32>() / channels as f32)
                    .collect()
            };

            let _ = sender.send(mono);
        },
        |err| eprintln!("Audio error: {}", err),
        None,
    )?;

    stream.start()?;

    Ok(CaptureHandle { _stream: stream })
}

/// Handle to keep the audio stream alive.
pub struct CaptureHandle {
    _stream: cpal::Stream,
}