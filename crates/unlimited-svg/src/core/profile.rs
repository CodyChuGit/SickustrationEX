//! Where decoding spends its time, stage by stage, when `UNLIMITED_SVG_PROFILE` is set.
//!
//! `UNLIMITED_SVG_PROFILE=1`: each stage, and each launch of our kernels, waits for the GPU
//! before and after it runs, so the times are real but the run is slower than normal and small
//! stages carry the cost of the wait.
//!
//! `UNLIMITED_SVG_PROFILE=gpu`: only the whole run and each whole decode step wait for the GPU;
//! our kernels are timed on the GPU itself with events, without stopping the launches from
//! queueing up, so the run keeps its normal pace. A step's time minus its kernels' is Candle's
//! own operations and the gaps between launches.
//!
//! `UNLIMITED_SVG_PROFILE=host`: nothing waits for the GPU; the decode stages are timed on the
//! CPU clock alone. A step's time is then how long the CPU takes to queue its launches, and the
//! pick's is mostly waiting for the GPU to finish them: a step much longer than the pick means the
//! GPU sits waiting for launches.
//!
//! With the variable unset every stage runs untimed and unsynchronised.

use anyhow::Result;
use candle_core::Device;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Off,
    Synced,
    Gpu,
    Host,
}

fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("UNLIMITED_SVG_PROFILE").ok().as_deref() {
        None | Some("" | "0") => Mode::Off,
        Some("gpu") => Mode::Gpu,
        Some("host") => Mode::Host,
        Some(_) => Mode::Synced,
    })
}

/// A stage's name, its total time and how many times it ran.
type Row = (&'static str, Duration, u64);

fn totals() -> &'static Mutex<Vec<Row>> {
    static TOTALS: OnceLock<Mutex<Vec<Row>>> = OnceLock::new();
    TOTALS.get_or_init(|| Mutex::new(Vec::new()))
}

fn add(name: &'static str, took: Duration) {
    if let Ok(mut totals) = totals().lock() {
        match totals.iter_mut().find(|(stage, _, _)| *stage == name) {
            Some(entry) => {
                entry.1 += took;
                entry.2 += 1;
            }
            None => totals.push((name, took, 1)),
        }
    }
}

/// Adds `took` to the stage `name`, timed by the caller (on the GPU's own clock, say).
pub fn record(name: &'static str, took: Duration) {
    add(name, took);
}

/// Runs one launch of our kernels as `name`: timed like a stage with `UNLIMITED_SVG_PROFILE=1`,
/// on the GPU with events with `UNLIMITED_SVG_PROFILE=gpu`.
pub fn kernel<T>(name: &'static str, device: &Device, work: impl FnOnce() -> Result<T>) -> Result<T> {
    match mode() {
        Mode::Off | Mode::Host => work(),
        Mode::Synced => stage(name, device, work),
        Mode::Gpu => gpu::kernel(name, device, work),
    }
}

/// Adds the GPU-timed kernels that have finished to the totals; with `UNLIMITED_SVG_PROFILE=gpu`
/// call it now and then (once a decode step) so the pending events stay few.
pub fn settle() -> Result<()> {
    if mode() == Mode::Gpu { gpu::settle() } else { Ok(()) }
}

#[cfg(feature = "cuda")]
mod gpu {
    use super::{Device, Duration, Mutex, OnceLock, Result, add};
    use candle_core::cuda_backend::cudarc::driver::{CudaEvent, sys::CUevent_flags};

    type Pending = Vec<(&'static str, CudaEvent, CudaEvent)>;

    fn pending() -> &'static Mutex<Pending> {
        static PENDING: OnceLock<Mutex<Pending>> = OnceLock::new();
        PENDING.get_or_init(|| Mutex::new(Vec::new()))
    }

    pub(super) fn kernel<T>(name: &'static str, device: &Device, work: impl FnOnce() -> Result<T>) -> Result<T> {
        let Device::Cuda(device) = device else { return work() };
        let stream = device.cuda_stream();
        let start = stream.record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?;
        let out = work()?;
        let end = stream.record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?;
        if let Ok(mut pending) = pending().lock() {
            pending.push((name, start, end));
        }
        Ok(out)
    }

    pub(super) fn settle() -> Result<()> {
        let done = match pending().lock() {
            Ok(mut pending) => std::mem::take(&mut *pending),
            Err(_) => return Ok(()),
        };
        for (name, start, end) in done {
            let ms = start.elapsed_ms(&end)?;
            add(name, Duration::from_secs_f64(f64::from(ms.max(0.0)) / 1e3));
        }
        Ok(())
    }
}

#[cfg(not(feature = "cuda"))]
mod gpu {
    use super::{Device, Result};

    pub(super) fn kernel<T>(_name: &'static str, _device: &Device, work: impl FnOnce() -> Result<T>) -> Result<T> {
        work()
    }

    pub(super) fn settle() -> Result<()> {
        Ok(())
    }
}

/// Runs `work` as the stage `name`, timing it when profiling is on.
pub fn stage<T>(name: &'static str, device: &Device, work: impl FnOnce() -> Result<T>) -> Result<T> {
    let timed = match mode() {
        Mode::Off => false,
        Mode::Host => {
            if !name.starts_with("decode.") {
                return work();
            }
            let started = Instant::now();
            let out = work()?;
            add(name, started.elapsed());
            return Ok(out);
        }
        Mode::Synced => true,
        Mode::Gpu => name.starts_with("run.") || name.starts_with("decode.step"),
    };
    if !timed {
        return work();
    }
    device.synchronize()?;
    let started = Instant::now();
    let out = work()?;
    device.synchronize()?;
    let took = started.elapsed();
    add(name, took);
    Ok(out)
}

/// Times an empty stage, so the report shows what waiting for the GPU costs every stage on its own.
pub fn floor(device: &Device) -> Result<()> {
    stage("profile.floor (empty stage)", device, || Ok(()))
}

/// The stage totals so far, slowest first, one line each; empty when profiling is off.
/// Reading them starts the next count from zero.
pub fn take_report() -> String {
    if let Err(error) = settle() {
        return format!("could not read the GPU timings: {error}\n");
    }
    let Ok(mut totals) = totals().lock() else {
        return String::new();
    };
    let mut rows = std::mem::take(&mut *totals);
    rows.sort_by_key(|row| std::cmp::Reverse(row.1));
    let all: Duration = rows.iter().map(|row| row.1).sum();
    rows.iter()
        .map(|(name, took, calls)| {
            let share = if all.is_zero() { 0.0 } else { took.as_secs_f64() / all.as_secs_f64() * 100.0 };
            let each = took.as_secs_f64() * 1e6 / (*calls).max(1) as f64;
            format!("{name:<24} {:>9.1} ms {share:>5.1}%  {calls:>7} calls  {each:>8.1} us each\n", took.as_secs_f64() * 1e3)
        })
        .collect()
}
