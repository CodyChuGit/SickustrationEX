//! Where decoding spends its time, stage by stage, when `UNLIMITED_SVG_PROFILE` is set.
//!
//! Each stage waits for the GPU before and after it runs, so the times are real but the run is
//! slower than normal. With the variable unset every stage runs untimed and unsynchronised.

use anyhow::Result;
use candle_core::Device;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("UNLIMITED_SVG_PROFILE").is_some_and(|value| !value.is_empty() && value != "0"))
}

/// A stage's name, its total time and how many times it ran.
type Row = (&'static str, Duration, u64);

fn totals() -> &'static Mutex<Vec<Row>> {
    static TOTALS: OnceLock<Mutex<Vec<Row>>> = OnceLock::new();
    TOTALS.get_or_init(|| Mutex::new(Vec::new()))
}

/// Runs `work` as the stage `name`, timing it when profiling is on.
pub fn stage<T>(name: &'static str, device: &Device, work: impl FnOnce() -> Result<T>) -> Result<T> {
    if !enabled() {
        return work();
    }
    device.synchronize()?;
    let started = Instant::now();
    let out = work()?;
    device.synchronize()?;
    let took = started.elapsed();
    if let Ok(mut totals) = totals().lock() {
        match totals.iter_mut().find(|(stage, _, _)| *stage == name) {
            Some(entry) => {
                entry.1 += took;
                entry.2 += 1;
            }
            None => totals.push((name, took, 1)),
        }
    }
    Ok(out)
}

/// Times an empty stage, so the report shows what waiting for the GPU costs every stage on its own.
pub fn floor(device: &Device) -> Result<()> {
    stage("profile.floor (empty stage)", device, || Ok(()))
}

/// The stage totals so far, slowest first, one line each; empty when profiling is off.
/// Reading them starts the next count from zero.
pub fn take_report() -> String {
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
