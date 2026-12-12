// Adapted from deepseek-ocr.rs (Apache-2.0); changed for SickustrationEX, see NOTICE.md.
use std::time::Duration;

/// Value recorded for a benchmark field.
#[derive(Debug, Clone)]
pub enum BenchValue {
    U64(u64),
    I64(i64),
    F64(f64),
    Bool(bool),
    Text(String),
}

impl From<usize> for BenchValue {
    fn from(value: usize) -> Self {
        BenchValue::U64(value as u64)
    }
}

impl From<u64> for BenchValue {
    fn from(value: u64) -> Self {
        BenchValue::U64(value)
    }
}

impl From<i64> for BenchValue {
    fn from(value: i64) -> Self {
        BenchValue::I64(value)
    }
}

impl From<f64> for BenchValue {
    fn from(value: f64) -> Self {
        BenchValue::F64(value)
    }
}

impl From<bool> for BenchValue {
    fn from(value: bool) -> Self {
        BenchValue::Bool(value)
    }
}

impl From<&str> for BenchValue {
    fn from(value: &str) -> Self {
        BenchValue::Text(value.to_owned())
    }
}

impl From<String> for BenchValue {
    fn from(value: String) -> Self {
        BenchValue::Text(value)
    }
}

/// Key/value pair describing additional context for an event.
#[derive(Debug, Clone)]
pub struct BenchField {
    pub key: &'static str,
    pub value: BenchValue,
}

/// Single measurement emitted while benchmarks are enabled.
#[derive(Debug, Clone)]
pub struct BenchEvent {
    pub stage: &'static str,
    pub duration: Duration,
    pub fields: Vec<BenchField>,
}

impl BenchEvent {
    pub fn add_field<K, V>(&mut self, key: K, value: V)
    where
        K: Into<&'static str>,
        V: Into<BenchValue>,
    {
        self.fields.push(BenchField { key: key.into(), value: value.into() });
    }
}

mod imp {
    use super::{BenchEvent, BenchField};
    use std::sync::Arc;

    pub fn set_recorder(_recorder: Option<Arc<dyn BenchRecorder + Send + Sync>>) {}

    pub struct Timer;

    impl Timer {
        pub fn new(_stage: &'static str) -> Self {
            Self
        }

        pub fn finish<F>(self, _update: F)
        where
            F: FnOnce(&mut BenchEvent),
        {
        }

        pub fn cancel(self) {}
    }

    pub trait BenchRecorder {
        fn record(&self, _event: BenchEvent);
    }

    pub fn record_instant(_stage: &'static str, _fields: impl IntoIterator<Item = BenchField>) {}
}

pub use imp::{BenchRecorder, Timer, record_instant, set_recorder};
