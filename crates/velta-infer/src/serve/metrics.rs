use std::fmt::Write;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

/// Fixed Prometheus histogram upper bounds for Time-To-First-Token (TTFT) in microseconds
/// corresponding to `0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0` seconds (+ `+Inf`).
pub const TTFT_BUCKETS_US: [u64; 8] = [
    50_000,
    100_000,
    250_000,
    500_000,
    1_000_000,
    2_000_000,
    5_000_000,
    10_000_000,
];

const TTFT_BUCKET_LABELS: [&str; 8] = ["0.05", "0.1", "0.25", "0.5", "1", "2", "5", "10"];

/// Fixed Prometheus histogram upper bounds for Time-Per-Output-Token (TPOT) in microseconds
/// corresponding to `0.005, 0.01, 0.02, 0.035, 0.05, 0.1, 0.25` seconds (+ `+Inf`).
pub const TPOT_BUCKETS_US: [u64; 7] = [5_000, 10_000, 20_000, 35_000, 50_000, 100_000, 250_000];

const TPOT_BUCKET_LABELS: [&str; 7] = ["0.005", "0.01", "0.02", "0.035", "0.05", "0.1", "0.25"];

/// Lock-free fixed-bucket latency histogram storing non-cumulative bin counts so cumulative
/// Prometheus snapshots are always monotonically non-decreasing with `le="+Inf" == _count`.
struct LatencyHistogram<const N: usize, const BINS: usize> {
    bounds_us: [u64; N],
    labels: [&'static str; N],
    /// Non-cumulative bins: `bins[0..N]` correspond to `bounds_us`, `bins[N]` is `> bounds_us[N-1]`.
    bins: [AtomicU64; BINS],
    sum_us: AtomicU64,
    count: AtomicU64,
}

impl<const N: usize, const BINS: usize> LatencyHistogram<N, BINS> {
    fn new(bounds_us: [u64; N], labels: [&'static str; N]) -> Self {
        debug_assert_eq!(BINS, N + 1);
        Self {
            bounds_us,
            labels,
            bins: std::array::from_fn(|_| AtomicU64::new(0)),
            sum_us: AtomicU64::new(0),
            count: AtomicU64::new(0),
        }
    }

    fn observe_us(&self, us: u64) {
        let mut bin_idx = N;
        for (i, &bound) in self.bounds_us.iter().enumerate() {
            if us <= bound {
                bin_idx = i;
                break;
            }
        }
        self.sum_us.fetch_add(us, Ordering::Relaxed);
        self.bins[bin_idx].fetch_add(1, Ordering::Relaxed);
        self.count.fetch_add(1, Ordering::Relaxed);
    }

    fn count(&self) -> u64 {
        self.count.load(Ordering::Relaxed)
    }

    fn sum_us(&self) -> u64 {
        self.sum_us.load(Ordering::Relaxed)
    }

    fn render(&self, out: &mut String, metric_name: &str, help: &str) {
        let _ = writeln!(out, "# HELP {metric_name} {help}");
        let _ = writeln!(out, "# TYPE {metric_name} histogram");

        let mut cum = 0u64;
        for (i, label) in self.labels.iter().enumerate() {
            cum = cum.saturating_add(self.bins[i].load(Ordering::Relaxed));
            let _ = writeln!(out, "{metric_name}_bucket{{le=\"{label}\"}} {cum}");
        }
        let overflow = self.bins[N].load(Ordering::Relaxed);
        let total = cum.saturating_add(overflow);
        let sum_secs = (self.sum_us.load(Ordering::Relaxed) as f64) / 1_000_000.0;

        let _ = writeln!(out, "{metric_name}_bucket{{le=\"+Inf\"}} {total}");
        let _ = writeln!(out, "{metric_name}_sum {sum_secs:.6}");
        let _ = writeln!(out, "{metric_name}_count {total}");
    }
}

/// Lock-free Prometheus telemetry registry for `velta serve`.
pub struct ServeMetrics {
    requests_ok: AtomicU64,
    requests_error: AtomicU64,
    requests_cancelled: AtomicU64,
    active_requests: AtomicU64,
    prompt_tokens_total: AtomicU64,
    generated_tokens_total: AtomicU64,
    prefix_cache_hits: AtomicU64,
    prefix_cache_misses: AtomicU64,
    prefix_cache_reused_tokens: AtomicU64,
    ttft: LatencyHistogram<8, 9>,
    tpot: LatencyHistogram<7, 8>,
}

impl Default for ServeMetrics {
    fn default() -> Self {
        Self::new()
    }
}

impl ServeMetrics {
    pub fn new() -> Self {
        Self {
            requests_ok: AtomicU64::new(0),
            requests_error: AtomicU64::new(0),
            requests_cancelled: AtomicU64::new(0),
            active_requests: AtomicU64::new(0),
            prompt_tokens_total: AtomicU64::new(0),
            generated_tokens_total: AtomicU64::new(0),
            prefix_cache_hits: AtomicU64::new(0),
            prefix_cache_misses: AtomicU64::new(0),
            prefix_cache_reused_tokens: AtomicU64::new(0),
            ttft: LatencyHistogram::new(TTFT_BUCKETS_US, TTFT_BUCKET_LABELS),
            tpot: LatencyHistogram::new(TPOT_BUCKETS_US, TPOT_BUCKET_LABELS),
        }
    }

    pub fn record_request_start(&self) {
        self.active_requests.fetch_add(1, Ordering::Relaxed);
    }

    fn dec_active(&self) {
        let mut cur = self.active_requests.load(Ordering::Relaxed);
        while cur > 0 {
            match self.active_requests.compare_exchange_weak(
                cur,
                cur - 1,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(next) => cur = next,
            }
        }
    }

    pub fn record_request_finish_ok(&self) {
        self.dec_active();
        self.requests_ok.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_request_finish_error(&self) {
        self.dec_active();
        self.requests_error.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_request_finish_cancelled(&self) {
        self.dec_active();
        self.requests_cancelled.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_prompt_tokens(&self, tokens: u64) {
        self.prompt_tokens_total.fetch_add(tokens, Ordering::Relaxed);
    }

    pub fn record_generated_tokens(&self, tokens: u64) {
        self.generated_tokens_total
            .fetch_add(tokens, Ordering::Relaxed);
    }

    pub fn record_prefix_cache(&self, reused_tokens: u64) {
        if reused_tokens > 0 {
            self.prefix_cache_hits.fetch_add(1, Ordering::Relaxed);
            self.prefix_cache_reused_tokens
                .fetch_add(reused_tokens, Ordering::Relaxed);
        } else {
            self.prefix_cache_misses.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub fn observe_ttft(&self, duration: Duration) {
        let us = duration.as_micros().min(u64::MAX as u128) as u64;
        self.observe_ttft_us(us);
    }

    pub fn observe_ttft_us(&self, us: u64) {
        self.ttft.observe_us(us);
    }

    pub fn observe_tpot(&self, duration: Duration) {
        let us = duration.as_micros().min(u64::MAX as u128) as u64;
        self.observe_tpot_us(us);
    }

    pub fn observe_tpot_us(&self, us: u64) {
        self.tpot.observe_us(us);
    }

    pub fn requests_ok(&self) -> u64 {
        self.requests_ok.load(Ordering::Relaxed)
    }

    pub fn requests_error(&self) -> u64 {
        self.requests_error.load(Ordering::Relaxed)
    }

    pub fn requests_cancelled(&self) -> u64 {
        self.requests_cancelled.load(Ordering::Relaxed)
    }

    pub fn active_requests(&self) -> u64 {
        self.active_requests.load(Ordering::Relaxed)
    }

    pub fn prompt_tokens_total(&self) -> u64 {
        self.prompt_tokens_total.load(Ordering::Relaxed)
    }

    pub fn generated_tokens_total(&self) -> u64 {
        self.generated_tokens_total.load(Ordering::Relaxed)
    }

    pub fn prefix_cache_hits(&self) -> u64 {
        self.prefix_cache_hits.load(Ordering::Relaxed)
    }

    pub fn prefix_cache_misses(&self) -> u64 {
        self.prefix_cache_misses.load(Ordering::Relaxed)
    }

    pub fn prefix_cache_reused_tokens(&self) -> u64 {
        self.prefix_cache_reused_tokens.load(Ordering::Relaxed)
    }

    pub fn ttft_count(&self) -> u64 {
        self.ttft.count()
    }

    pub fn ttft_us_sum(&self) -> u64 {
        self.ttft.sum_us()
    }

    pub fn tpot_count(&self) -> u64 {
        self.tpot.count()
    }

    pub fn tpot_us_sum(&self) -> u64 {
        self.tpot.sum_us()
    }

    /// Render all counters, gauges, and latency histograms in Prometheus text format `0.0.4`.
    pub fn render_prometheus(&self, hbm_used_bytes: u64, hbm_total_bytes: u64) -> String {
        let mut out = String::with_capacity(2048);

        let _ = writeln!(
            out,
            "# HELP velta_requests_total Total chat completion requests partitioned by terminal status."
        );
        let _ = writeln!(out, "# TYPE velta_requests_total counter");
        let _ = writeln!(
            out,
            "velta_requests_total{{status=\"ok\"}} {}",
            self.requests_ok()
        );
        let _ = writeln!(
            out,
            "velta_requests_total{{status=\"error\"}} {}",
            self.requests_error()
        );
        let _ = writeln!(
            out,
            "velta_requests_total{{status=\"cancelled\"}} {}",
            self.requests_cancelled()
        );

        let _ = writeln!(
            out,
            "# HELP velta_active_requests Currently in-flight chat completion requests."
        );
        let _ = writeln!(out, "# TYPE velta_active_requests gauge");
        let _ = writeln!(out, "velta_active_requests {}", self.active_requests());

        let _ = writeln!(
            out,
            "# HELP velta_prompt_tokens_total Cumulative prompt tokens processed."
        );
        let _ = writeln!(out, "# TYPE velta_prompt_tokens_total counter");
        let _ = writeln!(
            out,
            "velta_prompt_tokens_total {}",
            self.prompt_tokens_total()
        );

        let _ = writeln!(
            out,
            "# HELP velta_generated_tokens_total Cumulative completion tokens generated."
        );
        let _ = writeln!(out, "# TYPE velta_generated_tokens_total counter");
        let _ = writeln!(
            out,
            "velta_generated_tokens_total {}",
            self.generated_tokens_total()
        );

        let _ = writeln!(
            out,
            "# HELP velta_prefix_cache_hits_total Total requests that reused a cached KV/state prefix."
        );
        let _ = writeln!(out, "# TYPE velta_prefix_cache_hits_total counter");
        let _ = writeln!(
            out,
            "velta_prefix_cache_hits_total {}",
            self.prefix_cache_hits()
        );

        let _ = writeln!(
            out,
            "# HELP velta_prefix_cache_misses_total Total requests that missed the prefix cache."
        );
        let _ = writeln!(out, "# TYPE velta_prefix_cache_misses_total counter");
        let _ = writeln!(
            out,
            "velta_prefix_cache_misses_total {}",
            self.prefix_cache_misses()
        );

        let _ = writeln!(
            out,
            "# HELP velta_prefix_cache_reused_tokens_total Cumulative prompt tokens skipped via prefix cache hits."
        );
        let _ = writeln!(out, "# TYPE velta_prefix_cache_reused_tokens_total counter");
        let _ = writeln!(
            out,
            "velta_prefix_cache_reused_tokens_total {}",
            self.prefix_cache_reused_tokens()
        );

        self.ttft.render(
            &mut out,
            "velta_ttft_seconds",
            "Time to first token in seconds.",
        );
        self.tpot.render(
            &mut out,
            "velta_tpot_seconds",
            "Time per output token in seconds.",
        );

        let _ = writeln!(
            out,
            "# HELP velta_hbm_used_bytes Current device HBM memory used in bytes."
        );
        let _ = writeln!(out, "# TYPE velta_hbm_used_bytes gauge");
        let _ = writeln!(out, "velta_hbm_used_bytes {hbm_used_bytes}");

        let _ = writeln!(
            out,
            "# HELP velta_hbm_total_bytes Total device HBM memory capacity in bytes."
        );
        let _ = writeln!(out, "# TYPE velta_hbm_total_bytes gauge");
        let _ = writeln!(out, "velta_hbm_total_bytes {hbm_total_bytes}");

        out
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;

    fn parse_histogram_buckets(rendered: &str, metric: &str) -> (Vec<(String, u64)>, u64) {
        let bucket_prefix = format!("{metric}_bucket{{le=\"");
        let count_prefix = format!("{metric}_count ");
        let mut buckets = Vec::new();
        let mut count = None;
        for line in rendered.lines() {
            if let Some(rest) = line.strip_prefix(&bucket_prefix) {
                let (le, val_str) = rest.split_once("\"} ").unwrap();
                buckets.push((le.to_string(), val_str.parse::<u64>().unwrap()));
            } else if let Some(val_str) = line.strip_prefix(&count_prefix) {
                count = Some(val_str.parse::<u64>().unwrap());
            }
        }
        (buckets, count.expect("missing histogram _count line"))
    }

    #[test]
    fn prometheus_format_and_histogram_monotonicity() {
        let m = ServeMetrics::new();
        m.record_request_start();
        m.record_request_finish_ok();
        m.record_request_start();
        m.record_request_finish_error();
        m.record_request_start();
        m.record_request_finish_cancelled();

        m.record_prompt_tokens(128);
        m.record_generated_tokens(64);
        m.record_prefix_cache(0);
        m.record_prefix_cache(96);

        // Observe values across boundary, interior, and overflow (+Inf) buckets.
        m.observe_ttft_us(50_000); // exact 0.05s boundary
        m.observe_ttft_us(300_000); // 0.3s -> <= 0.5
        m.observe_ttft_us(15_000_000); // 15s -> +Inf overflow

        m.observe_tpot_us(4_000); // <= 0.005
        m.observe_tpot_us(35_000); // exact 0.035 boundary
        m.observe_tpot_us(500_000); // +Inf overflow

        let text = m.render_prometheus(10_000_000, 128_000_000);
        assert!(text.contains("# HELP velta_requests_total "));
        assert!(text.contains("# TYPE velta_requests_total counter"));
        assert!(text.contains("velta_requests_total{status=\"ok\"} 1\n"));
        assert!(text.contains("velta_requests_total{status=\"error\"} 1\n"));
        assert!(text.contains("velta_requests_total{status=\"cancelled\"} 1\n"));
        assert!(text.contains("velta_active_requests 0\n"));
        assert!(text.contains("velta_prompt_tokens_total 128\n"));
        assert!(text.contains("velta_generated_tokens_total 64\n"));
        assert!(text.contains("velta_prefix_cache_hits_total 1\n"));
        assert!(text.contains("velta_prefix_cache_misses_total 1\n"));
        assert!(text.contains("velta_prefix_cache_reused_tokens_total 96\n"));
        assert!(text.contains("velta_hbm_used_bytes 10000000\n"));
        assert!(text.contains("velta_hbm_total_bytes 128000000\n"));

        let (ttft_b, ttft_c) = parse_histogram_buckets(&text, "velta_ttft_seconds");
        assert_eq!(ttft_b.len(), 9);
        assert_eq!(ttft_c, 3);
        assert_eq!(ttft_b[0], ("0.05".into(), 1));
        assert_eq!(ttft_b[3], ("0.5".into(), 2));
        assert_eq!(ttft_b.last().unwrap(), &("+Inf".into(), ttft_c));
        for win in ttft_b.windows(2) {
            assert!(win[0].1 <= win[1].1, "TTFT buckets must be monotonic");
        }

        let (tpot_b, tpot_c) = parse_histogram_buckets(&text, "velta_tpot_seconds");
        assert_eq!(tpot_b.len(), 8);
        assert_eq!(tpot_c, 3);
        assert_eq!(tpot_b[0], ("0.005".into(), 1));
        assert_eq!(tpot_b[3], ("0.035".into(), 2));
        assert_eq!(tpot_b.last().unwrap(), &("+Inf".into(), tpot_c));
        for win in tpot_b.windows(2) {
            assert!(win[0].1 <= win[1].1, "TPOT buckets must be monotonic");
        }
    }

    #[test]
    fn concurrent_atomic_updates_preserve_exact_counts_and_invariants() {
        let m = Arc::new(ServeMetrics::new());
        let threads = 8usize;
        let iters = 250usize;

        let mut joins = Vec::with_capacity(threads);
        for tid in 0..threads {
            let mc = Arc::clone(&m);
            joins.push(std::thread::spawn(move || {
                for i in 0..iters {
                    mc.record_request_start();
                    mc.record_prompt_tokens(10);
                    mc.record_generated_tokens(5);
                    mc.record_prefix_cache(if i % 2 == 0 { 4 } else { 0 });
                    mc.observe_ttft_us(((tid * 100 + i) as u64) * 1_000);
                    mc.observe_tpot_us(((i % 12) as u64) * 10_000);
                    mc.record_request_finish_ok();
                }
            }));
        }
        for j in joins {
            j.join().unwrap();
        }

        let total = (threads * iters) as u64;
        assert_eq!(m.requests_ok(), total);
        assert_eq!(m.active_requests(), 0);
        assert_eq!(m.prompt_tokens_total(), total * 10);
        assert_eq!(m.generated_tokens_total(), total * 5);
        assert_eq!(m.prefix_cache_hits(), total / 2);
        assert_eq!(m.prefix_cache_misses(), total / 2);
        assert_eq!(m.prefix_cache_reused_tokens(), (total / 2) * 4);

        let rendered = m.render_prometheus(1, 2);
        let (ttft_b, ttft_c) = parse_histogram_buckets(&rendered, "velta_ttft_seconds");
        assert_eq!(ttft_c, total);
        assert_eq!(ttft_b.last().unwrap().1, total);
        let (tpot_b, tpot_c) = parse_histogram_buckets(&rendered, "velta_tpot_seconds");
        assert_eq!(tpot_c, total);
        assert_eq!(tpot_b.last().unwrap().1, total);
    }
}
