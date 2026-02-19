# analytic-signal

Hilbert transform for real-valued signals in Rust, producing the analytic signal. Matches `scipy.signal.hilbert` behavior.

## Usage
```rust
use analytic_signal::{hilbert_f64, AnalyticExecutor};

let executor = hilbert_f64(256)?;

let signal: Vec = (0..256)
    .map(|i| (2.0 * std::f64::consts::PI * i as f64 / 256.0).sin())
    .collect();

let mut output = vec![num_complex::Complex::default(); 256];
executor.execute(&signal, &mut output)?;
```

-----

This project is licensed under either of

- BSD-3-Clause License (see [LICENSE](LICENSE.md))
- Apache License, Version 2.0 (see [LICENSE](LICENSE-APACHE.md))

at your option.