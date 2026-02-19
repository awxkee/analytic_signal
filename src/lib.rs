/*
 * // Copyright (c) Radzivon Bartoshyk 2/2026. All rights reserved.
 * //
 * // Redistribution and use in source and binary forms, with or without modification,
 * // are permitted provided that the following conditions are met:
 * //
 * // 1.  Redistributions of source code must retain the above copyright notice, this
 * // list of conditions and the following disclaimer.
 * //
 * // 2.  Redistributions in binary form must reproduce the above copyright notice,
 * // this list of conditions and the following disclaimer in the documentation
 * // and/or other materials provided with the distribution.
 * //
 * // 3.  Neither the name of the copyright holder nor the names of its
 * // contributors may be used to endorse or promote products derived from
 * // this software without specific prior written permission.
 * //
 * // THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * // AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * // IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * // DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * // FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * // DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * // SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * // CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * // OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * // OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */
mod err;

pub use crate::err::AnalyticError;
use num_complex::Complex;
use num_traits::{AsPrimitive, Float, Zero};
use std::sync::Arc;
use zaft::{FftDirection, FftExecutor, Zaft};

pub(crate) trait AnalyticsSample: Copy + 'static + Clone + Float + MakeFft<Self> {
    const TWO: Self;
}

impl AnalyticsSample for f32 {
    const TWO: Self = 2.0;
}

impl AnalyticsSample for f64 {
    const TWO: Self = 2.0;
}

pub trait AnalyticExecutor<T> {
    fn execute(&self, input: &[T], output: &mut [Complex<T>]) -> Result<(), AnalyticError>;
}

pub(crate) trait MakeFft<T> {
    fn fft(
        length: usize,
        fft_direction: FftDirection,
    ) -> Result<Arc<dyn FftExecutor<T> + Send + Sync>, AnalyticError>;
}

impl MakeFft<f32> for f32 {
    fn fft(
        length: usize,
        fft_direction: FftDirection,
    ) -> Result<Arc<dyn FftExecutor<f32> + Send + Sync>, AnalyticError> {
        match fft_direction {
            FftDirection::Forward => Zaft::make_forward_fft_f32(length)
                .map_err(|x| AnalyticError::FftError(x.to_string())),
            FftDirection::Inverse => Zaft::make_inverse_fft_f32(length)
                .map_err(|x| AnalyticError::FftError(x.to_string())),
        }
    }
}

impl MakeFft<f64> for f64 {
    fn fft(
        length: usize,
        fft_direction: FftDirection,
    ) -> Result<Arc<dyn FftExecutor<f64> + Send + Sync>, AnalyticError> {
        match fft_direction {
            FftDirection::Forward => Zaft::make_forward_fft_f64(length)
                .map_err(|x| AnalyticError::FftError(x.to_string())),
            FftDirection::Inverse => Zaft::make_inverse_fft_f64(length)
                .map_err(|x| AnalyticError::FftError(x.to_string())),
        }
    }
}

struct HilbertImpl<T> {
    forward_fft: Arc<dyn FftExecutor<T> + Send + Sync>,
    inverse_fft: Arc<dyn FftExecutor<T> + Send + Sync>,
    fft_forward_scratch_size: usize,
    fft_inverse_scratch_size: usize,
    length: usize,
}

impl<T: AnalyticsSample> AnalyticExecutor<T> for HilbertImpl<T>
where
    f64: AsPrimitive<T>,
{
    fn execute(&self, input: &[T], output: &mut [Complex<T>]) -> Result<(), AnalyticError> {
        let mut h_spectrum = vec![Complex::zero(); self.length];
        let mut full_scratch = vec![
            Complex::zero();
            self.fft_forward_scratch_size
                .max(self.fft_inverse_scratch_size)
                + self.length
        ];

        let scale = (1f64 / self.length as f64).as_();

        let (complex_scratch, rem) = full_scratch.split_at_mut(self.length);

        for (input, output) in input
            .chunks_exact(self.length)
            .zip(output.chunks_exact_mut(self.length))
        {
            for (dst, &src) in complex_scratch.iter_mut().zip(input.iter()) {
                *dst = Complex::new(src, T::zero());
            }

            let (forward_scratch, _) = rem.split_at_mut(self.fft_forward_scratch_size);
            self.forward_fft
                .execute_with_scratch(complex_scratch, forward_scratch)
                .map_err(|x| AnalyticError::FftError(x.to_string()))?;

            if self.length.is_multiple_of(2) {
                h_spectrum[0] = Complex::new(T::one(), T::zero());
                h_spectrum[self.length / 2] = Complex::new(T::one(), T::zero());
                let h_slice = &mut h_spectrum[1..self.length / 2];
                for val in h_slice.iter_mut() {
                    *val = Complex::new(T::TWO, T::zero());
                }
            } else {
                h_spectrum[0] = Complex::new(T::one(), T::zero());
                let h_slice = &mut h_spectrum[1..self.length.div_ceil(2)];
                for val in h_slice.iter_mut() {
                    *val = Complex::new(T::TWO, T::zero());
                }
            }

            for (dst, h_scale) in complex_scratch.iter_mut().zip(h_spectrum.iter()) {
                *dst = (*dst * h_scale) * scale;
            }

            let (inverse_scratch, _) = rem.split_at_mut(self.fft_inverse_scratch_size);
            self.inverse_fft
                .execute_destructive_with_scratch(complex_scratch, output, inverse_scratch)
                .map_err(|x| AnalyticError::FftError(x.to_string()))?;
        }

        Ok(())
    }
}

fn create_hilbert_real_impl<T: AnalyticsSample>(
    len: usize,
) -> Result<Arc<dyn AnalyticExecutor<T> + Send + Sync>, AnalyticError>
where
    f64: AsPrimitive<T>,
{
    let forward_fft = T::fft(len, FftDirection::Forward)?;
    let inverse_fft = T::fft(len, FftDirection::Inverse)?;
    let fft_forward_scratch_size = forward_fft.scratch_length();
    let fft_inverse_scratch_size = inverse_fft.destructive_scratch_length();
    Ok(Arc::new(HilbertImpl {
        forward_fft,
        inverse_fft,
        fft_forward_scratch_size,
        fft_inverse_scratch_size,
        length: len,
    }))
}

pub fn hilbert_f32(
    len: usize,
) -> Result<Arc<dyn AnalyticExecutor<f32> + Send + Sync>, AnalyticError> {
    create_hilbert_real_impl(len)
}

pub fn hilbert_f64(
    len: usize,
) -> Result<Arc<dyn AnalyticExecutor<f64> + Send + Sync>, AnalyticError> {
    create_hilbert_real_impl(len)
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_complex::ComplexFloat;

    #[test]
    fn test_hilbert() {
        let input = vec![1.0, 2.0, 3.0, 4.0];
        let expected_output = vec![
            Complex::new(1.0, 1.0),
            Complex::new(2.0, -1.0),
            Complex::new(3.0, -1.0),
            Complex::new(4.0, 1.0),
        ];
        let transform = hilbert_f32(input.len()).unwrap();
        let mut output = vec![Complex::zero(); input.len()];
        transform.execute(&input, &mut output).unwrap();
        output
            .iter()
            .zip(expected_output.iter())
            .for_each(|(x, y)| {
                assert!((x - y).abs() < 1e-5, "x = {}, y = {}", x, y);
            });
    }

    #[test]
    fn test_hilbert_odd() {
        let input = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let expected_output = vec![
            Complex::new(1., 1.70130162),
            Complex::new(2., -1.37638192),
            Complex::new(3., -0.64983939),
            Complex::new(4., -1.37638192),
            Complex::new(5., 1.70130162),
        ];
        let transform = hilbert_f32(input.len()).unwrap();
        let mut output = vec![Complex::zero(); input.len()];
        transform.execute(&input, &mut output).unwrap();
        assert_eq!(output.len(), expected_output.len());
        output
            .iter()
            .zip(expected_output.iter())
            .for_each(|(x, y)| {
                assert!((x - y).abs() < 1e-5, "x = {}, y = {}", x, y);
            });
    }
}
