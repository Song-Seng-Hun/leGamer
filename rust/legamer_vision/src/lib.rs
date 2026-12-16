//! Pure image math, no capture/input hooks. Pillow11.3 uint8 bilinear parity.
//! Resampling convention adapted from Pillow/libImaging/Resample.c; see
//! LICENSES/Pillow-MIT-CMU.txt and docs/NATIVE_VISION.md for attribution.
const Q: i32 = 1 << 22;

fn weights(input: usize, output: usize) -> Vec<(usize, Vec<i32>)> {
    let scale = input as f64 / output as f64;
    let support = scale.max(1.0);
    let inverse = 1.0 / support;
    (0..output)
        .map(|pixel| {
            let center = (pixel as f64 + 0.5) * scale;
            let first = ((center - support + 0.5) as isize).max(0) as usize;
            let end = ((center + support + 0.5) as usize).min(input);
            let values: Vec<f64> = (first..end)
                .map(|i| (1.0 - ((i as f64 - center + 0.5) * inverse).abs()).max(0.0))
                .collect();
            let sum: f64 = values.iter().sum();
            (
                first,
                values
                    .iter()
                    .map(|v| (0.5 + v / sum * Q as f64) as i32)
                    .collect(),
            )
        })
        .collect()
}
fn pixel(value: i32) -> u8 {
    (value >> 22).clamp(0, 255) as u8
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn horizontal_four_channel(
    source: *const u8,
    row_pitch: usize,
    column_pitch: usize,
    weights: &[(usize, Vec<i32>)],
    destination: &mut [u8],
    reverse: bool,
) {
    use std::arch::x86_64::*;

    let bias = _mm_set1_epi32(Q / 2);
    let row_bytes = weights.len() * 3;
    for (y, out) in destination.chunks_exact_mut(row_bytes).enumerate() {
        let row = source.add(y * row_pitch);
        for ((start, coeffs), rgb) in weights.iter().zip(out.chunks_exact_mut(3)) {
            let first = row.add(*start * column_pitch);
            let mut sums = bias;
            for (i, &coeff) in coeffs.iter().enumerate() {
                // The caller validated the complete span with four bytes per pixel.
                let packed = first.add(i * column_pitch).cast::<i32>().read_unaligned();
                let pixels = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(packed));
                sums = _mm_add_epi32(sums, _mm_mullo_epi32(pixels, _mm_set1_epi32(coeff)));
            }
            let shifted = _mm_srai_epi32::<22>(sums);
            let clamped = _mm_packus_epi16(_mm_packs_epi32(shifted, shifted), shifted);
            let [a, g, b, _] = _mm_cvtsi128_si32(clamped).to_le_bytes();
            let pixel = if reverse { [b, g, a] } else { [a, g, b] };
            rgb.copy_from_slice(&pixel);
        }
    }
}

#[no_mangle]
pub extern "C" fn legamer_vision_version() -> u32 {
    1
}

/// Caller owns disjoint source/destination buffers for the entire synchronous call.
/// Positive pitched/cropped HWC input, channel stride1, BGR/BGRA/RGB/RGBA8.
/// All dimensions/spans are checked before any pointer read/write. No retention.
#[no_mangle]
pub unsafe extern "C" fn legamer_letterbox_u8(
    src: *const u8,
    src_len: usize,
    h: usize,
    w: usize,
    row: usize,
    column: usize,
    format: u32,
    canvas_h: usize,
    canvas_w: usize,
    resized_h: usize,
    resized_w: usize,
    top: usize,
    left: usize,
    threshold: u8,
    dst: *mut u8,
    dst_len: usize,
    black: *mut u8,
) -> i32 {
    if src.is_null() || dst.is_null() || black.is_null() || format > 3 {
        return -1;
    }
    if [h, w, canvas_h, canvas_w, resized_h, resized_w]
        .iter()
        .any(|n| *n == 0 || *n > 16384)
    {
        return -2;
    }
    let channels = if format == 1 || format == 3 { 4 } else { 3 };
    if row > (1usize << 30) || column > 65536 || top > canvas_h || left > canvas_w {
        return -2;
    }
    if column < channels
        || row < (w - 1) * column + channels
        || src_len < (h - 1) * row + (w - 1) * column + channels
    {
        return -2;
    }
    if top + resized_h > canvas_h
        || left + resized_w > canvas_w
        || dst_len < canvas_h * canvas_w * 3
    {
        return -2;
    }
    if h * w > 67_108_864 || h * resized_w > 67_108_864 || canvas_h * canvas_w > 16_777_216 {
        return -2;
    }
    let reverse = format <= 1;
    let mut is_black = true;
    'scan: for y in 0..h {
        for x in 0..w {
            let at = y * row + x * column;
            if *src.add(at) > threshold
                || *src.add(at + 1) > threshold
                || *src.add(at + 2) > threshold
            {
                is_black = false;
                break 'scan;
            }
        }
    }
    let horizontal = weights(w, resized_w);
    let vertical = weights(h, resized_h);
    let mut intermediate = Vec::<u8>::new();
    if intermediate.try_reserve_exact(h * resized_w * 3).is_err() {
        return -3;
    }
    intermediate.resize(h * resized_w * 3, 0);
    #[cfg(target_arch = "x86_64")]
    let fast = channels == 4 && std::arch::is_x86_feature_detected!("sse4.1");
    #[cfg(not(target_arch = "x86_64"))]
    let fast = false;
    if fast {
        #[cfg(target_arch = "x86_64")]
        horizontal_four_channel(src, row, column, &horizontal, &mut intermediate, reverse);
    } else {
        for y in 0..h {
            for (x, (start, coeffs)) in horizontal.iter().enumerate() {
                let mut sums = [Q / 2; 3];
                for (i, k) in coeffs.iter().enumerate() {
                    let at = y * row + (start + i) * column;
                    for c in 0..3 {
                        sums[c] += *src.add(at + if reverse { 2 - c } else { c }) as i32 * k;
                    }
                }
                let at = (y * resized_w + x) * 3;
                intermediate[at] = pixel(sums[0]);
                intermediate[at + 1] = pixel(sums[1]);
                intermediate[at + 2] = pixel(sums[2]);
            }
        }
    }
    std::ptr::write_bytes(dst, 0, canvas_h * canvas_w * 3);
    let mut sums = vec![Q / 2; resized_w * 3];
    for (y, (start, coeffs)) in vertical.iter().enumerate() {
        sums.fill(Q / 2);
        for (i, k) in coeffs.iter().enumerate() {
            let line = &intermediate[(start + i) * resized_w * 3..(start + i + 1) * resized_w * 3];
            for (sum, value) in sums.iter_mut().zip(line) {
                *sum += *value as i32 * k;
            }
        }
        let at = ((y + top) * canvas_w + left) * 3;
        for (i, value) in sums.iter().enumerate() {
            *dst.add(at + i) = pixel(*value);
        }
    }
    *black = u8::from(is_black);
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_bad_spans_before_dereference() {
        let src = [0u8; 12];
        let mut out = [0u8; 12];
        let mut black = 0;
        assert_eq!(
            unsafe {
                legamer_letterbox_u8(
                    src.as_ptr(),
                    3,
                    2,
                    2,
                    6,
                    3,
                    0,
                    2,
                    2,
                    2,
                    2,
                    0,
                    0,
                    8,
                    out.as_mut_ptr(),
                    12,
                    &mut black,
                )
            },
            -2
        );
    }
    #[test]
    fn identity_bgra_ignores_alpha() {
        let src = [1u8, 2, 3, 255, 4, 5, 6, 255];
        let mut out = [0u8; 6];
        let mut black = 0;
        assert_eq!(
            unsafe {
                legamer_letterbox_u8(
                    src.as_ptr(),
                    8,
                    1,
                    2,
                    8,
                    4,
                    1,
                    1,
                    2,
                    1,
                    2,
                    0,
                    0,
                    8,
                    out.as_mut_ptr(),
                    6,
                    &mut black,
                )
            },
            0
        );
        assert_eq!(out, [3, 2, 1, 6, 5, 4]);
        assert_eq!(black, 1);
    }
}


/// Exact error sums for equal-length contiguous uint8 buffers. No allocation,
/// retained pointer or OS work. Caller provides valid spans and aligned u64
/// outputs. The bound keeps slice size and both integer/float-exact totals safe.
#[no_mangle]
pub unsafe extern "C" fn legamer_quality_u8(
    left: *const u8, right: *const u8, count: usize,
    squared: *mut u64, absolute: *mut u64,
) -> i32 {
    if left.is_null() || right.is_null() || squared.is_null() || absolute.is_null() { return -1; }
    if count == 0 || count > (1usize << 30) { return -2; }
    if (left as usize).checked_add(count).is_none() || (right as usize).checked_add(count).is_none() { return -2; }
    let a=std::slice::from_raw_parts(left,count);
    let b=std::slice::from_raw_parts(right,count);
    let mut sse=0u64;let mut sae=0u64;
    for (&x,&y) in a.iter().zip(b.iter()) {
        let delta=(x as i16-y as i16).unsigned_abs() as u64;
        sse+=delta*delta;sae+=delta;
    }
    *squared=sse;*absolute=sae;0
}

#[cfg(test)]
mod quality_tests {
    use super::*;
    #[test]
    fn exact_large_sums_exceed_u32() {
        let a=vec![255u8;1<<20];let b=vec![0u8;1<<20];let mut sq=0;let mut ab=0;
        assert_eq!(unsafe{legamer_quality_u8(a.as_ptr(),b.as_ptr(),a.len(),&mut sq,&mut ab)},0);
        assert_eq!(sq,65025u64*(1<<20));assert_eq!(ab,255u64*(1<<20));
    }
    #[test]
    fn invalid_spans_are_rejected_before_read() {
        let a=[0u8];let mut sq=7;let mut ab=8;
        assert_eq!(unsafe{legamer_quality_u8(std::ptr::null(),a.as_ptr(),1,&mut sq,&mut ab)},-1);
        assert_eq!(unsafe{legamer_quality_u8(a.as_ptr(),a.as_ptr(),0,&mut sq,&mut ab)},-2);
        assert_eq!(unsafe{legamer_quality_u8(a.as_ptr(),a.as_ptr(),(1<<30)+1,&mut sq,&mut ab)},-2);
        assert_eq!((sq,ab),(7,8));
    }
}
