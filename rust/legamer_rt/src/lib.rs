use std::sync::atomic::{AtomicI32, Ordering};
mod raw_input;

#[no_mangle]
pub extern "C" fn legamer_rt_version() -> u32 {
    1
}

// The aligned caller-owned word is accessed atomically on both sides via this ABI.
#[no_mangle]
pub unsafe extern "C" fn legamer_rt_request_stop(flag: *mut i32) {
    if !flag.is_null() && (flag as usize) % std::mem::align_of::<AtomicI32>() == 0 {
        AtomicI32::from_ptr(flag).store(1, Ordering::Release);
    }
}
fn chord(x: f64, y: f64) -> f64 {
    let hi = x.abs().max(y.abs());
    let lo = x.abs().min(y.abs());
    if hi == 0.0 {
        0.0
    } else {
        let r = lo / hi;
        hi * (1.0 + r * r).sqrt()
    }
}
fn tangent(a: f64, b: f64, ha: f64, hb: f64) -> f64 {
    if a == 0.0 || b == 0.0 || (a > 0.0) != (b > 0.0) {
        return 0.0;
    }
    let scale = ha.max(hb);
    let ha = ha / scale;
    let hb = hb / scale;
    let w1 = 2.0 * hb + ha;
    let w2 = hb + 2.0 * ha;
    (w1 + w2) / (w1 / a + w2 / b)
}
fn progress(
    u: f64,
    axis: usize,
    d: [f64; 2],
    prev: Option<[f64; 2]>,
    next: Option<[f64; 2]>,
    mode: i32,
) -> f64 {
    if mode == 0 {
        return u;
    }
    let hp = prev.map(|v| chord(v[0], v[1])).unwrap_or(0.0);
    let hn = next.map(|v| chord(v[0], v[1])).unwrap_or(0.0);
    let u2 = u * u;
    let u3 = u2 * u;
    if hp == 0.0 && hn == 0.0 {
        let u4 = u3 * u;
        let u5 = u4 * u;
        return (10.0 * u3 - 15.0 * u4 + 6.0 * u5).clamp(0.0, 1.0);
    }
    let h = chord(d[0], d[1]);
    let delta = d[axis];
    if h == 0.0 || delta == 0.0 {
        return u;
    }
    let slope = delta / h;
    let m0 = match prev {
        None => slope,
        Some(v) => {
            if hp == 0.0 {
                0.0
            } else {
                tangent(v[axis] / hp, slope, hp, h)
            }
        }
    };
    let m1 = match next {
        None => slope,
        Some(v) => {
            if hn == 0.0 {
                0.0
            } else {
                tangent(slope, v[axis] / hn, h, hn)
            }
        }
    };
    let a = (m0 * h / delta).clamp(0.0, 3.0);
    let b = (m1 * h / delta).clamp(0.0, 3.0);
    ((-2.0 * u3 + 3.0 * u2) + (u3 - 2.0 * u2 + u) * a + (u3 - u2) * b).clamp(0.0, 1.0)
}
#[no_mangle]
pub unsafe extern "C" fn legamer_pchip_substeps(
    dx: f64,
    dy: f64,
    has_prev: i32,
    prev_dx: f64,
    prev_dy: f64,
    has_next: i32,
    next_dx: f64,
    next_dy: f64,
    carry_x: f64,
    carry_y: f64,
    substeps: i32,
    mode: i32,
    out_dx: *mut i32,
    out_dy: *mut i32,
    out_carry_x: *mut f64,
    out_carry_y: *mut f64,
) -> i32 {
    if !(1..=64).contains(&substeps)
        || !(0..=1).contains(&mode)
        || !(0..=1).contains(&has_prev)
        || !(0..=1).contains(&has_next)
        || out_dx.is_null()
        || out_dy.is_null()
        || out_carry_x.is_null()
        || out_carry_y.is_null()
    {
        return -1;
    }
    if ![dx, dy, prev_dx, prev_dy, next_dx, next_dy, carry_x, carry_y]
        .iter()
        .all(|v| v.is_finite())
    {
        return -1;
    }
    if !chord(dx, dy).is_finite()
        || (has_prev == 1 && !chord(prev_dx, prev_dy).is_finite())
        || (has_next == 1 && !chord(next_dx, next_dy).is_finite())
    {
        return -1;
    }
    let sums = [dx + carry_x, dy + carry_y];
    let totals = [sums[0].round_ties_even(), sums[1].round_ties_even()];
    if !totals
        .iter()
        .all(|v| v.is_finite() && *v >= i32::MIN as f64 && *v <= i32::MAX as f64)
    {
        return -1;
    }
    let prev = if has_prev == 1 {
        Some([prev_dx, prev_dy])
    } else {
        None
    };
    let next = if has_next == 1 {
        Some([next_dx, next_dy])
    } else {
        None
    };
    let mut last = [0i64, 0i64];
    for k in 0..substeps {
        let u = (k + 1) as f64 / substeps as f64;
        for axis in 0..2 {
            let p = if totals == [0.0, 0.0] {
                u
            } else {
                progress(u, axis, [dx, dy], prev, next, mode)
            };
            if !p.is_finite() {
                return -1;
            }
            let total = totals[axis] as i64;
            let mut at = if k == substeps - 1 {
                total
            } else {
                (totals[axis] * p).round_ties_even() as i64
            };
            at = if total >= 0 {
                at.max(last[axis]).min(total)
            } else {
                at.min(last[axis]).max(total)
            };
            let ptr = if axis == 0 { out_dx } else { out_dy };
            *ptr.add(k as usize) = (at - last[axis]) as i32;
            last[axis] = at;
        }
    }
    *out_carry_x = sums[0] - totals[0];
    *out_carry_y = sums[1] - totals[1];
    0
}

#[no_mangle]
pub unsafe extern "C" fn legamer_client_to_absolute(
    x: f64,
    y: f64,
    w: i32,
    h: i32,
    ox: i32,
    oy: i32,
    vx: i32,
    vy: i32,
    vw: i32,
    vh: i32,
    out_x: *mut i32,
    out_y: *mut i32,
) -> i32 {
    if out_x.is_null()
        || out_y.is_null()
        || !x.is_finite()
        || !y.is_finite()
        || w < 1
        || h < 1
        || x < 0.0
        || x >= w as f64
        || y < 0.0
        || y >= h as f64
        || vw < 2
        || vh < 2
        || vw > 65536
        || vh > 65536
    {
        return 4;
    }
    let sx = ox as f64 + x;
    let sy = oy as f64 + y;
    if sx < vx as f64
        || sx >= vx as f64 + vw as f64
        || sy < vy as f64
        || sy >= vy as f64 + vh as f64
    {
        return 4;
    }
    *out_x = ((sx - vx as f64 + 0.5) * 65536.0 / vw as f64) as i32;
    *out_y = ((sy - vy as f64 + 0.5) * 65536.0 / vh as f64) as i32;
    0
}
#[cfg(windows)]
mod win {
    use super::*;
    #[repr(C)]
    #[derive(Default)]
    pub(super) struct Point {
        pub(super) x: i32,
        pub(super) y: i32,
    }
    #[repr(C)]
    #[derive(Default)]
    pub(super) struct Rect {
        pub(super) left: i32,
        pub(super) top: i32,
        pub(super) right: i32,
        pub(super) bottom: i32,
    }
    #[repr(C)]
    struct Mouse {
        dx: i32,
        dy: i32,
        data: u32,
        flags: u32,
        time: u32,
        extra: usize,
    }
    // MOUSEINPUT is the largest INPUT union arm; repr(C) retains its ABI padding.
    #[repr(C)]
    struct Input {
        kind: u32,
        mouse: Mouse,
    }
    #[link(name = "user32")]
    extern "system" {
        pub(super) fn IsWindow(hwnd: isize) -> i32;
        pub(super) fn IsWindowVisible(hwnd: isize) -> i32;
        pub(super) fn IsIconic(hwnd: isize) -> i32;
        pub(super) fn GetWindowThreadProcessId(hwnd: isize, pid: *mut u32) -> u32;
        pub(super) fn GetForegroundWindow() -> isize;
        pub(super) fn GetClientRect(hwnd: isize, rect: *mut Rect) -> i32;
        pub(super) fn ClientToScreen(hwnd: isize, point: *mut Point) -> i32;
        pub(super) fn GetCursorPos(point: *mut Point) -> i32;
        fn GetAsyncKeyState(key: i32) -> i16;
        fn GetSystemMetrics(index: i32) -> i32;
        pub(super) fn SetThreadDpiAwarenessContext(ctx: isize) -> isize;
        fn SendInput(count: u32, input: *const Input, size: i32) -> u32;
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn QueryPerformanceCounter(value: *mut i64) -> i32;
        fn QueryPerformanceFrequency(value: *mut i64) -> i32;
    }
    #[link(name = "winmm")]
    extern "system" {
        fn timeBeginPeriod(ms: u32) -> u32;
        fn timeEndPeriod(ms: u32) -> u32;
    }
    struct Timer(bool);
    impl Drop for Timer {
        fn drop(&mut self) {
            if self.0 {
                unsafe {
                    timeEndPeriod(1);
                }
            }
        }
    }
    struct Dpi(isize);
    impl Drop for Dpi {
        fn drop(&mut self) {
            if self.0 != 0 {
                unsafe {
                    SetThreadDpiAwarenessContext(self.0);
                }
            }
        }
    }
    unsafe fn stopped(flag: *mut i32) -> bool {
        AtomicI32::from_ptr(flag).load(Ordering::Acquire) != 0
    }
    pub unsafe fn execute(
        xs: *const i32,
        ys: *const i32,
        n: i32,
        duration: u32,
        hwnd: isize,
        pid: u32,
        w: i32,
        h: i32,
        ox: i32,
        oy: i32,
        relative: i32,
        start_x: f64,
        start_y: f64,
        flag: *mut i32,
        lease_us: u64,
        done: *mut i32,
        out_x: *mut f64,
        out_y: *mut f64,
    ) -> i32 {
        let _timer = Timer(timeBeginPeriod(1) == 0);
        let _dpi = Dpi(SetThreadDpiAwarenessContext(-4));
        if _dpi.0 == 0 {
            return -3;
        }
        let mut freq = 0;
        let mut begin = 0;
        if QueryPerformanceFrequency(&mut freq) == 0
            || freq <= 0
            || QueryPerformanceCounter(&mut begin) == 0
        {
            return -3;
        }
        let mut x = start_x;
        let mut y = start_y;
        for k in 0..n {
            let target_us = (k as u64 + 1) * duration as u64 / n as u64;
            loop {
                if stopped(flag) {
                    return 1;
                }
                let mut now = 0;
                if QueryPerformanceCounter(&mut now) == 0 {
                    return -3;
                }
                let elapsed = (now - begin) as f64 * 1_000_000.0 / freq as f64;
                if elapsed >= lease_us as f64 {
                    return 6;
                }
                if elapsed >= target_us as f64 {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_micros(
                    ((target_us as f64 - elapsed) as u64).clamp(1, 1000),
                ));
            }
            if GetAsyncKeyState(0x11) < 0
                && GetAsyncKeyState(0x12) < 0
                && (GetAsyncKeyState(0x13) < 0 || GetAsyncKeyState(0x03) < 0)
            {
                return 2;
            }
            let mut actual_pid = 0;
            let mut rect = Rect::default();
            let mut origin = Point::default();
            if IsWindow(hwnd) == 0
                || GetWindowThreadProcessId(hwnd, &mut actual_pid) == 0
                || actual_pid != pid
                || IsWindowVisible(hwnd) == 0
                || IsIconic(hwnd) != 0
                || GetForegroundWindow() != hwnd
                || GetClientRect(hwnd, &mut rect) == 0
                || ClientToScreen(hwnd, &mut origin) == 0
                || (
                    rect.right - rect.left,
                    rect.bottom - rect.top,
                    origin.x,
                    origin.y,
                ) != (w, h, ox, oy)
            {
                return 3;
            }
            let dx = *xs.add(k as usize);
            let dy = *ys.add(k as usize);
            let nx = x + dx as f64;
            let ny = y + dy as f64;
            let (ax, ay, flags) = if relative == 0 {
                if nx < 0.0 || nx >= w as f64 || ny < 0.0 || ny >= h as f64 {
                    return 4;
                }
                let mut cursor = Point::default();
                if GetCursorPos(&mut cursor) == 0 {
                    return -3;
                }
                if ((cursor.x as f64 - ox as f64 - x).powi(2)
                    + (cursor.y as f64 - oy as f64 - y).powi(2))
                .sqrt()
                    > 1.0
                {
                    return 5;
                }
                let mut ax = 0;
                let mut ay = 0;
                let code = legamer_client_to_absolute(
                    nx,
                    ny,
                    w,
                    h,
                    ox,
                    oy,
                    GetSystemMetrics(76),
                    GetSystemMetrics(77),
                    GetSystemMetrics(78),
                    GetSystemMetrics(79),
                    &mut ax,
                    &mut ay,
                );
                if code != 0 {
                    return code;
                }
                (ax, ay, 0x0001 | 0x8000 | 0x4000)
            } else {
                (dx, dy, 0x0001)
            };
            if stopped(flag) {
                return 1;
            }
            if dx != 0 || dy != 0 {
                let input = Input {
                    kind: 0,
                    mouse: Mouse {
                        dx: ax,
                        dy: ay,
                        data: 0,
                        flags,
                        time: 0,
                        extra: 0x4C474D52,
                    },
                };
                if SendInput(1, &input, std::mem::size_of::<Input>() as i32) != 1 {
                    return -4;
                }
            }
            x = nx;
            y = ny;
            *done = k + 1;
            *out_x = x;
            *out_y = y;
        }
        0
    }
}
#[no_mangle]
pub unsafe extern "C" fn legamer_execute_substeps_win32(
    xs: *const i32,
    ys: *const i32,
    n: i32,
    duration_us: u32,
    hwnd: usize,
    pid: u32,
    w: i32,
    h: i32,
    ox: i32,
    oy: i32,
    relative: i32,
    start_x: f64,
    start_y: f64,
    flag: *mut i32,
    lease_us: u64,
    armed: i32,
    done: *mut i32,
    out_x: *mut f64,
    out_y: *mut f64,
) -> i32 {
    if done.is_null() || out_x.is_null() || out_y.is_null() {
        return -1;
    }
    *done = 0;
    *out_x = start_x;
    *out_y = start_y;
    if armed != 1 || std::env::var("LEGAMER_TEST_NO_OS_INPUT").as_deref() == Ok("1") {
        return -11;
    }
    if xs.is_null()
        || ys.is_null()
        || flag.is_null()
        || (flag as usize) % std::mem::align_of::<AtomicI32>() != 0
        || !(1..=64).contains(&n)
        || duration_us == 0
        || duration_us > 1_000_000
        || lease_us == 0
        || hwnd == 0
        || pid == 0
        || w < 1
        || h < 1
        || !start_x.is_finite()
        || !start_y.is_finite()
        || !(0..=1).contains(&relative)
    {
        return -1;
    }
    #[cfg(windows)]
    {
        return win::execute(
            xs,
            ys,
            n,
            duration_us,
            hwnd as isize,
            pid,
            w,
            h,
            ox,
            oy,
            relative,
            start_x,
            start_y,
            flag,
            lease_us,
            done,
            out_x,
            out_y,
        );
    }
    #[cfg(not(windows))]
    {
        -10
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn absolute_scaling_and_bounds() {
        unsafe {
            let mut x = 0;
            let mut y = 0;
            assert_eq!(
                legamer_client_to_absolute(
                    80.0, 60.0, 320, 240, 10, 20, -100, -50, 2000, 1000, &mut x, &mut y
                ),
                0
            );
            assert_eq!(
                (x, y),
                (
                    ((190.5f64 * 65536.0 / 2000.0) as i32),
                    ((130.5f64 * 65536.0 / 1000.0) as i32)
                )
            );
            assert_eq!(
                legamer_client_to_absolute(
                    -1.0, 0.0, 320, 240, 0, 0, 0, 0, 2000, 1000, &mut x, &mut y
                ),
                4
            );
        }
    }
    #[test]
    fn null_planner_rejected() {
        unsafe {
            assert_eq!(
                legamer_pchip_substeps(
                    1.,
                    0.,
                    0,
                    0.,
                    0.,
                    0,
                    0.,
                    0.,
                    0.,
                    0.,
                    10,
                    1,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut()
                ),
                -1
            );
        }
    }
}
