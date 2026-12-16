use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;
use std::slice;

#[no_mangle]
pub extern "C" fn legamer_events_version() -> u32 { 1 }

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Event<'a> {
    #[serde(borrow)]
    event_id: std::borrow::Cow<'a, str>,
    #[serde(borrow)]
    episode_id: std::borrow::Cow<'a, str>,
    sequence: i64,
    occurred_ns: i64,
    available_ns: i64,
    #[serde(borrow)]
    kind: std::borrow::Cow<'a, str>,
    #[serde(default, borrow)]
    channel: std::borrow::Cow<'a, str>,
    #[serde(default, borrow)]
    value: Option<&'a RawValue>,
    #[serde(default, borrow)]
    step_id: std::borrow::Cow<'a, str>,
}

#[derive(Default, Serialize)]
struct Columns<'a> {
    event_id: Vec<std::borrow::Cow<'a, str>>,
    episode_id: Vec<std::borrow::Cow<'a, str>>,
    sequence: Vec<i64>,
    occurred_ns: Vec<i64>,
    available_ns: Vec<i64>,
    kind: Vec<std::borrow::Cow<'a, str>>,
    channel: Vec<std::borrow::Cow<'a, str>>,
    value_json: Vec<Option<&'a RawValue>>,
    step_id: Vec<std::borrow::Cow<'a, str>>,
}

fn convert(input: &[u8]) -> Option<Vec<u8>> {
    let input = std::str::from_utf8(input).ok()?;
    // Python splitlines recognizes extra Unicode line boundaries.
    if input.bytes().any(|b| matches!(b, 0x0b | 0x0c | 0x1c..=0x1e)) ||
        input.as_bytes().iter().enumerate().any(|(i, b)| *b == b'\r' && input.as_bytes().get(i+1) != Some(&b'\n')) ||
        input.contains(['\u{85}', '\u{2028}', '\u{2029}']) {
        return None;
    }
    let mut columns = Columns::default();
    for line in input.lines() {
        if !line.trim_start().starts_with('{') { return None; }
        let row: Event = serde_json::from_str(line).ok()?;
        if row.event_id.is_empty() || row.episode_id.is_empty() ||
            row.sequence < 0 || row.occurred_ns < 0 || row.available_ns < row.occurred_ns {
            return None;
        }
        columns.event_id.push(row.event_id);
        columns.episode_id.push(row.episode_id);
        columns.sequence.push(row.sequence);
        columns.occurred_ns.push(row.occurred_ns);
        columns.available_ns.push(row.available_ns);
        columns.kind.push(row.kind);
        columns.channel.push(row.channel);
        columns.value_json.push(row.value);
        columns.step_id.push(row.step_id);
    }
    serde_json::to_vec(&columns).ok()
}

#[no_mangle]
pub unsafe extern "C" fn batch_events(input: *const u8, len: usize, output_len: *mut usize) -> *mut u8 {
    if input.is_null() || output_len.is_null() || len > 2 * 1024 * 1024 {
        return std::ptr::null_mut();
    }
    let input = unsafe { slice::from_raw_parts(input, len) };
    match convert(input) {
        Some(bytes) => {
            let mut bytes = bytes.into_boxed_slice();
            unsafe { *output_len = bytes.len(); }
            let pointer = bytes.as_mut_ptr();
            std::mem::forget(bytes);
            pointer
        }
        None => std::ptr::null_mut(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn free_bytes(pointer: *mut u8, len: usize) {
    if !pointer.is_null() {
        unsafe { drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(pointer, len))); }
    }
}
