//! State of the legacy descriptors shared by RNN and batch normalization.
use super::*;

#[derive(Clone)]
pub(super) enum State {
    Empty,
    Dropout,
    Tensor(i32, Vec<i32>, Vec<i32>),
    Network(rnn::Net),
    Data(rnn::Data),
}

pub(super) fn put(d: Ptr, kind: i32, value: State) -> Result<()> {
    let mut map = descriptors().lock().unwrap();
    let (tag, state) = map.get_mut(&(d as usize)).ok_or(BAD)?;
    check(*tag == kind)?;
    *state = value;
    Ok(())
}
pub(super) fn get(d: Ptr) -> Result<State> {
    descriptors()
        .lock()
        .unwrap()
        .get(&(d as usize))
        .map(|(_, v)| v.clone())
        .ok_or(BAD)
}
#[no_mangle]
pub extern "C" fn cudnnSetTensorNdDescriptor(
    d: Ptr,
    ty: i32,
    n: i32,
    dims: *const i32,
    strides: *const i32,
) -> i32 {
    status((|| {
        check((1..=8).contains(&n) && !dims.is_null() && !strides.is_null())?;
        let read = |p| unsafe { std::slice::from_raw_parts(p, n as usize).to_vec() };
        let (a, b) = (read(dims), read(strides));
        check(a.iter().all(|&x| x > 0) && b.iter().all(|&x| x >= 0))?;
        put(d, 10, State::Tensor(ty, a, b))
    })())
}
#[no_mangle]
pub extern "C" fn cudnnGetTensorNdDescriptor(
    d: Ptr,
    n: i32,
    ty: *mut i32,
    rank: *mut i32,
    dims: *mut i32,
    strides: *mut i32,
) -> i32 {
    status((|| {
        let State::Tensor(t, a, b) = get(d)? else {
            return Err(BAD);
        };
        check(
            n >= 0
                && !rank.is_null()
                && !ty.is_null()
                && (n == 0 || (!dims.is_null() && !strides.is_null())),
        )?;
        unsafe {
            *rank = a.len() as i32;
            *ty = t;
            for i in 0..a.len().min(n as usize) {
                *dims.add(i) = a[i];
                *strides.add(i) = b[i];
            }
        }
        Ok(())
    })())
}
