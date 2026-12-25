use super::*;
use std::ptr::null_mut;

#[test]
#[cfg(unix)]
fn serial_device_functions() {
    let out = std::env::temp_dir().join(format!("amda-dnn-{}", std::process::id()));
    std::fs::create_dir(&out).unwrap();
    let exe = out.join("host");
    assert!(std::process::Command::new("c++")
        .current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/src/cudnn"))
        .args(["-std=c++17", "-O2", "host.cpp", "-o"])
        .arg(&exe)
        .status()
        .unwrap()
        .success());
    let result = std::process::Command::new(&exe).status().unwrap();
    std::fs::remove_dir_all(out).unwrap();
    assert!(result.success());
}
fn create(k: i32) -> Ptr {
    let mut d = null_mut();
    assert_eq!(cudnnBackendCreateDescriptor(k, &mut d), 0);
    d
}
fn set(d: Ptr, a: i32, t: i32, v: &[i64]) {
    assert_eq!(
        cudnnBackendSetAttribute(d, a, t, v.len() as i64, v.as_ptr().cast()),
        0
    );
}
#[test]
fn attributes_and_lifetimes() {
    let d = create(17);
    assert_eq!(cudnnBackendFinalize(d), BAD);
    let dims = [1i64, 3, 9];
    assert_eq!(
        cudnnBackendSetAttribute(d, 902, 1, 3, dims.as_ptr().cast()),
        BAD
    );
    assert_eq!(
        cudnnBackendSetAttribute(d, 901, 1, 2, dims.as_ptr().cast()),
        BAD
    );
    assert_eq!(cudnnBackendSetAttribute(d, 901, 1, 1, null_mut()), BAD);
    set(d, 900, 3, &[4]);
    set(d, 901, 1, &[0]);
    set(d, 902, 3, &dims);
    set(d, 903, 3, &[27, 9, 1]);
    set(d, 906, 3, &[42]);
    assert_eq!(cudnnBackendFinalize(d), 0);
    assert_eq!(cudnnBackendFinalize(d), BAD);
    assert_eq!(
        cudnnBackendSetAttribute(d, 906, 3, 1, dims.as_ptr().cast()),
        BAD
    );
    let mut count = 0;
    let mut buf = [-1i64; 3];
    assert_eq!(
        cudnnBackendGetAttribute(d, 902, 3, 0, &mut count, null_mut()),
        0
    );
    assert_eq!(count, 3);
    assert_eq!(
        cudnnBackendGetAttribute(d, 902, 3, 2, &mut count, buf.as_mut_ptr().cast()),
        0
    );
    assert_eq!(buf, [1, 3, -1]);
    let graph = create(15);
    set(graph, 801, 15, &[d as i64]);
    assert_eq!(cudnnBackendDestroyDescriptor(d), 0);
    assert_eq!(cudnnBackendDestroyDescriptor(d), BAD);
    assert_eq!(cudnnBackendFinalize(graph), UNSUP);
    assert_eq!(cudnnBackendDestroyDescriptor(graph), 0);
}
#[test]
fn variant_pack_requires_unique_ids_and_matching_counts() {
    let v = create(16);
    set(v, 1000, 3, &[1, 1]);
    set(v, 1001, 6, &[10, 20]);
    assert_eq!(cudnnBackendFinalize(v), BAD);
    set(v, 1000, 3, &[1]);
    assert_eq!(cudnnBackendFinalize(v), BAD);
    set(v, 1000, 3, &[1, 2]);
    assert_eq!(cudnnBackendFinalize(v), 0);
    assert_eq!(cudnnBackendDestroyDescriptor(v), 0);
}
#[test]
fn rnn_weight_layout_and_training_status() {
    let (mut h, mut d, mut data) = (null_mut(), null_mut(), null_mut());
    assert_eq!(cudnnCreate(&mut h), 0);
    assert_eq!(cudnnCreateRNNDescriptor(&mut d), 0);
    assert_eq!(cudnnCreateRNNDataDescriptor(&mut data), 0);
    assert_eq!(
        cudnnSetRNNDescriptor_v8(d, 0, 2, 2, 1, 0, 0, 0, 0, 5, 8, 3, 2, null_mut(), 0),
        0
    );
    let mut bytes = 0;
    assert_eq!(cudnnGetRNNWeightSpaceSize(h, d, &mut bytes), 0);
    let first = 32 * (5 + 3 + 2) + 24;
    let next = 32 * (6 + 3 + 2) + 24;
    assert_eq!(bytes, 4 * 2 * (first + next));
    let mut projection = null_mut();
    assert_eq!(
        cudnnGetRNNWeightParams(
            h,
            d,
            3,
            bytes,
            null_mut(),
            8,
            null_mut(),
            &mut projection,
            null_mut(),
            null_mut()
        ),
        0
    );
    assert_eq!(projection as usize, bytes - 4 * 24);
    assert_eq!(
        cudnnSetRNNDataDescriptor(data, 0, 1, 3, 2, 5, [3, 1].as_ptr(), null_mut()),
        0
    );
    assert_eq!(
        cudnnGetRNNTempSpaceSizes(h, d, 1, data, &mut bytes, null_mut()),
        UNSUP
    );
    assert_eq!(
        cudnnGetRNNTempSpaceSizes(h, d, 0, data, &mut bytes, null_mut()),
        0
    );
    assert_eq!(bytes, 4 * (6 * 32 + 2 * 8 + 4 * 6));
    assert_eq!(cudnnDestroyRNNDataDescriptor(data), 0);
    assert_eq!(cudnnDestroyRNNDescriptor(d), 0);
    assert_eq!(cudnnDestroy(h), 0);
}

#[test]
fn heuristic_snapshot_and_workspace() {
    let mut handle = null_mut();
    assert_eq!(cudnnCreate(&mut handle), 0);
    let conv = create(1);
    set(conv, 100, 1, &[0]);
    set(conv, 101, 7, &[1]);
    for a in 102..=106 {
        set(conv, a, 3, &[1]);
    }
    assert_eq!(cudnnBackendFinalize(conv), 0);
    let op = create(10);
    set(op, 702, 15, &[conv as i64]);
    assert_eq!(cudnnBackendDestroyDescriptor(conv), 0);
    for (attr, dims) in [(703, [16, 4, 3]), (704, [2, 4, 7]), (705, [2, 16, 7])] {
        let t = create(17);
        set(t, 900, 3, &[4]);
        set(t, 901, 1, &[0]);
        set(t, 902, 3, &dims);
        set(t, 903, 3, &[dims[1] * dims[2], dims[2], 1]);
        set(t, 906, 3, &[attr as i64]);
        assert_eq!(cudnnBackendFinalize(t), 0);
        set(op, attr, 15, &[t as i64]);
        assert_eq!(cudnnBackendDestroyDescriptor(t), 0);
    }
    assert_eq!(cudnnBackendFinalize(op), 0);
    let graph = create(15);
    set(graph, 800, 0, &[handle as i64]);
    set(graph, 801, 15, &[op as i64]);
    assert_eq!(cudnnBackendFinalize(graph), 0);
    let heur = create(4);
    set(heur, 200, 8, &[0]);
    set(heur, 201, 15, &[graph as i64]);
    assert_eq!(cudnnBackendFinalize(heur), 0);
    let mut count = 0;
    assert_eq!(
        cudnnBackendGetAttribute(heur, 202, 15, 0, &mut count, null_mut()),
        0
    );
    assert_eq!(count, 1);
    let mut cfg = create(3);
    assert_eq!(
        cudnnBackendGetAttribute(
            heur,
            202,
            15,
            1,
            &mut count,
            std::ptr::from_mut(&mut cfg).cast()
        ),
        0
    );
    let plan = create(5);
    set(plan, 401, 15, &[cfg as i64]);
    for d in [cfg, heur, graph, op] {
        assert_eq!(cudnnBackendDestroyDescriptor(d), 0);
    }
    assert_eq!(cudnnBackendFinalize(plan), 0);
    let mut bytes = 0i64;
    assert_eq!(
        cudnnBackendGetAttribute(
            plan,
            402,
            3,
            1,
            &mut count,
            std::ptr::from_mut(&mut bytes).cast()
        ),
        0
    );
    assert_eq!(bytes, 4 * 3 * 7 * 4);
    let pack = create(16);
    set(pack, 1000, 3, &[704, 705, 703]);
    set(pack, 1001, 6, &[16, 32, 48]);
    assert_eq!(cudnnBackendFinalize(pack), 0);
    assert_eq!(cudnnBackendExecute(handle, plan, pack), BAD);
    for d in [plan, pack] {
        assert_eq!(cudnnBackendDestroyDescriptor(d), 0);
    }
    assert_eq!(cudnnDestroy(handle), 0);
}
