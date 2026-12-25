//! Attribute numbers follow cudnn_graph.h. Descriptor-valued attributes retain
//! immutable snapshots. GetAttribute fills descriptors allocated by the caller.
use super::*;
use std::sync::{Arc, LazyLock};

#[derive(Default, Clone)]
pub(super) struct Desc {
    pub kind: i32,
    ready: bool,
    values: HashMap<i32, (i32, Vec<i64>)>,
    refs: HashMap<i32, Vec<Arc<Desc>>>,
    plan: Option<Arc<conv::Plan>>,
}
static MAP: LazyLock<Mutex<HashMap<usize, Arc<Desc>>>> = LazyLock::new(Default::default);
impl Desc {
    pub fn list(&self, a: i32) -> Result<&[i64]> {
        self.values.get(&a).map(|v| v.1.as_slice()).ok_or(BAD)
    }
    pub fn val(&self, a: i32) -> Result<i64> {
        self.list(a)?.first().copied().ok_or(BAD)
    }
    pub fn real(&self, a: i32, default: f32) -> f32 {
        match self.values.get(&a) {
            Some((5, v)) => f64::from_bits(v[0] as u64) as f32,
            Some((_, v)) => f32::from_bits(v[0] as u32),
            None => default,
        }
    }
    pub fn child(&self, a: i32, k: i32) -> Result<&Arc<Desc>> {
        self.refs
            .get(&a)
            .and_then(|v| v.first())
            .filter(|d| d.kind == k)
            .ok_or(BAD)
    }
    fn put(&mut self, a: i32, v: i64) {
        self.values.insert(a, (3, vec![v]));
    }
    fn finish(&mut self) -> Result<()> {
        let require = |attrs: &[i32]| -> Result<()> {
            for a in attrs {
                self.val(*a)?;
            }
            Ok(())
        };
        match self.kind {
            17 => {
                conv::Tensor::read(self)?;
            }
            1 => {
                require(&[100, 101, 106])?;
                supported(self.val(100)? == 0 && self.val(101)? == 1)?;
                let n = self.val(106)?;
                supported((1..=3).contains(&n))?;
                for a in 102..=105 {
                    let v = self.list(a)?;
                    check(
                        v.len() == n as usize
                            && v.iter()
                                .all(|&x| (i64::from(a < 104)..=i32::MAX as i64).contains(&x)),
                    )?;
                }
            }
            0 => {
                supported(
                    matches!(self.val(0)?, 0 | 100)
                        && self.val(1)? == 0
                        && self.real(3, 0.) == 0.
                        && self.real(4, f32::MAX) == f32::MAX
                        && self.real(5, 0.) == 0.,
                )?;
            }
            10..=12 => {
                let a = self.base();
                self.child(a + 2, 1)?;
                for i in 3..=5 {
                    self.child(a + i, 17)?;
                }
                supported(self.real(a, 1.) == 1. && self.real(a + 1, 0.) == 0.)?;
            }
            13 => {
                if self.child(750, 0)?.val(0)? == 0 {
                    self.child(752, 17)?;
                } else {
                    check(!self.refs.contains_key(&752))?;
                }
                self.child(751, 17)?;
                self.child(753, 17)?;
            }
            15 => {
                supported(self.val(803).unwrap_or(0) == 0 && self.val(805).unwrap_or(0) == 0)?;
                self.plan = Some(Arc::new(conv::Plan::build(
                    self.refs.get(&801).ok_or(BAD)?,
                )?));
                self.put(802, 1);
            }
            2 => {
                check(self.val(1301)? == 0)?;
                self.plan = self.child(1300, 15)?.plan.clone();
                for (a, t) in [(1302, 15), (1303, 11), (1305, 19)] {
                    self.values.insert(a, (t, vec![]));
                }
            }
            3 | 5 => {
                let cfg = self.kind == 3;
                let source = if cfg {
                    self.child(300, 2)?
                } else {
                    self.child(401, 3)?
                };
                self.plan = source.plan.clone();
                self.put(
                    if cfg { 303 } else { 402 },
                    self.plan.as_ref().ok_or(BAD)?.workspace(),
                );
                if cfg {
                    self.put(304, 0);
                    self.values.insert(302, (15, vec![]));
                }
            }
            4 => {
                check((0..=3).contains(&self.val(200)?))?;
                supported(self.val(203).unwrap_or(0) == 0)?;
                let mut engine = Desc {
                    kind: 2,
                    ..Default::default()
                };
                engine.refs.insert(1300, vec![self.child(201, 15)?.clone()]);
                engine.put(1301, 0);
                engine.finish()?;
                let mut cfg = Desc {
                    kind: 3,
                    ..Default::default()
                };
                cfg.refs.insert(300, vec![Arc::new(engine)]);
                cfg.finish()?;
                self.refs.insert(202, vec![Arc::new(cfg)]);
            }
            16 => {
                let ids = self.list(1000)?;
                check(
                    ids.len() == self.list(1001)?.len()
                        && ids.iter().enumerate().all(|(i, id)| !ids[..i].contains(id)),
                )?;
            }
            _ => return Err(UNSUP),
        }
        self.ready = true;
        Ok(())
    }
    pub fn base(&self) -> i32 {
        match self.kind {
            10 => 700,
            11 => 712,
            _ => 706,
        }
    }
}

// Expected ABI type and maximum element count. Only writable attributes.
fn schema(k: i32, a: i32, t: i32) -> Result<(i32, i64)> {
    let scalar = if t == 5 { 5 } else { 4 };
    Ok(match (k, a) {
        (17, 900 | 904..=906) | (1, 106) | (2, 1301) => (3, 1),
        (17, 901) | (1, 100) | (0, 1) => (1, 1),
        (17, 902 | 903) | (1, 102..=105) => (3, 8),
        (17, 907 | 908) | (15, 803 | 805) => (2, 1),
        (17, 909) => (20, 1),
        (0, 0) => (14, 1),
        (0, 2) => (10, 1),
        (1, 101) => (7, 1),
        (0, 3..=5) | (10, 700 | 701) | (12, 706 | 707) | (11, 712 | 713) | (13, 754 | 755) => {
            (scalar, 1)
        }
        (10, 702..=705)
        | (12, 708..=711)
        | (11, 714..=717)
        | (13, 750..=753)
        | (2, 1300)
        | (3, 300)
        | (4, 201)
        | (5, 401) => (15, 1),
        (15, 800) | (5, 400) => (0, 1),
        (15, 801) => (15, 64),
        (18, 1500) | (21, 1601) => (1, 1),
        (18, 1503) => (5, 1),
        (19, 1520..=1523 | 1525..=1527) | (22, 1610..=1613) => (15, 1),
        (21, 1600) => (18, 1),
        (21, 1602) => (2, 1),
        (4, 200) => (8, 1),
        (4, 203) => (23, 1),
        (16, 1000) => (3, 64),
        (16, 1001) => (6, 64),
        (16, 1003) => (6, 1),
        _ => return Err(UNSUP),
    })
}
fn size(t: i32) -> usize {
    match t {
        2 => 1,
        0 | 3 | 5 | 6 | 15 => 8,
        _ => 4,
    }
}

#[no_mangle]
pub extern "C" fn cudnnBackendCreateDescriptor(kind: i32, out: *mut Ptr) -> i32 {
    if out.is_null() || !(0..=50).contains(&kind) {
        return BAD;
    }
    let id = NEXT_DESC.fetch_add(1, Ordering::Relaxed);
    MAP.lock().unwrap().insert(
        id,
        Arc::new(Desc {
            kind,
            ..Default::default()
        }),
    );
    unsafe { *out = id as Ptr };
    0
}
#[no_mangle]
pub extern "C" fn cudnnBackendDestroyDescriptor(d: Ptr) -> i32 {
    status(check(MAP.lock().unwrap().remove(&(d as usize)).is_some()))
}
#[no_mangle]
pub extern "C" fn cudnnBackendSetAttribute(
    d: Ptr,
    a: i32,
    t: i32,
    n: i64,
    p: *const c_void,
) -> i32 {
    status((|| {
        let mut map = MAP.lock().unwrap();
        let dst = map.get(&(d as usize)).ok_or(BAD)?;
        check(!dst.ready && !p.is_null())?;
        let (ty, max) = schema(dst.kind, a, t)?;
        check(t == ty && (1..=max).contains(&n))?;
        let mut v = vec![0i64; n as usize];
        for (i, x) in v.iter_mut().enumerate() {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    p.cast::<u8>().add(i * size(t)),
                    std::ptr::from_mut(x).cast(),
                    size(t),
                )
            };
            if t == 2 {
                check(*x <= 1)?;
            }
            if t == 0 {
                stream(*x as Ptr)?;
            }
        }
        if t == 15 {
            let refs = v
                .iter()
                .map(|&id| {
                    map.get(&(id as usize))
                        .filter(|r| r.ready)
                        .cloned()
                        .ok_or(BAD)
                })
                .collect::<Result<_>>()?;
            Arc::make_mut(map.get_mut(&(d as usize)).unwrap())
                .refs
                .insert(a, refs);
        } else {
            Arc::make_mut(map.get_mut(&(d as usize)).unwrap())
                .values
                .insert(a, (t, v));
        }
        Ok(())
    })())
}
#[no_mangle]
pub extern "C" fn cudnnBackendGetAttribute(
    d: Ptr,
    a: i32,
    t: i32,
    n: i64,
    count: *mut i64,
    p: Ptr,
) -> i32 {
    status((|| {
        let mut map = MAP.lock().unwrap();
        let src = map.get(&(d as usize)).ok_or(BAD)?.clone();
        check(src.ready && n >= 0 && (!count.is_null() || !p.is_null()))?;
        let len = if let Some(refs) = src.refs.get(&a) {
            check(t == 15)?;
            check(n == 0 || !p.is_null())?;
            let mut ids = Vec::new();
            for (i, r) in refs.iter().take(n as usize).enumerate() {
                let id = unsafe { p.cast::<usize>().add(i).read_unaligned() };
                let dst = map.get(&id).ok_or(BAD)?;
                check(dst.kind == r.kind && !dst.ready && !ids.contains(&id))?;
                ids.push(id);
            }
            for (id, r) in ids.into_iter().zip(refs) {
                map.insert(id, r.clone());
            }
            refs.len()
        } else {
            let (ty, v) = src.values.get(&a).ok_or(BAD)?;
            check(*ty == t)?;
            check(n == 0 || v.is_empty() || !p.is_null())?;
            for (i, x) in v.iter().take(n as usize).enumerate() {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        std::ptr::from_ref(x).cast(),
                        p.cast::<u8>().add(i * size(t)),
                        size(t),
                    )
                };
            }
            v.len()
        };
        if !count.is_null() {
            unsafe { *count = len as i64 };
        }
        Ok(())
    })())
}
#[no_mangle]
pub extern "C" fn cudnnBackendFinalize(d: Ptr) -> i32 {
    status((|| {
        let mut map = MAP.lock().unwrap();
        let dst = map.get_mut(&(d as usize)).ok_or(BAD)?;
        check(!dst.ready)?;
        Arc::make_mut(dst).finish()
    })())
}
#[no_mangle]
pub extern "C" fn cudnnBackendExecute(h: Ptr, plan: Ptr, pack: Ptr) -> i32 {
    status((|| {
        let stream = stream(h)?;
        let map = MAP.lock().unwrap();
        let p = map
            .get(&(plan as usize))
            .filter(|d| d.ready && d.kind == 5)
            .ok_or(BAD)?
            .plan
            .clone()
            .ok_or(BAD)?;
        let v = map
            .get(&(pack as usize))
            .filter(|d| d.ready && d.kind == 16)
            .ok_or(BAD)?
            .clone();
        drop(map);
        p.run(&v, stream)
    })())
}
