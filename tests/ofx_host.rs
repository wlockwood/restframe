//! Drives the OpenFX plugin through its real entry point, the way an editor
//! would, with a small stand-in for the host.
//!
//! Every test asks the same question: after something changed, does an instance
//! that has already rendered produce what a new one would?
//!
//! x86-64 only. The host's parameter getters are C variadics, which Rust can
//! call but not define, and only here do fixed arguments land in the same place.
#![cfg(target_arch = "x86_64")]

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashMap};
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::ptr::null_mut;
use std::sync::Mutex;

use restframe::instance::Instance;
use restframe::ofx::suites::*;
use restframe::ofx::types::*;

type Handle = *mut c_void;
const LEN: i32 = 11;
const W: i32 = 192;
const H: i32 = 128;

// ---------------------------------------------------------------------------
// Property sets
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
enum Value {
    Int(i32),
    Double(f64),
    Text(CString),
    Pointer(Handle),
}

#[derive(Default)]
struct Bag(RefCell<HashMap<String, Vec<Value>>>);

impl Bag {
    fn put(&self, name: &str, values: impl IntoIterator<Item = Value>) {
        self.0.borrow_mut().insert(name.into(), values.into_iter().collect());
    }
    fn at(&self, name: &str, i: usize) -> Option<Value> {
        self.0.borrow().get(name)?.get(i).cloned()
    }
    fn handle(&self) -> Handle {
        self as *const Bag as Handle
    }
}

unsafe fn text(p: *const c_char) -> String {
    CStr::from_ptr(p).to_str().unwrap().into()
}

unsafe fn set(bag: Handle, name: *const c_char, i: c_int, v: Value) -> OfxStatus {
    let mut map = (*(bag as *const Bag)).0.borrow_mut();
    let list = map.entry(text(name)).or_default();
    list.resize(list.len().max(i as usize + 1), Value::Int(0));
    list[i as usize] = v;
    OFX_STAT_OK
}

unsafe fn get<T>(bag: Handle, name: *const c_char, i: c_int, out: *mut T, pick: fn(&Value) -> Option<T>) -> OfxStatus {
    match (*(bag as *const Bag)).0.borrow().get(&text(name)).and_then(|l| l.get(i as usize)).and_then(pick) {
        Some(v) => {
            *out = v;
            OFX_STAT_OK
        }
        None => OFX_STAT_ERR_UNKNOWN,
    }
}

fn int(v: &Value) -> Option<c_int> {
    if let Value::Int(v) = v { Some(*v) } else { None }
}
fn double(v: &Value) -> Option<f64> {
    if let Value::Double(v) = v { Some(*v) } else { None }
}

unsafe extern "C" fn set_pointer(b: Handle, n: *const c_char, i: c_int, v: Handle) -> OfxStatus {
    set(b, n, i, Value::Pointer(v))
}
unsafe extern "C" fn set_string(b: Handle, n: *const c_char, i: c_int, v: *const c_char) -> OfxStatus {
    set(b, n, i, Value::Text(CStr::from_ptr(v).into()))
}
unsafe extern "C" fn set_double(b: Handle, n: *const c_char, i: c_int, v: f64) -> OfxStatus {
    set(b, n, i, Value::Double(v))
}
unsafe extern "C" fn set_int(b: Handle, n: *const c_char, i: c_int, v: c_int) -> OfxStatus {
    set(b, n, i, Value::Int(v))
}
unsafe extern "C" fn set_doubles(b: Handle, n: *const c_char, count: c_int, v: *const f64) -> OfxStatus {
    (0..count).map(|i| set(b, n, i, Value::Double(*v.add(i as usize)))).max().unwrap_or(OFX_STAT_OK)
}
unsafe extern "C" fn get_pointer(b: Handle, n: *const c_char, i: c_int, out: *mut Handle) -> OfxStatus {
    get(b, n, i, out, |v| if let Value::Pointer(p) = v { Some(*p) } else { None })
}
unsafe extern "C" fn get_string(b: Handle, n: *const c_char, i: c_int, out: *mut *mut c_char) -> OfxStatus {
    get(b, n, i, out, |v| if let Value::Text(t) = v { Some(t.as_ptr() as *mut c_char) } else { None })
}
unsafe extern "C" fn get_double(b: Handle, n: *const c_char, i: c_int, out: *mut f64) -> OfxStatus {
    get(b, n, i, out, double)
}
unsafe extern "C" fn get_int(b: Handle, n: *const c_char, i: c_int, out: *mut c_int) -> OfxStatus {
    get(b, n, i, out, int)
}
unsafe extern "C" fn get_doubles(b: Handle, n: *const c_char, count: c_int, out: *mut f64) -> OfxStatus {
    (0..count).map(|i| get(b, n, i, out.add(i as usize), double)).max().unwrap_or(OFX_STAT_OK)
}
unsafe extern "C" fn get_ints(b: Handle, n: *const c_char, count: c_int, out: *mut c_int) -> OfxStatus {
    (0..count).map(|i| get(b, n, i, out.add(i as usize), int)).max().unwrap_or(OFX_STAT_OK)
}

// ---------------------------------------------------------------------------
// The effect, its clips and its parameters
// ---------------------------------------------------------------------------

struct ParamSlot {
    kind: String,
    describe: Bag,
    value: Cell<f64>,
}

/// One effect on one clip. Its address is the handle for the effect, for its
/// parameter set and, plus one or two bytes, for its clips.
struct Effect {
    props: Bag,
    clips: [Bag; 2],
    params: RefCell<HashMap<String, Box<ParamSlot>>>,
    /// Which footage is connected, and at what fraction of its size.
    scene: Cell<u32>,
    shrink: Cell<i32>,
    output: RefCell<Vec<u8>>,
    /// How often `abort` answers "keep going" first. Negative: always.
    patience: Cell<i32>,
    reads: RefCell<Vec<i32>>,
    open: Cell<i32>,
}

unsafe fn effect<'a>(h: Handle) -> &'a Effect {
    &*((h as usize & !7) as *const Effect)
}

/// A textured wall that slides past, a little brighter every frame, with an
/// object crossing in front of it.
fn pixel(scene: u32, n: i32, x: f64, y: f64) -> [u8; 4] {
    let (u, v) = (x + 3.0 * n as f64 + 1000.0 * scene as f64, y + 0.5 * n as f64);
    let wave = |a: f64, b: f64, p: f64| (u * a + v * b + p).sin();
    let base = 0.45 + 0.13 * wave(0.21, 0.05, 0.0) + 0.12 * wave(-0.07, 0.19, 1.0) + 0.1 * wave(0.043, -0.031, 2.0);
    let object = (x - 10.0 * n as f64).abs() < 14.0 && (y - 20.0).abs() < 14.0;
    let light = if object { 0.95 } else { base * (1.0 + 0.012 * n as f64) };
    let byte = |v: f64| (v.clamp(0.0, 1.0) * 255.0) as u8;
    [byte(light), byte(light * 0.9), byte(light * 0.8 + 0.05), 255]
}

/// Painted once and then copied, because the tests read the same few over and over.
fn frame(scene: u32, n: i32, shrink: i32) -> Vec<u8> {
    static PAINTED: Mutex<BTreeMap<(u32, i32, i32), Vec<u8>>> = Mutex::new(BTreeMap::new());
    let at = |i: i32| (i as f64 + 0.5) * shrink as f64;
    let paint = || (0..H / shrink).flat_map(|y| (0..W / shrink).flat_map(move |x| pixel(scene, n, at(x), at(y)))).collect();
    PAINTED.lock().unwrap().entry((scene, n, shrink)).or_insert_with(paint).clone()
}

unsafe fn image(w: i32, h: i32, data: Handle) -> Handle {
    let bag = Box::<Bag>::default();
    let rect = || [0, 0, w, h].map(Value::Int);
    bag.put("OfxImagePropBounds", rect());
    bag.put("OfxImagePropRegionOfDefinition", rect());
    bag.put("OfxImagePropRowBytes", [Value::Int(w * 4)]);
    bag.put("OfxImagePropPixelAspectRatio", [Value::Double(1.0)]);
    bag.put("OfxImagePropData", [Value::Pointer(data)]);
    bag.put("OfxImageEffectPropPixelDepth", [Value::Text(c"OfxBitDepthByte".into())]);
    bag.put("OfxImageEffectPropComponents", [Value::Text(c"OfxImageComponentRGBA".into())]);
    Box::into_raw(bag) as Handle
}

unsafe extern "C" fn effect_props(e: Handle, out: *mut Handle) -> OfxStatus {
    *out = effect(e).props.handle();
    OFX_STAT_OK
}
unsafe extern "C" fn effect_params(e: Handle, out: *mut Handle) -> OfxStatus {
    *out = e;
    OFX_STAT_OK
}
unsafe extern "C" fn clip_define(e: Handle, name: *const c_char, out: *mut Handle) -> OfxStatus {
    *out = effect(e).clips[usize::from(text(name) == "Output")].handle();
    OFX_STAT_OK
}
unsafe extern "C" fn clip_handle(e: Handle, name: *const c_char, out: *mut Handle, _: *mut Handle) -> OfxStatus {
    *out = (e as usize + 1 + usize::from(text(name) == "Output")) as Handle;
    OFX_STAT_OK
}
unsafe extern "C" fn clip_props(c: Handle, out: *mut Handle) -> OfxStatus {
    *out = effect(c).clips[(c as usize & 7) - 1].handle();
    OFX_STAT_OK
}
unsafe extern "C" fn clip_image(c: Handle, time: f64, _: *const OfxRectD, out: *mut Handle) -> OfxStatus {
    let e = effect(c);
    let k = e.shrink.get();
    let (w, h, n) = (W / k, H / k, time as i32);
    if c as usize & 7 == 2 {
        *out = image(w, h, e.output.borrow_mut().as_mut_ptr() as Handle);
        e.open.set(e.open.get() + 1);
        return OFX_STAT_OK;
    }
    e.reads.borrow_mut().push(n);
    // A host that wants the render to stop may well hand out no more frames.
    if !(0..LEN).contains(&n) || e.patience.get() == 0 {
        return OFX_STAT_FAILED;
    }
    let data = frame(e.scene.get(), n, k);
    *out = image(w, h, Box::leak(data.into_boxed_slice()).as_mut_ptr() as Handle);
    e.open.set(e.open.get() + 1);
    OPEN.with(|o| o.borrow_mut().insert(*out as usize, (w * h * 4) as usize));
    OFX_STAT_OK
}

thread_local! {
    /// Bytes behind each source image that has been handed out.
    static OPEN: RefCell<HashMap<usize, usize>> = RefCell::default();
    static CURRENT: Cell<usize> = const { Cell::new(0) };
}

unsafe extern "C" fn release_image(i: Handle) -> OfxStatus {
    let bag = Box::from_raw(i as *mut Bag);
    if let Some(len) = OPEN.with(|o| o.borrow_mut().remove(&(i as usize))) {
        let Some(Value::Pointer(p)) = bag.at("OfxImagePropData", 0) else { panic!("no pixels") };
        drop(Vec::from_raw_parts(p as *mut u8, len, len));
    }
    let e = &*(CURRENT.get() as *const Effect);
    e.open.set(e.open.get() - 1);
    OFX_STAT_OK
}
unsafe extern "C" fn clip_rod(c: Handle, _: f64, out: *mut OfxRectD) -> OfxStatus {
    let k = effect(c).shrink.get();
    *out = OfxRectD { x1: 0.0, y1: 0.0, x2: (W / k) as f64, y2: (H / k) as f64 };
    OFX_STAT_OK
}
unsafe extern "C" fn abort(e: Handle) -> c_int {
    let left = effect(e).patience.get();
    effect(e).patience.set(if left > 0 { left - 1 } else { left });
    c_int::from(left == 0)
}

unsafe extern "C" fn param_define(e: Handle, kind: *const c_char, name: *const c_char, out: *mut Handle) -> OfxStatus {
    let slot = Box::new(ParamSlot { kind: text(kind), describe: Bag::default(), value: Cell::new(0.0) });
    *out = slot.describe.handle();
    effect(e).params.borrow_mut().insert(text(name), slot);
    OFX_STAT_OK
}
unsafe extern "C" fn param_handle(e: Handle, name: *const c_char, out: *mut Handle, _: *mut Handle) -> OfxStatus {
    match effect(e).params.borrow().get(&text(name)) {
        Some(slot) => {
            *out = &**slot as *const ParamSlot as Handle;
            OFX_STAT_OK
        }
        None => OFX_STAT_ERR_UNKNOWN,
    }
}
unsafe extern "C" fn param_value(p: Handle, _: f64, out: Handle) -> OfxStatus {
    let slot = &*(p as *const ParamSlot);
    if slot.kind == "OfxParamTypeDouble" {
        *(out as *mut f64) = slot.value.get();
    } else {
        *(out as *mut c_int) = slot.value.get() as c_int;
    }
    OFX_STAT_OK
}

unsafe extern "C" fn unused() -> OfxStatus {
    panic!("the plugin called something this host does not have")
}

/// `unused` under whatever signature the suite wants.
macro_rules! unused {
    () => {
        std::mem::transmute::<unsafe extern "C" fn() -> OfxStatus, _>(unused)
    };
}

#[allow(clippy::missing_transmute_annotations)]
unsafe extern "C" fn fetch(_: Handle, name: *const c_char, _: c_int) -> *const c_void {
    unsafe fn keep<T>(t: T) -> *const c_void {
        Box::leak(Box::new(t)) as *const T as *const c_void
    }
    match text(name).as_str() {
        "OfxPropertySuite" => keep(OfxPropertySuiteV1 {
            propSetPointer: set_pointer,
            propSetString: set_string,
            propSetDouble: set_double,
            propSetInt: set_int,
            propSetPointerN: unused!(),
            propSetStringN: unused!(),
            propSetDoubleN: set_doubles,
            propSetIntN: unused!(),
            propGetPointer: get_pointer,
            propGetString: get_string,
            propGetDouble: get_double,
            propGetInt: get_int,
            propGetPointerN: unused!(),
            propGetStringN: unused!(),
            propGetDoubleN: get_doubles,
            propGetIntN: get_ints,
            propReset: unused!(),
            propGetDimension: unused!(),
        }),
        "OfxImageEffectSuite" => keep(OfxImageEffectSuiteV1 {
            getPropertySet: effect_props,
            getParamSet: effect_params,
            clipDefine: clip_define,
            clipGetHandle: clip_handle,
            clipGetPropertySet: clip_props,
            clipGetImage: clip_image,
            clipReleaseImage: release_image,
            clipGetRegionOfDefinition: clip_rod,
            abort,
            imageMemoryAlloc: unused!(),
            imageMemoryFree: unused!(),
            imageMemoryLock: unused!(),
            imageMemoryUnlock: unused!(),
        }),
        "OfxParameterSuite" => keep(OfxParameterSuiteV1 {
            paramDefine: param_define,
            paramGetHandle: param_handle,
            paramSetGetPropertySet: unused!(),
            paramGetPropertySet: unused!(),
            paramGetValue: unused!(),
            paramGetValueAtTime: std::mem::transmute::<
                unsafe extern "C" fn(Handle, f64, Handle) -> OfxStatus,
                unsafe extern "C" fn(Handle, f64, ...) -> OfxStatus,
            >(param_value),
            paramGetDerivative: unused!(),
            paramGetIntegral: unused!(),
            paramSetValue: unused!(),
            paramSetValueAtTime: unused!(),
            paramGetNumKeys: unused!(),
            paramGetKeyTime: unused!(),
            paramGetKeyIndex: unused!(),
            paramDeleteKey: unused!(),
            paramDeleteAllKeys: unused!(),
            paramCopy: unused!(),
            paramEditBegin: unused!(),
            paramEditEnd: unused!(),
        }),
        _ => std::ptr::null(),
    }
}

// ---------------------------------------------------------------------------
// Driving it
// ---------------------------------------------------------------------------

impl Effect {
    /// Load, describe and create, with the plugin's own defaults, tilted enough
    /// to uncover the corners.
    fn new() -> Box<Effect> {
        let e = Box::new(Effect {
            props: Bag::default(),
            clips: Default::default(),
            params: RefCell::default(),
            scene: Cell::new(0),
            shrink: Cell::new(1),
            output: RefCell::new(vec![0; (W * H * 4) as usize]),
            patience: Cell::new(-1),
            reads: RefCell::default(),
            open: Cell::new(0),
        });
        static HOST: std::sync::Once = std::sync::Once::new();
        HOST.call_once(|| {
            let host = Box::leak(Box::new(OfxHost { host: null_mut(), fetch_suite: Some(fetch) }));
            unsafe { restframe::OfxSetHost(host) };
        });
        let context = Bag::default();
        context.put("OfxImageEffectPropContext", [Value::Text(c"OfxImageEffectContextFilter".into())]);
        assert_eq!(e.act("OfxActionLoad", &Bag::default(), &Bag::default()), OFX_STAT_OK);
        assert_eq!(e.act("OfxActionDescribe", &Bag::default(), &Bag::default()), OFX_STAT_OK);
        assert_eq!(e.act("OfxImageEffectActionDescribeInContext", &context, &Bag::default()), OFX_STAT_OK);
        for slot in e.params.borrow().values() {
            slot.value.set(match slot.describe.at("OfxParamPropDefault", 0) {
                Some(Value::Double(v)) => v,
                Some(Value::Int(v)) => v as f64,
                _ => 0.0,
            });
        }
        // The names below are the ones in ofxImageEffect.h.
        e.clips[0].put("OfxImageClipPropConnected", [Value::Int(1)]);
        e.clips[0].put("OfxImageEffectPropFrameRange", [0.0, (LEN - 1) as f64].map(Value::Double));
        assert_eq!(e.act("OfxActionCreateInstance", &Bag::default(), &Bag::default()), OFX_STAT_OK);
        e.with(&[("rotation", 9.0), ("temporalWindow", 2.0), ("trackModel", 0.0)])
    }

    fn with(self: Box<Self>, params: &[(&str, f64)]) -> Box<Effect> {
        self.tune(params);
        self
    }

    fn tune(&self, params: &[(&str, f64)]) {
        for (name, value) in params {
            self.params.borrow()[*name].value.set(*value);
        }
    }

    fn act(&self, action: &str, input: &Bag, output: &Bag) -> OfxStatus {
        CURRENT.set(self as *const Effect as usize);
        let action = CString::new(action).unwrap();
        let handle = self as *const Effect as *const c_void;
        unsafe { restframe::plugin::main_entry(action.as_ptr(), handle, input.handle(), output.handle()) }
    }

    fn try_render(&self, time: i32) -> OfxStatus {
        let k = self.shrink.get();
        let input = Bag::default();
        input.put("OfxPropTime", [Value::Double(time as f64)]);
        input.put("OfxImageEffectPropRenderWindow", [0, 0, W / k, H / k].map(Value::Int));
        input.put("OfxImageEffectPropRenderScale", [1.0 / k as f64; 2].map(Value::Double));
        self.output.borrow_mut().fill(77);
        let status = self.act("OfxImageEffectActionRender", &input, &Bag::default());
        assert_eq!(self.open.get(), 0, "an image was not given back");
        status
    }

    fn render(&self, time: i32) -> Vec<u8> {
        assert_eq!(self.try_render(time), OFX_STAT_OK);
        let k = self.shrink.get();
        self.output.borrow()[..(W / k * (H / k) * 4) as usize].to_vec()
    }

    fn instance(&self) -> &Instance {
        let Some(Value::Pointer(instance)) = self.props.at("OfxPropInstanceData", 0) else { panic!("no instance") };
        unsafe { &*(instance as *const Instance) }
    }

    fn changed(&self, kind: &CStr, name: &CStr, reason: &CStr) {
        let input = Bag::default();
        input.put("OfxPropType", [Value::Text(kind.into())]);
        input.put("OfxPropName", [Value::Text(name.into())]);
        input.put("OfxPropChangeReason", [Value::Text(reason.into())]);
        self.act("OfxActionInstanceChanged", &input, &Bag::default());
    }
}

impl Drop for Effect {
    fn drop(&mut self) {
        self.act("OfxActionDestroyInstance", &Bag::default(), &Bag::default());
    }
}

/// How many bytes differ, so that a failure is readable.
fn differing(a: &[u8], b: &[u8]) -> usize {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).filter(|(a, b)| a != b).count()
}

#[test]
fn a_stopped_render_leaves_nothing_behind() {
    let want = Effect::new().render(5);
    let mut stopped = 0;
    for patience in [0, 1, 2, 4, 7, 11, 16, 22, 29, 37] {
        let e = Effect::new();
        e.patience.set(patience);
        stopped += usize::from(e.try_render(5) != OFX_STAT_OK);
        e.patience.set(-1);
        assert_eq!(differing(&e.render(5), &want), 0, "stopped after {patience} checks");
    }
    assert!(stopped > 3, "only {stopped} renders were stopped");
}

#[test]
fn switching_between_full_size_and_a_proxy_starts_over() {
    let fresh = |shrink| {
        let e = Effect::new();
        e.shrink.set(shrink);
        e.render(5)
    };
    let (full, half) = (fresh(1), fresh(2));
    let e = Effect::new();
    for (shrink, want) in [(1, &full), (2, &half), (1, &full)] {
        e.shrink.set(shrink);
        assert_eq!(differing(&e.render(5), want), 0, "at 1/{shrink} of full size");
    }
}

#[test]
fn every_setting_reaches_the_panorama() {
    for change in [
        ("ghostThreshold", 0.01),
        ("featherWidth", 40.0),
        ("matchExposure", 0.0),
        ("panoramaFirstWriter", 0.35),
        ("panoramaSpan", 3.0),
        ("trackModel", 1.0),
        ("borderSource", 0.5),
        ("fallbackFill", 0.0),
    ] {
        let e = Effect::new();
        let before = e.render(5);
        e.tune(&[change]);
        let after = e.render(5);
        assert_eq!(differing(&after, &Effect::new().with(&[change]).render(5)), 0, "{change:?}");
        if ["ghostThreshold", "featherWidth", "matchExposure"].contains(&change.0) {
            assert!(differing(&after, &before) > 0, "{change:?} changed nothing, so this proves nothing");
        }
    }
}

#[test]
fn new_footage_replaces_the_old() {
    let fresh = Effect::new();
    fresh.scene.set(1);
    let want = fresh.render(5);
    for purge in [false, true] {
        let e = Effect::new();
        e.render(5);
        e.scene.set(1);
        if purge {
            assert!(e.instance().cache.lock().unwrap().panorama.is_valid());
            e.act("OfxActionPurgeCaches", &Bag::default(), &Bag::default());
            assert!(!e.instance().cache.lock().unwrap().panorama.is_valid(), "the memory is still in use");
        } else {
            e.changed(c"OfxTypeClip", c"Source", c"OfxChangeUserEdited");
        }
        assert_eq!(differing(&e.render(5), &want), 0, "purge: {purge}");
    }
}

#[test]
fn moving_the_playhead_keeps_the_work() {
    let e = Effect::new().with(&[("borderSource", 1.0)]);
    e.render(5);
    e.changed(c"OfxTypeClip", c"Source", c"OfxChangeTime");
    e.changed(c"OfxTypeParameter", c"rotation", c"OfxChangeUserEdited");
    e.reads.borrow_mut().clear();
    e.render(6);
    assert_eq!(*e.reads.borrow(), [6], "the panorama was built again");
}

#[test]
fn the_host_is_told_and_asked_in_its_own_words() {
    let e = Effect::new();
    let answer = Bag::default();
    e.act("OfxImageEffectActionGetClipPreferences", &Bag::default(), &answer);
    assert_eq!(answer.at("OfxImageEffectFrameVarying", 0), Some(Value::Int(1)));
    assert_eq!(e.props.at("OfxImageEffectPropMultipleClipDepths", 0), Some(Value::Int(0)));
    e.render(LEN - 2);
    let outside: Vec<i32> = e.reads.borrow().iter().copied().filter(|n| !(0..LEN).contains(n)).collect();
    // The search tries its few neighbours. The panorama must know better.
    assert!(outside.iter().all(|n| *n < LEN + 3), "asked for frames {outside:?} of {LEN}");
    let page = e.params.borrow()["pageMain"].describe.0.borrow()["OfxParamPropPageChild"].clone();
    for (name, slot) in e.params.borrow().iter() {
        if !["OfxParamTypeGroup", "OfxParamTypePage"].contains(&slot.kind.as_str()) {
            assert!(page.contains(&Value::Text(CString::new(name.as_str()).unwrap())), "{name} is on no page");
        }
    }
}

/// `Auto` ranks the models by how well they line frames up. The camera's own
/// movement must not count against them.
#[test]
fn auto_judges_the_fit_and_not_the_movement() {
    let e = Effect::new().with(&[("trackModel", 4.0), ("borderSource", 0.0), ("panoramaSpan", 0.0)]);
    e.render(5);
    let ranking = e.instance().cache.lock().unwrap().auto_track.ranking();
    assert!(!ranking.is_empty());
    for (model, mean, worst, _) in ranking {
        // Judged on the movement, every one of them scores 0.07 or more.
        assert!(worst < 0.04, "{model:?}: {mean} on average, {worst} at worst");
    }
}
