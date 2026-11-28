//! Events, timers and task priority.
//!
//! There is no timer interrupt driving any of this. Timers are looked at
//! whenever something could be waiting on one — every wait, every check,
//! every stall — which from the outside is indistinguishable: an event is
//! only ever observed by calling into the firmware, and the firmware looks
//! before it answers.

use crate::efi::*;
use crate::global::Global;
use alloc::boxed::Box;
use alloc::vec::Vec;
use beemu_uefi::guid::{self, Guid};
use core::ffi::c_void;

pub struct EventObj {
    magic: u64,
    kind: u32,
    tpl: usize,
    notify: Option<EventNotify>,
    context: *mut c_void,
    group: Option<Guid>,
    signaled: bool,
    /// A notification is owed and has not been delivered.
    queued: bool,
    /// Nanoseconds: when it fires next, and how often after that.
    deadline: Option<u64>,
    period: u64,
}

const EVENT_MAGIC: u64 = 0x746E_6576_6565_6265;

struct State {
    events: Vec<*mut EventObj>,
    tpl: usize,
    dispatching: bool,
}

static STATE: Global<State> = Global::new(State {
    events: Vec::new(),
    tpl: TPL_APPLICATION,
    dispatching: false,
});

fn st() -> &'static mut State {
    STATE.get()
}

pub fn valid(e: Event) -> bool {
    let e = e as *mut EventObj;
    // SAFETY: only dereferenced once it is known to be one of ours.
    !e.is_null() && st().events.contains(&e) && unsafe { (*e).magic == EVENT_MAGIC }
}

fn obj(e: Event) -> Option<&'static mut EventObj> {
    // SAFETY: checked to be one of ours.
    valid(e).then(|| unsafe { &mut *(e as *mut EventObj) })
}

/// Make an event from the firmware's side.
pub fn create(kind: u32, tpl: usize, notify: Option<EventNotify>, context: *mut c_void, group: Option<Guid>) -> Event {
    let e = Box::into_raw(Box::new(EventObj {
        magic: EVENT_MAGIC,
        kind,
        tpl,
        notify,
        context,
        group,
        signaled: false,
        queued: false,
        deadline: None,
        period: 0,
    }));
    st().events.push(e);
    e.cast()
}

/// Signal one event, or every event in its group.
pub fn signal(e: Event) {
    let Some(o) = obj(e) else {
        return;
    };
    match o.group {
        Some(g) => signal_group(&g),
        None => signal_one(o),
    }
}

fn signal_one(o: &mut EventObj) {
    if o.signaled {
        return;
    }
    o.signaled = true;
    if o.kind & EVT_NOTIFY_SIGNAL != 0 {
        o.queued = true;
    }
    dispatch();
}

pub fn signal_group(g: &Guid) {
    let members: Vec<*mut EventObj> = st()
        .events
        .iter()
        .copied()
        // SAFETY: events in the list are live.
        .filter(|&e| unsafe { (*e).group == Some(*g) })
        .collect();
    for e in members {
        // SAFETY: as above; a notify function may close another event, so
        // each is checked again before it is used.
        if valid(e.cast()) {
            signal_one(unsafe { &mut *e });
        }
    }
}

/// Deliver the notifications owed to events whose priority is above the
/// current one, highest first.
fn dispatch() {
    let s = st();
    if s.dispatching {
        return;
    }
    s.dispatching = true;
    loop {
        let now = st().tpl;
        let next = st()
            .events
            .iter()
            .copied()
            // SAFETY: events in the list are live.
            .filter(|&e| unsafe { (*e).queued && (*e).tpl > now })
            .max_by_key(|&e| unsafe { (*e).tpl });
        let Some(e) = next else {
            break;
        };
        // SAFETY: just found in the list.
        let (notify, context, tpl) = unsafe {
            (*e).queued = false;
            // A signal-type event is reset by delivering its notification.
            if (*e).kind & EVT_NOTIFY_SIGNAL != 0 {
                (*e).signaled = false;
            }
            ((*e).notify, (*e).context, (*e).tpl)
        };
        if let Some(f) = notify {
            let old = st().tpl;
            st().tpl = tpl;
            // SAFETY: the notify function the event was created with.
            unsafe { f(e.cast(), context) };
            st().tpl = old;
        }
    }
    st().dispatching = false;
}

/// Fire the timers whose time has come.
pub fn poll() {
    let now = crate::time::now_ns();
    let due: Vec<*mut EventObj> = st()
        .events
        .iter()
        .copied()
        // SAFETY: events in the list are live.
        .filter(|&e| unsafe { (*e).deadline.is_some_and(|d| d <= now) })
        .collect();
    for e in due {
        if !valid(e.cast()) {
            continue;
        }
        // SAFETY: checked just now.
        let o = unsafe { &mut *e };
        o.deadline = (o.period > 0).then(|| now + o.period);
        signal_one(o);
    }
}

/// The notify functions and contexts of every event in the address-change
/// group, for the runtime side to keep once boot services memory is gone.
pub fn virtual_address_notifications() -> Vec<(usize, usize)> {
    st().events
        .iter()
        // SAFETY: events in the list are live.
        .filter_map(|&e| unsafe {
            let o = &*e;
            (o.group == Some(guid::EVENT_GROUP_VIRTUAL_ADDRESS_CHANGE))
                .then_some(())
                .and(o.notify)
                .map(|f| (f as usize, o.context as usize))
        })
        .collect()
}

// --- the services ----------------------------------------------------------------------

pub unsafe extern "efiapi" fn raise_tpl(new: usize) -> usize {
    let old = st().tpl;
    if new > old {
        st().tpl = new;
    }
    old
}

pub unsafe extern "efiapi" fn restore_tpl(old: usize) {
    st().tpl = old;
    dispatch();
}

pub unsafe extern "efiapi" fn create_event(
    kind: u32,
    tpl: usize,
    notify: Option<EventNotify>,
    context: *mut c_void,
    out: *mut Event,
) -> Status {
    create_event_ex(kind, tpl, notify, context, core::ptr::null(), out)
}

pub unsafe extern "efiapi" fn create_event_ex(
    mut kind: u32,
    tpl: usize,
    notify: Option<EventNotify>,
    context: *const c_void,
    group: *const Guid,
    out: *mut Event,
) -> Status {
    if out.is_null() {
        return INVALID_PARAMETER;
    }
    // The two old event kinds that stand for groups are the groups.
    let mut group = (!group.is_null()).then(|| *group);
    if kind == EVT_SIGNAL_EXIT_BOOT_SERVICES {
        group = Some(guid::EVENT_GROUP_EXIT_BOOT_SERVICES);
        kind = EVT_NOTIFY_SIGNAL;
    } else if kind == EVT_SIGNAL_VIRTUAL_ADDRESS_CHANGE {
        group = Some(guid::EVENT_GROUP_VIRTUAL_ADDRESS_CHANGE);
        kind = EVT_NOTIFY_SIGNAL | EVT_RUNTIME;
    }
    let notifies = kind & (EVT_NOTIFY_SIGNAL | EVT_NOTIFY_WAIT) != 0;
    if kind & EVT_NOTIFY_SIGNAL != 0 && kind & EVT_NOTIFY_WAIT != 0 {
        return INVALID_PARAMETER;
    }
    if notifies && (notify.is_none() || !(TPL_APPLICATION + 1..=TPL_HIGH_LEVEL).contains(&tpl)) {
        return INVALID_PARAMETER;
    }
    *out = create(kind, tpl, notify, context as *mut c_void, group);
    SUCCESS
}

pub unsafe extern "efiapi" fn set_timer(e: Event, kind: u32, trigger: u64) -> Status {
    let Some(o) = obj(e) else {
        return INVALID_PARAMETER;
    };
    if o.kind & EVT_TIMER == 0 {
        return INVALID_PARAMETER;
    }
    // A hundred nanoseconds a unit.
    let ns = trigger.saturating_mul(100);
    let now = crate::time::now_ns();
    match kind {
        TIMER_CANCEL => {
            o.deadline = None;
            o.period = 0;
        }
        TIMER_RELATIVE => {
            o.deadline = Some(now + ns);
            o.period = 0;
        }
        TIMER_PERIODIC => {
            // A period of zero means every tick of the platform's timer.
            let p = if ns == 0 { 10_000_000 } else { ns };
            o.deadline = Some(now + p);
            o.period = p;
        }
        _ => return INVALID_PARAMETER,
    }
    SUCCESS
}

pub unsafe extern "efiapi" fn signal_event(e: Event) -> Status {
    if !valid(e) {
        return INVALID_PARAMETER;
    }
    signal(e);
    SUCCESS
}

pub unsafe extern "efiapi" fn close_event(e: Event) -> Status {
    if !valid(e) {
        return INVALID_PARAMETER;
    }
    let p = e as *mut EventObj;
    st().events.retain(|&x| x != p);
    (*p).magic = 0;
    drop(Box::from_raw(p));
    SUCCESS
}

/// Whether an event is signaled, clearing it if so. A wait-type event that is
/// not yet signaled has its notification run first: that is how it finds out.
fn test(o: &mut EventObj) -> bool {
    if !o.signaled && o.kind & EVT_NOTIFY_WAIT != 0 {
        if let Some(f) = o.notify {
            let old = st().tpl;
            st().tpl = o.tpl;
            // SAFETY: the event's own notify function.
            unsafe { f(o as *mut EventObj as Event, o.context) };
            st().tpl = old;
        }
    }
    let was = o.signaled;
    o.signaled = false;
    was
}

pub unsafe extern "efiapi" fn check_event(e: Event) -> Status {
    let Some(o) = obj(e) else {
        return INVALID_PARAMETER;
    };
    if o.kind & EVT_NOTIFY_SIGNAL != 0 {
        return INVALID_PARAMETER;
    }
    poll();
    if test(o) {
        SUCCESS
    } else {
        NOT_READY
    }
}

pub unsafe extern "efiapi" fn wait_for_event(n: usize, events: *const Event, index: *mut usize) -> Status {
    if n == 0 || events.is_null() || index.is_null() {
        return INVALID_PARAMETER;
    }
    if st().tpl != TPL_APPLICATION {
        return UNSUPPORTED;
    }
    loop {
        poll();
        for i in 0..n {
            let e = *events.add(i);
            let Some(o) = obj(e) else {
                *index = i;
                return INVALID_PARAMETER;
            };
            if o.kind & EVT_NOTIFY_SIGNAL != 0 {
                *index = i;
                return INVALID_PARAMETER;
            }
            if test(o) {
                *index = i;
                return SUCCESS;
            }
        }
        crate::time::doze();
    }
}
