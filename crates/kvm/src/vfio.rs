//! VFIO: a real PCI device, handed to the guest.
//!
//! The kernel's VFIO driver owns the device and lets this process do three
//! things with it: read and write its regions (configuration space, BARs,
//! ROM), map those regions into memory, and have its interrupts arrive on
//! eventfds. The IOMMU behind it lets the device reach guest memory directly
//! — it is told guest-physical addresses, and the IOMMU translates them —
//! which is why every byte of guest RAM is mapped into it up front.
//!
//! The numbers and layouts are the kernel's, from `include/uapi/linux/vfio.h`.

use std::fs::{File, OpenOptions};
use std::io;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::os::unix::fs::FileExt;

/// VFIO's ioctl type byte. Every request is a bare `_IO`: the structures say
/// their own size in their first field instead.
const VFIO_TYPE: u64 = b';' as u64;
const fn vfio_io(nr: u64) -> u64 {
    (VFIO_TYPE << 8) | nr
}
const VFIO_GET_API_VERSION: u64 = vfio_io(100);
const VFIO_CHECK_EXTENSION: u64 = vfio_io(101);
const VFIO_SET_IOMMU: u64 = vfio_io(102);
const VFIO_GROUP_GET_STATUS: u64 = vfio_io(103);
const VFIO_GROUP_SET_CONTAINER: u64 = vfio_io(104);
const VFIO_GROUP_GET_DEVICE_FD: u64 = vfio_io(106);
const VFIO_DEVICE_GET_INFO: u64 = vfio_io(107);
const VFIO_DEVICE_GET_REGION_INFO: u64 = vfio_io(108);
const VFIO_DEVICE_GET_IRQ_INFO: u64 = vfio_io(109);
const VFIO_DEVICE_SET_IRQS: u64 = vfio_io(110);
const VFIO_DEVICE_RESET: u64 = vfio_io(111);
// A device request; the container's VFIO_IOMMU_MAP_DMA shares the number.
const VFIO_DEVICE_PCI_HOT_RESET: u64 = vfio_io(113);

/// `struct vfio_pci_hot_reset` with room for one group descriptor.
#[repr(C)]
struct HotReset {
    argsz: u32,
    flags: u32,
    count: u32,
    group_fds: [i32; 1],
}
const VFIO_IOMMU_MAP_DMA: u64 = vfio_io(113);

const VFIO_API_VERSION: i32 = 0;
const VFIO_TYPE1V2_IOMMU: u64 = 3;
const VFIO_GROUP_FLAGS_VIABLE: u32 = 1;

/// Region indices of a PCI device.
pub const REGION_BAR0: u32 = 0;
pub const REGION_ROM: u32 = 6;
pub const REGION_CONFIG: u32 = 7;
/// Interrupt indices of a PCI device.
pub const IRQ_INTX: u32 = 0;
pub const IRQ_MSI: u32 = 1;

const REGION_FLAG_READ: u32 = 1;
const REGION_FLAG_MMAP: u32 = 4;

const IRQ_SET_DATA_NONE: u32 = 1;
const IRQ_SET_DATA_EVENTFD: u32 = 1 << 2;
const IRQ_SET_ACTION_UNMASK: u32 = 1 << 4;
const IRQ_SET_ACTION_TRIGGER: u32 = 1 << 5;

const DMA_MAP_READ: u32 = 1;
const DMA_MAP_WRITE: u32 = 2;

#[repr(C)]
#[derive(Default)]
struct GroupStatus {
    argsz: u32,
    flags: u32,
}

#[repr(C)]
#[derive(Default)]
struct DeviceInfo {
    argsz: u32,
    flags: u32,
    num_regions: u32,
    num_irqs: u32,
    cap_offset: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct RegionInfo {
    argsz: u32,
    pub flags: u32,
    pub index: u32,
    cap_offset: u32,
    pub size: u64,
    /// Where the region starts in the device file.
    pub offset: u64,
}

impl RegionInfo {
    pub fn readable(&self) -> bool {
        self.flags & REGION_FLAG_READ != 0
    }
    pub fn mappable(&self) -> bool {
        self.flags & REGION_FLAG_MMAP != 0
    }
}

#[repr(C)]
#[derive(Default)]
struct IrqInfo {
    argsz: u32,
    flags: u32,
    index: u32,
    count: u32,
}

#[repr(C)]
struct IrqSet<const N: usize> {
    argsz: u32,
    flags: u32,
    index: u32,
    start: u32,
    count: u32,
    data: [i32; N],
}

#[repr(C)]
struct DmaMap {
    argsz: u32,
    flags: u32,
    vaddr: u64,
    iova: u64,
    size: u64,
}

const _: () = assert!(std::mem::size_of::<DeviceInfo>() == 24);
const _: () = assert!(std::mem::size_of::<RegionInfo>() == 32);
const _: () = assert!(std::mem::size_of::<IrqInfo>() == 16);
const _: () = assert!(std::mem::size_of::<IrqSet<1>>() == 24);
const _: () = assert!(std::mem::size_of::<DmaMap>() == 32);

fn ioctl<T>(fd: RawFd, req: u64, arg: *mut T) -> io::Result<i32> {
    // SAFETY: every caller passes a request whose argument is the structure
    // `arg` points to, sized as its first field says.
    let r = unsafe { libc::ioctl(fd, req as _, arg) };
    if r < 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(r)
    }
}

fn ioctl_val(fd: RawFd, req: u64, arg: u64) -> io::Result<i32> {
    // SAFETY: requests taking their argument by value.
    let r = unsafe { libc::ioctl(fd, req as _, arg) };
    if r < 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(r)
    }
}

/// A new eventfd: how VFIO says an interrupt happened, and how KVM is told to
/// deliver one.
pub fn eventfd() -> io::Result<OwnedFd> {
    // SAFETY: eventfd has no pointer arguments.
    let fd = unsafe { libc::eventfd(0, libc::EFD_CLOEXEC | libc::EFD_NONBLOCK) };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: a fresh descriptor, ours alone.
    Ok(unsafe { OwnedFd::from_raw_fd(fd) })
}

/// A device in the hands of VFIO, with the guest's memory mapped for it.
pub struct Device {
    /// Kept open for as long as the device is: closing the container or the
    /// group takes the device away.
    _container: File,
    _group: File,
    fd: File,
    regions: Vec<RegionInfo>,
}

impl Device {
    /// Let the device reach `size` bytes of this process's memory at bus
    /// address `iova`, besides the guest's RAM: memory the guest does not
    /// know of, for the device to be told to write into from outside it.
    ///
    /// # Safety
    /// `vaddr..vaddr + size` must stay mapped for as long as the device is
    /// open: the kernel pins the pages, and the device writes to them
    /// whether or not anything here still holds them.
    pub unsafe fn map_dma(&self, iova: u64, size: u64, vaddr: *mut u8) -> io::Result<()> {
        let mut map = DmaMap { argsz: 32, flags: DMA_MAP_READ | DMA_MAP_WRITE, vaddr: vaddr as u64, iova, size };
        ioctl(self._container.as_raw_fd(), VFIO_IOMMU_MAP_DMA, &mut map).map(|_| ())
    }

    /// Open `name` (`0000:01:00.0`) from its IOMMU group, put the group in a
    /// container whose IOMMU maps guest memory, and reset the device.
    ///
    /// `memory` is each range of guest RAM: guest-physical address, length,
    /// and where it is in this process. The device is given exactly these
    /// addresses, which is what lets a driver in the guest hand it a
    /// guest-physical buffer.
    pub fn open(name: &str, memory: &[(u64, u64, *mut u8)]) -> io::Result<Self> {
        let group_link = std::fs::read_link(format!("/sys/bus/pci/devices/{name}/iommu_group"))
            .map_err(|e| io::Error::other(format!("{name} has no IOMMU group ({e}); is the IOMMU on?")))?;
        let group_id = group_link
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| io::Error::other("unreadable IOMMU group"))?
            .to_string();
        let driver = std::fs::read_link(format!("/sys/bus/pci/devices/{name}/driver"))
            .ok()
            .and_then(|d| d.file_name().map(|n| n.to_string_lossy().into_owned()));
        if driver.as_deref() != Some("vfio-pci") {
            return Err(io::Error::other(format!(
                "{name} is held by {}, not vfio-pci: boot the passthrough entry",
                driver.as_deref().unwrap_or("no driver")
            )));
        }

        let rw = |p: &str| OpenOptions::new().read(true).write(true).open(p);
        let container = rw("/dev/vfio/vfio")?;
        if ioctl_val(container.as_raw_fd(), VFIO_GET_API_VERSION, 0)? != VFIO_API_VERSION {
            return Err(io::Error::other("unknown VFIO API version"));
        }
        if ioctl_val(container.as_raw_fd(), VFIO_CHECK_EXTENSION, VFIO_TYPE1V2_IOMMU)? == 0 {
            return Err(io::Error::other("the IOMMU is not a type 1 IOMMU"));
        }
        let group = rw(&format!("/dev/vfio/{group_id}")).map_err(|e| {
            io::Error::other(format!("cannot open /dev/vfio/{group_id} ({e}); is the user in kvm?"))
        })?;
        let mut status = GroupStatus { argsz: 8, flags: 0 };
        ioctl(group.as_raw_fd(), VFIO_GROUP_GET_STATUS, &mut status)?;
        if status.flags & VFIO_GROUP_FLAGS_VIABLE == 0 {
            return Err(io::Error::other(format!(
                "IOMMU group {group_id} has a device still held by a host driver"
            )));
        }
        let mut cfd = container.as_raw_fd();
        ioctl(group.as_raw_fd(), VFIO_GROUP_SET_CONTAINER, &mut cfd)?;
        ioctl_val(container.as_raw_fd(), VFIO_SET_IOMMU, VFIO_TYPE1V2_IOMMU)?;

        for &(iova, size, vaddr) in memory {
            let mut map = DmaMap {
                argsz: 32,
                flags: DMA_MAP_READ | DMA_MAP_WRITE,
                vaddr: vaddr as u64,
                iova,
                size,
            };
            ioctl(container.as_raw_fd(), VFIO_IOMMU_MAP_DMA, &mut map).map_err(|e| {
                io::Error::other(format!(
                    "mapping {} MiB of guest memory for the device failed ({e}); \
                     the locked-memory limit has to cover all of it",
                    size >> 20
                ))
            })?;
        }

        let cname = std::ffi::CString::new(name).map_err(io::Error::other)?;
        // SAFETY: the request takes a NUL-terminated device name.
        let dfd = unsafe {
            libc::ioctl(group.as_raw_fd(), VFIO_GROUP_GET_DEVICE_FD as _, cname.as_ptr())
        };
        if dfd < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: a fresh descriptor from the kernel.
        let fd = unsafe { File::from_raw_fd(dfd) };

        let mut info = DeviceInfo { argsz: 24, ..Default::default() };
        ioctl(fd.as_raw_fd(), VFIO_DEVICE_GET_INFO, &mut info)?;
        let mut regions = Vec::new();
        for index in 0..info.num_regions {
            let mut r = RegionInfo { argsz: 32, index, ..Default::default() };
            if ioctl(fd.as_raw_fd(), VFIO_DEVICE_GET_REGION_INFO, &mut r).is_err() {
                r.size = 0;
            }
            regions.push(r);
        }
        let dev = Device { _container: container, _group: group, fd, regions };
        // A reset first, so the guest finds the device as a board's firmware
        // would: as it came out of power-on, not as the host left it.
        //
        // A card with no function-level reset — a GTX 1050 Ti — has only a
        // reset of its bus, which also resets its audio function, and the
        // plain reset refuses that (EINVAL). A hot reset does it, given proof
        // that this process owns every device on the bus: the group, which
        // holds both functions. Without it the card kept whatever the last
        // guest's driver had done to it, and NVIDIA's driver in the next
        // guest failed to start it (Code 43, CM_PROB_FAILED_POST_START).
        if let Err(e) = ioctl_val(dev.fd.as_raw_fd(), VFIO_DEVICE_RESET, 0) {
            let mut hot = HotReset {
                argsz: std::mem::size_of::<HotReset>() as u32,
                flags: 0,
                count: 1,
                group_fds: [dev._group.as_raw_fd()],
            };
            match ioctl(dev.fd.as_raw_fd(), VFIO_DEVICE_PCI_HOT_RESET, &mut hot) {
                Ok(_) => eprintln!("beemu: vfio: {name} reset through its bus"),
                Err(h) => eprintln!(
                    "beemu: vfio: {name} could not be reset ({e}; bus reset: {h}); using it as it is"
                ),
            }
        }
        Ok(dev)
    }

    pub fn region(&self, index: u32) -> Option<RegionInfo> {
        self.regions.get(index as usize).copied().filter(|r| r.size > 0)
    }

    /// Read from a region, `at` bytes into it.
    pub fn read(&self, index: u32, at: u64, buf: &mut [u8]) -> io::Result<()> {
        let r = self.region(index).ok_or_else(|| io::Error::other("no such region"))?;
        self.fd.read_exact_at(buf, r.offset + at)
    }

    pub fn write(&self, index: u32, at: u64, buf: &[u8]) -> io::Result<()> {
        let r = self.region(index).ok_or_else(|| io::Error::other("no such region"))?;
        self.fd.write_all_at(buf, r.offset + at)
    }

    /// Map a region into this process, to be mapped on into the guest.
    pub fn map(&self, index: u32) -> io::Result<*mut u8> {
        let r = self.region(index).ok_or_else(|| io::Error::other("no such region"))?;
        if !r.mappable() {
            return Err(io::Error::other("region cannot be mapped"));
        }
        // SAFETY: a shared mapping of the device file at the offset the
        // kernel gave for this region, of its size.
        let p = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                r.size as usize,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                self.fd.as_raw_fd(),
                r.offset as libc::off_t,
            )
        };
        if p == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        Ok(p.cast())
    }

    /// How many vectors an interrupt index has.
    pub fn irq_count(&self, index: u32) -> u32 {
        let mut i = IrqInfo { argsz: 16, index, ..Default::default() };
        ioctl(self.fd.as_raw_fd(), VFIO_DEVICE_GET_IRQ_INFO, &mut i).map_or(0, |_| i.count)
    }

    /// Have interrupt `index`'s vector 0 signal `fd`.
    pub fn set_irq(&self, index: u32, fd: RawFd) -> io::Result<()> {
        let mut s = IrqSet::<1> {
            argsz: 24,
            flags: IRQ_SET_DATA_EVENTFD | IRQ_SET_ACTION_TRIGGER,
            index,
            start: 0,
            count: 1,
            data: [fd],
        };
        ioctl(self.fd.as_raw_fd(), VFIO_DEVICE_SET_IRQS, &mut s).map(|_| ())
    }

    /// Have the device's level interrupt unmasked whenever `fd` is signalled:
    /// KVM signals it when the guest acknowledges the interrupt.
    pub fn set_intx_unmask(&self, fd: RawFd) -> io::Result<()> {
        let mut s = IrqSet::<1> {
            argsz: 24,
            flags: IRQ_SET_DATA_EVENTFD | IRQ_SET_ACTION_UNMASK,
            index: IRQ_INTX,
            start: 0,
            count: 1,
            data: [fd],
        };
        ioctl(self.fd.as_raw_fd(), VFIO_DEVICE_SET_IRQS, &mut s).map(|_| ())
    }

    /// Stop interrupt `index` signalling anything.
    pub fn disable_irq(&self, index: u32) -> io::Result<()> {
        let mut s = IrqSet::<0> {
            argsz: 20,
            flags: IRQ_SET_DATA_NONE | IRQ_SET_ACTION_TRIGGER,
            index,
            start: 0,
            count: 0,
            data: [],
        };
        ioctl(self.fd.as_raw_fd(), VFIO_DEVICE_SET_IRQS, &mut s).map(|_| ())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The request numbers are the kernel's: `_IO(';', 100 + n)`.
    #[test]
    fn request_numbers_match_the_kernel() {
        assert_eq!(VFIO_GET_API_VERSION, 0x3B64);
        assert_eq!(VFIO_GROUP_GET_DEVICE_FD, 0x3B6A);
        assert_eq!(VFIO_DEVICE_SET_IRQS, 0x3B6E);
        assert_eq!(VFIO_IOMMU_MAP_DMA, 0x3B71);
        assert_eq!(VFIO_DEVICE_PCI_HOT_RESET, 0x3B71);
        assert_eq!(std::mem::size_of::<HotReset>(), 16);
    }
}
