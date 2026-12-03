#!/usr/bin/env bash
# Rebuild the host's KVM modules with beemu's patches, for the running Ubuntu
# kernel, and install them where they take precedence over the stock ones.
#
#   scripts/host-kvm/build.sh          build and install
#   scripts/host-kvm/build.sh --load   and reload KVM now (no VM may be running)
#   scripts/host-kvm/build.sh --remove go back to the stock modules
#
# Why: some of what a guest can observe about KVM is decided in the kernel,
# not in beemu. The patches here make those observations what a bare Intel
# processor gives (see each .patch for what and why).
#
# Safe by construction:
#  - The source is Ubuntu's own package for exactly the running kernel,
#    checked against the checksums in its .dsc, with Ubuntu's changes applied.
#  - It is built with the compiler named in the kernel's own config, and its
#    exported symbol versions are compared with the stock kvm-intel's imports:
#    any mismatch and nothing is installed.
#  - It goes in /lib/modules/<version>/updates/beemu, which is per kernel. A
#    kernel update boots the new kernel's stock KVM; run this again for it.
#    (Until then the patched behaviour is simply absent.)
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
kver=$(uname -r)
dest=/lib/modules/$kver/updates/beemu

modprobe_conf=/etc/modprobe.d/beemu-kvm.conf
sysctl_conf=/etc/sysctl.d/60-beemu-kvm.conf

# The guest gets the processor's own performance counters (KVM's mediated
# PMU; tune-nested-exits.patch makes it cheap enough to leave on). Two host
# settings go with that, and both have to hold from boot:
#  - the module option that turns it on;
#  - the NMI watchdog off. It keeps a counter running on every CPU, and perf
#    will not hand a PMU to a guest while a host event that counts in guests
#    exists. What is given up is the hard-lockup detector, which only ever
#    printed a backtrace; the soft-lockup detector does not need a counter.
host_settings() {
    printf 'options kvm_intel enable_mediated_pmu=1\n' | sudo tee "$modprobe_conf" >/dev/null
    printf 'kernel.nmi_watchdog = 0\n' | sudo tee "$sysctl_conf" >/dev/null
}

reload() {
    if sudo lsof /dev/kvm >/dev/null 2>&1; then
        echo "a VM is running (/dev/kvm is open); stop it and run with --load again" >&2
        exit 1
    fi
    [ -f "$sysctl_conf" ] && sudo sysctl -q -p "$sysctl_conf"
    sudo modprobe -r kvm_intel kvm
    sudo modprobe kvm_intel
    # The udev rule that hands lab_cpuid_compensate to the kvm group runs
    # after modprobe returns. A VM started before it has run cannot switch
    # the compensation off, and a VBS guest then boots with it on: Windows'
    # hypervisor calibrates against the compensated TSC, and the guest's
    # clock ran 2.6 times fast for the whole session. Waited for by its
    # effect, and not for long: `udevadm settle` waits for the whole queue,
    # which on a busy desktop did not empty in two minutes, and a host
    # without the rule has nothing to wait for.
    # /dev/kvm is recreated by the same reload and gets its group the same
    # way; a VM started before that is refused with "Permission denied".
    for _ in $(seq 50); do
        [ "$(stat -c %G /sys/module/kvm_intel/parameters/lab_cpuid_compensate 2>/dev/null)" = kvm ] &&
            [ "$(stat -c %G /dev/kvm 2>/dev/null)" = kvm ] && break
        sleep 0.1
    done
    echo "kvm loaded from: $(modinfo -n kvm)"
}

case "${1:-}" in
--remove)
    sudo rm -rf "$dest"
    sudo rm -f "$modprobe_conf" "$sysctl_conf"
    sudo sysctl -q kernel.nmi_watchdog=1
    sudo depmod -a "$kver"
    echo "removed; the stock modules load from the next KVM load (or: $0 --load after removing)"
    exit 0
    ;;
esac

# Which source package built this kernel: e.g. linux-signed-hwe-7.0 at
# 7.0.0-44.44~24.04.1, whose unsigned source is linux-hwe-7.0.
read -r srcpkg srcver < <(dpkg-query -W -f='${source:Package} ${source:Version}\n' "linux-image-$kver")
srcpkg=${srcpkg/linux-signed/linux}
work=${XDG_CACHE_HOME:-$HOME/.cache}/beemu/host-kvm/$srcpkg-$srcver
mkdir -p "$work"
cd "$work"

base="https://launchpad.net/ubuntu/+archive/primary/+sourcefiles/$srcpkg/$srcver"
upstream=${srcver%%-*}
dsc="${srcpkg}_${srcver}.dsc"
orig="${srcpkg}_${upstream}.orig.tar.gz"
diff="${srcpkg}_${srcver}.diff.gz"
for f in "$dsc" "$orig" "$diff"; do
    [ -s "$f" ] || curl -fsSL -o "$f" "$base/$f"
done
for f in "$orig" "$diff"; do
    want=$(awk -v f="$f" '/^Checksums-Sha256:/ {s=1; next} /^[^ ]/ {s=0} s && $3 == f {print $1}' "$dsc")
    have=$(sha256sum "$f" | cut -d' ' -f1)
    [ -n "$want" ] && [ "$want" = "$have" ] || { echo "checksum mismatch for $f" >&2; exit 1; }
done

# Only the first entry is wanted; tar is cut off once head has it, and
# under pipefail that broken pipe would end the script.
top=$({ tar tzf "$orig" || true; } | head -1 | cut -d/ -f1)
rm -rf src && mkdir src
# The KVM headers the patches change, with the sources. Built against
# copies of these instead of the installed ones (see LINUXINCLUDE below).
headers="arch/x86/include/asm/kvm_host.h arch/x86/include/asm/vmx.h arch/x86/include/asm/kvm-x86-ops.h"
# shellcheck disable=SC2086 # the header list splits into paths on purpose
tar xzf "$orig" -C src "$top/arch/x86/kvm" "$top/virt/kvm" $(printf "$top/%s " $headers)
tree=$work/src/$top
cd "$tree"
zcat "../../$diff" | filterdiff -p1 -i 'arch/x86/kvm/*' -i 'virt/kvm/*' \
    -i 'arch/x86/include/asm/kvm_host.h' -i 'arch/x86/include/asm/vmx.h' \
    -i 'arch/x86/include/asm/kvm-x86-ops.h' | patch -p1 -s
# Unpatched, the copies must be the installed headers exactly: otherwise
# the override below would change more than the patches do.
for h in $headers; do
    cmp -s "$h" "/lib/modules/$kver/build/$h" || { echo "$h differs from the installed header" >&2; exit 1; }
done
for p in "$here"/*.patch; do
    patch -p1 -s < "$p"
    echo "applied $(basename "$p")"
done

# trace.h is found as ../../arch/x86/kvm/trace.h from include/trace/ in a
# full tree; this gives the out-of-tree build the same path.
mkdir -p include/trace
# The patched KVM headers ahead of the installed ones. This is the kernel's
# own include path (its LINUXINCLUDE) with one directory put first; it has
# to be spelled out, since the module build runs in a sub-make that does
# not see the top Makefile's variables.
mkdir -p override/asm
for h in $headers; do cp "$h" override/asm/; done
kb=$(readlink -f "/lib/modules/$kver/build")
inc="-I$tree/override -I$kb/arch/x86/include -I$kb/arch/x86/include/generated \
-I$kb/include -I$kb/arch/x86/include/uapi -I$kb/arch/x86/include/generated/uapi \
-I$kb/include/uapi -I$kb/include/generated/uapi \
-include $kb/include/linux/compiler-version.h -include $kb/include/linux/kconfig.h \
-I$kb/ubuntu/include"
cc=$(sed -n 's/^CONFIG_CC_VERSION_TEXT="\([^ ]*\) .*/\1/p' "/boot/config-$kver")
make -C "/lib/modules/$kver/build" M="$tree/arch/x86/kvm" CC="$cc" \
    KCFLAGS="-I$tree/include/trace -I$tree/arch/x86/kvm" LINUXINCLUDE="$inc" \
    -j"$(nproc)" modules

# What the modules take from the running kernel must be exactly what it
# exports: a header that changed anything the kernel itself uses would show
# here as a different symbol version, and nothing is installed. (Between
# the two modules versions may differ from the stock ones — the patches
# change the KVM structures they share — so kvm-intel is checked against
# the kvm built with it.)
cd "$tree/arch/x86/kvm"
mismatches=0
for m in kvm.ko kvm-intel.ko; do
    n=$(join -1 2 -2 2 \
        <(/sbin/modprobe --dump-modversions "$m" | sort -k2) \
        <(awk '$3 ~ /vmlinux/ {print $1, $2}' "$kb/Module.symvers" | sort -k2) |
        awk '$2 != $3' | wc -l)
    mismatches=$((mismatches + n))
done
n=$(join -1 2 -2 2 \
    <(/sbin/modprobe --dump-modversions kvm-intel.ko | sort -k2) \
    <(awk '$3 ~ /kvm$/ {print $1, $2}' Module.symvers | sort -k2) |
    awk '$2 != $3' | wc -l)
mismatches=$((mismatches + n))
if [ "$mismatches" -ne 0 ]; then
    echo "$mismatches imported symbols disagree with the running kernel; not installing" >&2
    exit 1
fi

sudo install -D -m 644 kvm.ko "$dest/kvm.ko"
sudo install -m 644 kvm-intel.ko "$dest/kvm-intel.ko"
sudo depmod -a "$kver"
host_settings
echo "installed in $dest"

if [ "${1:-}" = "--load" ]; then
    reload
else
    echo "takes effect at the next KVM load: reboot, or stop every VM and run with --load"
fi
