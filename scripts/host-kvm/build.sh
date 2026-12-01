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

reload() {
    if sudo lsof /dev/kvm >/dev/null 2>&1; then
        echo "a VM is running (/dev/kvm is open); stop it and run with --load again" >&2
        exit 1
    fi
    sudo modprobe -r kvm_intel kvm
    sudo modprobe kvm_intel
    echo "kvm loaded from: $(modinfo -n kvm)"
}

case "${1:-}" in
--remove)
    sudo rm -rf "$dest"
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
tar xzf "$orig" -C src "$top/arch/x86/kvm" "$top/virt/kvm"
tree=$work/src/$top
cd "$tree"
zcat "../../$diff" | filterdiff -p1 -i 'arch/x86/kvm/*' -i 'virt/kvm/*' | patch -p1 -s
for p in "$here"/*.patch; do
    patch -p1 -s < "$p"
    echo "applied $(basename "$p")"
done

# trace.h is found as ../../arch/x86/kvm/trace.h from include/trace/ in a
# full tree; this gives the out-of-tree build the same path.
mkdir -p include/trace
cc=$(sed -n 's/^CONFIG_CC_VERSION_TEXT="\([^ ]*\) .*/\1/p' "/boot/config-$kver")
make -C "/lib/modules/$kver/build" M="$tree/arch/x86/kvm" CC="$cc" \
    KCFLAGS="-I$tree/include/trace -I$tree/arch/x86/kvm" -j"$(nproc)" modules

cd "$tree/arch/x86/kvm"
stock=$(mktemp)
zstd -dqc "/lib/modules/$kver/kernel/arch/x86/kvm/kvm-intel.ko.zst" > "$stock.ko"
mismatches=$(join -1 2 -2 2 \
    <(/sbin/modprobe --dump-modversions "$stock.ko" | sort -k2) \
    <(awk '$3 ~ /kvm$/ {print $1, $2}' Module.symvers | sort -k2) |
    awk '$2 != $3' | wc -l)
rm -f "$stock" "$stock.ko"
if [ "$mismatches" -ne 0 ]; then
    echo "$mismatches exported symbols differ from the stock modules; not installing" >&2
    exit 1
fi

sudo install -D -m 644 kvm.ko "$dest/kvm.ko"
sudo install -m 644 kvm-intel.ko "$dest/kvm-intel.ko"
sudo depmod -a "$kver"
echo "installed in $dest"

if [ "${1:-}" = "--load" ]; then
    reload
else
    echo "takes effect at the next KVM load: reboot, or stop every VM and run with --load"
fi
