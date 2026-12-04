#!/bin/sh
# Build the programs that run inside a Windows guest, with the mingw-w64
# cross compiler (Debian/Ubuntu: gcc-mingw-w64-x86-64). Output in guest/out.
#
# The OBS plugin is built as well when it is told where OBS is:
#
#   OBS_SRC  an unpacked obs-studio source tree of the version the guest
#            runs (only libobs/ and frontend/api/ are read, for headers)
#   OBS_BIN  a directory holding that version's obs.dll and
#            obs-frontend-api.dll (bin/64bit of the Windows zip), to link
#            against
set -e
cd "$(dirname "$0")"
CC=${CC:-x86_64-w64-mingw32-gcc}
CFLAGS="-O2 -Wall -Wextra -std=c11"
mkdir -p out

# The test picture: frames to beemu's window with nothing else involved.
$CC $CFLAGS -o out/beemufb-pattern.exe beemufb/pattern.c beemufb/beemufb.c

if [ -n "$OBS_SRC" ] && [ -n "$OBS_BIN" ]; then
    work=out/obs-build
    mkdir -p $work
    # OBS's build writes this header; nothing in it matters to a plugin.
    printf '#pragma once\n#define OBS_RELEASE_CANDIDATE 0\n#define OBS_BETA 0\n' > $work/obsconfig.h
    # Import libraries, made from the DLLs' own export tables: OBS ships
    # none that this compiler reads.
    for lib in obs obs-frontend-api; do
        gendef - "$OBS_BIN/$lib.dll" > $work/$lib.def 2>/dev/null
        x86_64-w64-mingw32-dlltool -d $work/$lib.def -D $lib.dll -l $work/lib$lib.a
    done
    # No -Wextra here: the warnings would be about OBS's headers.
    $CC -O2 -Wall -std=gnu11 -shared -o out/obs-beemu.dll \
        obs-beemu/obs-beemu.c beemufb/beemufb.c obs-beemu/obs-beemu.def \
        -I$work -I"$OBS_SRC/libobs" -I"$OBS_SRC/frontend/api" \
        -L$work -lobs -lobs-frontend-api -lgdi32 -luser32 -lwinmm \
        -static-libgcc
else
    echo "OBS_SRC and OBS_BIN not set: the OBS plugin is not built"
fi

echo "built: $(ls out | grep -v obs-build | tr '\n' ' ')"
