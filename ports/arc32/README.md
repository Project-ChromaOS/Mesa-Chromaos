# ARC32 Freedreno for the SM-T733 port

This directory supplies an isolated ARMv7 Android source set for the normal v62 build. The main ChromaVK tree and its ABI are unchanged. The board builds the original Freedreno and Turnip library names against the user's Android 13 runtime.

| Source | Version | Release revision | Archive SHA-256 |
| --- | --- | --- | --- |
| [Mesa](https://archive.mesa3d.org/mesa-26.2.5.tar.xz) | 26.2.5 | `ddaf85e353442d9d7f192fdcf1823e652e3f2ee3` | `794b3d1729075dae7ebd47c7283b7ca0cdb5dec668f7f11cc0a5d82f6138a0a5` |
| [libdrm](https://dri.freedesktop.org/libdrm/libdrm-2.4.134.tar.xz) | 2.4.134 | `e984d448b8b17aab853369e6c203e53719f46de1` | `ac5e74d157830eb8bee44c6a6bf3ad49774ef0dd2a72bdad74a8f20308b52a95` |

Credit goes to the Mesa and libdrm contributors identified in the original headers and notices. Each imported file retains its upstream terms. This is a selection of unmodified source, build descriptions, headers, generators and license files for the device recipe. Other drivers and general-purpose builds are outside its scope.

Run `sha256sum -c sources.sha256` here to verify the selected files. From the pinned workspace, the device's `tools/build-arc32.sh` copies the source into disposable storage, extracts the target link library, configures Meson for ARMv7 Android API 33 and builds the five shared objects. No NDK, host tools, shared objects or stock image contents are included here.
