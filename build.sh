#!/bin/bash
#
# Builds Xash3D FWGS for macOS on Apple silicon with the Metal renderer: the engine from FWGS's
# source at the commit the patches are made for, the patches applied, src/ added as ref/metal.
#
#   ./build.sh            the engine in build/xash3d-fwgs, the result in build/out
#
# build/out is a complete engine, laid out as FWGS's own macOS release: xash3d, libxash.dylib,
# libref_gl.dylib, libref_metal.dylib, filesystem_stdio.dylib and SDL2.framework. Put the game
# folders next to it (valve/ and the game's own, such as cstrike/ with FWGS's cs16-client) and
# start it with "-ref metal", or choose Metal as the renderer in the menu's video options.
#
# Needs Xcode's command line tools, git, curl and python3 (for the engine's waf). SDL2 comes from
# the SDL project's own macOS disk image, the version and the way FWGS's release build takes it
# (scripts/gha/deps_apple.sh, .github/workflows/c-cpp.yml).

set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
B="$HERE/build"
ENGINE_GIT=https://github.com/FWGS/xash3d-fwgs.git
ENGINE_COMMIT=12203a90b8e913bc354cb4785c4c87af8f4b5f8f
SDL_VERSION=2.32.10
SDL_SHA256=4a7ac31640d70214e848f994be8a12849c0f97918a7e6c2e27a40036166d1a7f
E="$B/xash3d-fwgs"
mkdir -p "$B"

# SDL2.framework
if [ ! -d "$B/SDL2.framework" ]; then
	dmg="$B/SDL2-$SDL_VERSION.dmg"
	[ -f "$dmg" ] || curl -fL --retry 3 -o "$dmg" \
		"https://github.com/libsdl-org/SDL/releases/download/release-$SDL_VERSION/SDL2-$SDL_VERSION.dmg"
	sum="$(shasum -a 256 "$dmg" | cut -d' ' -f1)"
	if [ "$sum" != "$SDL_SHA256" ]; then
		echo "SDL2-$SDL_VERSION.dmg: expected SHA-256 $SDL_SHA256, got $sum" >&2
		rm -f "$dmg"
		exit 1
	fi
	mnt="$(mktemp -d "$B/sdl-mount.XXXXXX")"
	hdiutil attach -quiet -nobrowse -readonly -mountpoint "$mnt" "$dmg"
	cp -R "$mnt/SDL2.framework" "$B/SDL2.framework"
	hdiutil detach -quiet "$mnt"
	rmdir "$mnt"
fi

# the engine at the commit the patches are made for, with the patches and the renderer
if [ ! -d "$E/.git" ]; then
	git clone -q "$ENGINE_GIT" "$E"
fi
git -C "$E" fetch -q origin "$ENGINE_COMMIT"
git -C "$E" checkout -q -f --detach "$ENGINE_COMMIT"
git -C "$E" clean -q -fdx -e build
git -C "$E" submodule update --init --recursive -q
for p in "$HERE/patches/"*.patch; do
	if ! git -C "$E" apply "$p"; then
		echo "$(basename "$p") doesn't apply to xash3d-fwgs $ENGINE_COMMIT" >&2
		exit 1
	fi
done
rm -rf "$E/ref/metal"
cp -R "$HERE/src" "$E/ref/metal"

(
	cd "$E"
	# the same oldest macOS as FWGS's own build (scripts/gha/build_apple.sh), and the libraries
	# that come with the engine's source rather than any a package manager installed
	export MACOSX_DEPLOYMENT_TARGET=14.8 PKG_CONFIG_PATH=/nonexistent PKG_CONFIG_LIBDIR=/nonexistent
	./waf configure -T release --enable-bundled-deps --enable-metal --sdl2="$B/SDL2.framework" > "$B/configure.log" 2>&1 ||
		{ tail -20 "$B/configure.log" >&2; exit 1; }
	./waf build > "$B/build.log" 2>&1 || { grep -B2 -A10 "error" "$B/build.log" | head -60 >&2; exit 1; }
	rm -rf "$B/out"
	./waf install --destdir="$B/out" > "$B/install.log" 2>&1 || { tail -20 "$B/install.log" >&2; exit 1; }
)
[ -f "$B/out/libref_metal.dylib" ] || cp "$E/build/ref/metal/libref_metal.dylib" "$B/out/"
cp -R "$B/SDL2.framework" "$B/out/"
ls "$B/out"
