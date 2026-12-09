# xash3d-metal

A Metal renderer for [Xash3D FWGS](https://github.com/FWGS/xash3d-fwgs) on Apple silicon Macs,
plus a few engine patches that make the engine use less CPU on macOS.

On Apple silicon, OpenGL is a layer on top of Metal (the engine log says `GL_VERSION: 2.1
Metal`). This renderer skips that layer. It's FWGS's ref_gl compiled a second time, with its
OpenGL calls going to a small Metal backend in `src/mtl_shim.m` instead of Apple's OpenGL. FWGS's
PS4 port does the same with `ref/gl/gnm_shim`, so the actual drawing code is still ref_gl's.

I've tested it with Counter-Strike 1.6 and Condition Zero (FWGS's cs16-client) on an M1 Max
(macOS 26.7) and an M5 MacBook Air (macOS 27.2). Other games on the engine should work too, but I
haven't tried any.

## Building

```sh
./build.sh
```

This clones FWGS at the commit the patches are made for, applies them, copies `src/` in as
`ref/metal` and builds everything. SDL comes from the SDL 2.32.10 disk image, the same version
FWGS's own macOS release uses. You need Xcode's command line tools, git, curl and python3.

The engine ends up in `build/out`, laid out like FWGS's macOS release. Put the game folders next
to it (`valve`, and `cstrike` with cs16-client) and start it with `-ref metal`, or pick Metal in
the menu's video options. If Metal can't start, the engine falls back to OpenGL and tells you.

## Patches

All four are against FWGS
[12203a90](https://github.com/FWGS/xash3d-fwgs/commit/12203a90b8e913bc354cb4785c4c87af8f4b5f8f).

- `0001-ref-metal.patch` adds `ref/metal` to the build (`--enable-metal`) and the hooks ref_gl
  needs for it. The engine makes the window's Metal layer, as it makes an OpenGL context for
  ref_gl (`REF_METAL`), and the renderer takes it with `R_GetWindowHandle`.
- `0002-events-once-a-frame.patch` polls for OS events once per frame. The engine used to poll on
  every pass of its wait between frames, every 100 microseconds, and on macOS 27 each poll does
  real work in AppKit. A profile had the main thread spending 65% of its time there.
- `0003-frame-limiter.patch` (macOS only): with vsync off, the frame limiter used to spin on the
  clock. It now sleeps once per frame on a kqueue timer with `NOTE_CRITICAL`, which is how DXVK,
  SDL3, Godot and Apple's game porting toolkit time their frames.
- `0004-renderer-choice.patch` puts Metal first in the renderer list, adds a `host_restart`
  command so a menu can switch renderers, and shows a message box when the saved renderer can't
  start and another one is used.

## Numbers

Counter-Strike 1.6 playing a one-minute demo of a ten-bot round on Dust II, unless noted.

Against Apple's OpenGL on the M1 Max, in a 1280x800 window (2560x1600 pixels):

| | OpenGL | Metal |
|---|---|---|
| `timedemo` | 342 to 446 fps | 1,272 to 1,278 fps |
| CPU at 60 fps, share of one core | 41% | 24% |
| GPU busy at 60 fps | 41 to 45% | 24 to 29% |

Screenshots match: in 11 frames from the demo, Metal differs from OpenGL by less than two OpenGL
runs differ from each other.

The frame limiter patch, game CPU energy at 100 fps with vsync off:

| | Before | After |
|---|---|---|
| M1 Max, Metal | 0.55 W | 0.08 to 0.13 W |
| M1 Max, OpenGL | 1.07 W | 0.33 W |
| MacBook Air, built-in display, Metal | 0.65 W | 0.05 W |
| MacBook Air, 120 Hz external display, Metal | 1.30 W | 0.06 W |

Because the game no longer keeps a core busy, macOS runs it on the efficiency cores and clocks
the GPU lower, and frames reach the screen 4 to 6 ms later: about 7 ms after drawing starts
instead of 3. Game Mode made no difference.

With vsync on, the renderer grabs the next drawable right after presenting a frame, so the wait
for the display happens before the engine reads input rather than after. RetroArch's Metal driver
does the same. Time from the start of drawing a frame to it being on screen:

| | Before | After |
|---|---|---|
| MacBook Air, built-in 60 Hz display, fullscreen | 46 to 48 ms | 33 ms |
| MacBook Air, 120 Hz external display, fullscreen | 22 ms | 16 ms |
| M1 Max, 60 Hz display, window | 59 to 62 ms | 47 to 48 ms |

33 ms is also what Apple's `CAMetalDisplayLink` gives on the Air's display. macOS shows a frame two
refreshes after the one it was handed over in, even with nothing queued, so what is left to gain
is the start of the frame: `gl_frame_delay 1` (the default) holds the engine after each refresh,
before it reads input, for as long as the last 60 frames allow, like RetroArch's automatic frame
delay. Counter-Strike on the Air's built-in display, vsync on, from reading input to the screen:
33.0 ms without it, 27.6 ms with it, and no more missed refreshes. On an M1 Max, where frames
took longer and varied more, it gained 0 to 1 ms. `gl_frame_delay 0` turns it off; it does
nothing with vsync off.

With vsync off, Condition Zero (ten bots, `fps_max 120`) runs at 120 fps on the Air, with frames
on screen 7.3 to 7.8 ms after drawing starts, on both displays.

Set `MTL_SHIM_STATS=1` to have the renderer print these timings to the console every 500 frames.
The tools used for the measurements are in `tools/`.

## Known issues

- With vsync on, a window that isn't visible (fully covered, or on another Space) stalls for a
  second once, then runs at about one frame per refresh until it's visible again.
- `MTL_SHIM_BUFFERS=2` uses two drawables instead of three. That saves a refresh of latency on
  the M1 Max, but halves the frame rate on the MacBook Air in fullscreen, so it's only there for
  testing.

## License

GPL-3.0, the same as the engine, since the renderer is built from ref_gl's code. See `LICENSE`.
