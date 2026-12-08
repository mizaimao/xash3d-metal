# Tools

The programs behind the numbers in the main README. Each one is a single file; build it with the
command in the table and run it from a terminal.

| Tool | What it does | Build |
|---|---|---|
| `pacingprobe.m` | Opens a window that draws frames with a fixed CPU and GPU cost, and times different ways of pacing them against the display: how long until a frame is on screen, and how many refreshes get no new frame. | `clang -fobjc-arc -O2 -o pacingprobe pacingprobe.m -framework Cocoa -framework Metal -framework QuartzCore` |
| `timerslip.c` | Measures how late a thread wakes up from a sleep, for different sleep calls, lengths and thread priorities. This is what the frame limiter patch is based on. | `clang -O2 -o timerslip timerslip.c` |
| `proccost.c` | Prints what macOS has counted for a process so far: CPU energy, instructions, CPU and GPU time, how much ran on the fast cores, wakeups. Run it twice and subtract. | `clang -O2 -o proccost proccost.c -framework IOKit -framework CoreFoundation` |
| `socpower.c` | GPU and CPU power for the whole Mac as the chip reports it, over a number of seconds. No sudo needed. | `clang -O2 -o socpower socpower.c -framework CoreFoundation -lIOReport` |
| `cover.m` | Covers every display with an opaque window for a while, to see what a game does when it's hidden. | `clang -fobjc-arc -O2 -o cover cover.m -framework Cocoa` |
| `imgdiff.swift` | Compares two screenshots of the same size. | `swiftc -O imgdiff.swift -o imgdiff` |

The renderer has its own timings too: run the game with `MTL_SHIM_STATS=1` and it prints the
frame rate, GPU and CPU time per frame, how long frames take to reach the screen, and how many
refreshes got no new frame, every 500 frames.
