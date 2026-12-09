/*
mtl_screen.m - what AppKit knows of the window a view is in, for mtl_shim.m
xash3d-metal

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.
*/

// A file of its own: AppKit's headers bring Apple's OpenGL types, and mtl_shim.m has ref_gl's
// (gl_export.h).
#import <AppKit/AppKit.h>

// view: the NSView SDL made for Metal. Returns the refresh period in seconds of the screen its
// window is on, 0 when it is on none. Main thread only.
double MTL_ScreenPeriod( void *view )
{
	NSInteger fps = ((__bridge NSView *)view ).window.screen.maximumFramesPerSecond;

	return fps > 0 ? 1.0 / fps : 0.0;
}


// Whether a part of the view's window is on a screen now: not when it is minimized, hidden, on
// another Space or fully covered. Main thread only.
int MTL_WindowVisible( void *view )
{
	return (((__bridge NSView *)view ).window.occlusionState & NSWindowOcclusionStateVisible ) != 0;
}

// MTL_SHIM_MOVE, for tests: moves the view's window onto the next screen, as dragging it there
// would. Returns whether it moved. Main thread only.
int MTL_MoveToNextScreen( void *view )
{
	NSWindow *win = ((__bridge NSView *)view ).window;
	NSArray<NSScreen *> *screens = [NSScreen screens];
	NSUInteger i = [screens indexOfObject:win.screen];

	if( screens.count < 2 || i == NSNotFound )
		return 0;

	NSRect to = screens[( i + 1 ) % screens.count].visibleFrame, f = win.frame;

	[win setFrameOrigin:NSMakePoint( NSMidX( to ) - f.size.width / 2, NSMidY( to ) - f.size.height / 2 )];
	return win.screen == screens[( i + 1 ) % screens.count];
}
