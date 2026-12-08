// cover.m - covers every screen with an opaque window for a while, to see what a game does while
// its window is hidden behind another.  usage: cover <seconds before> <seconds covered>
#import <AppKit/AppKit.h>

int main( int argc, char **argv )
{
	@autoreleasepool
	{
		double before = argc > 1 ? atof( argv[1] ) : 5, held = argc > 2 ? atof( argv[2] ) : 10;
		NSMutableArray *windows = [NSMutableArray array];

		[NSApplication sharedApplication];
		[NSApp setActivationPolicy:NSApplicationActivationPolicyAccessory];
		[NSThread sleepForTimeInterval:before];
		for( NSScreen *s in NSScreen.screens )
		{
			NSWindow *w = [[NSWindow alloc] initWithContentRect:s.frame styleMask:NSWindowStyleMaskBorderless
				backing:NSBackingStoreBuffered defer:NO];

			w.level = NSScreenSaverWindowLevel;
			w.opaque = YES;
			w.backgroundColor = NSColor.grayColor;
			w.ignoresMouseEvents = YES;
			[w orderFrontRegardless];
			[windows addObject:w];
		}
		[[NSRunLoop currentRunLoop] runUntilDate:[NSDate dateWithTimeIntervalSinceNow:held]];
		for( NSWindow *w in windows )
			[w orderOut:nil];
	}
	return 0;
}
