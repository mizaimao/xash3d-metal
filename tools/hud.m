// hud.m - shows a small translucent panel over every screen for a while, like the indicator macOS
// shows when the volume or brightness changes: blurred, and redrawn at every refresh as its level
// bar moves. To see what a full screen game does while macOS draws something over it.
// usage: hud <seconds before> <seconds shown>
#import <AppKit/AppKit.h>

int main( int argc, char **argv )
{
	@autoreleasepool
	{
		double before = argc > 1 ? atof( argv[1] ) : 5, held = argc > 2 ? atof( argv[2] ) : 10;
		NSMutableArray *bars = [NSMutableArray array], *windows = [NSMutableArray array];

		[NSApplication sharedApplication];
		[NSApp setActivationPolicy:NSApplicationActivationPolicyAccessory];
		[NSThread sleepForTimeInterval:before];
		for( NSScreen *s in NSScreen.screens )
		{
			// the size and place of the macOS 26 volume indicator, roughly
			NSRect r = NSMakeRect( NSMidX( s.frame ) - 100, NSMinY( s.frame ) + 140, 200, 200 );
			NSWindow *w = [[NSWindow alloc] initWithContentRect:r styleMask:NSWindowStyleMaskBorderless
				backing:NSBackingStoreBuffered defer:NO];
			NSVisualEffectView *blur = [[NSVisualEffectView alloc] initWithFrame:NSMakeRect( 0, 0, 200, 200 )];
			NSView *bar = [[NSView alloc] initWithFrame:NSMakeRect( 20, 30, 160, 8 )];

			w.level = NSScreenSaverWindowLevel;
			w.opaque = NO;
			w.backgroundColor = NSColor.clearColor;
			w.ignoresMouseEvents = YES;
			blur.material = NSVisualEffectMaterialHUDWindow;
			blur.blendingMode = NSVisualEffectBlendingModeBehindWindow;
			blur.state = NSVisualEffectStateActive;
			blur.wantsLayer = YES;
			blur.layer.cornerRadius = 18;
			blur.layer.masksToBounds = YES;
			bar.wantsLayer = YES;
			bar.layer.backgroundColor = NSColor.whiteColor.CGColor;
			[blur addSubview:bar];
			w.contentView = blur;
			[w orderFrontRegardless];
			[windows addObject:w];
			[bars addObject:bar];
		}
		// the level bar grows and shrinks, a step at every 60 Hz refresh
		__block int step = 0;
		[NSTimer scheduledTimerWithTimeInterval:1.0 / 60 repeats:YES block:^( NSTimer *t ) {
			step++;
			for( NSView *bar in bars )
				bar.frame = NSMakeRect( 20, 30, 20 + ( step % 140 ), 8 );
		}];
		[[NSRunLoop currentRunLoop] runUntilDate:[NSDate dateWithTimeIntervalSinceNow:held]];
		for( NSWindow *w in windows )
			[w orderOut:nil];
	}
	return 0;
}
