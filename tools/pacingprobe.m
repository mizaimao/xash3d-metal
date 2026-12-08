// pacingprobe: how soon a frame reaches the screen, and whether every refresh gets a new one, for
// each way of pacing frames against the screen. No game: a window, a frame that costs a set CPU
// and GPU time, a loop shaped like the engine's (events, "input", work, draw, present), and the
// timings. The renderer's pacing (../src/mtl_shim.m) follows what this measured; ../README.md has
// the numbers. Opens a window.
//   clang -fobjc-arc -O2 -mmacosx-version-min=14.8 -o pacingprobe pacingprobe.m \
//       -framework Cocoa -framework Metal -framework QuartzCore -framework CoreVideo
//   pacingprobe mode=<m> [cpu=<ms>] [gpu=<n>] [secs=<s>] [latency=<n>] [drawables=<2|3>]
//               [delay=<ms>] [sync=0 fps=<cap>] [hide=<1|2|3>] [full=1] [w=<points>] [h=<points>]
//               [x=<points>] [y=<points>] [flip=<ms>] [budget=<ms>] [hold=<0|1|2>] [lead=<ms>]
//               [offset=<ms>] [at=1] [qos=1] [dump=<file>]
// mode, with vsync (sync=1, the default):
//   queue       the window's buffer (drawable) taken at the frame's start, drawn into, presented
//   late        drawn into a texture of our own; the drawable taken at the end, the frame copied in
//   wait        late, then wait until fewer than <latency> presented frames still wait for the
//               screen (the drawable's presented handler says when; Direct3D's waitable swap chain)
//   waitq       wait, but the drawable is taken at the frame's start and drawn into, without the copy
//   next        queue, but the drawable is taken before the frame starts (in the game: right after
//               the frame before it is presented, before the input is read), as RetroArch's Metal
//               driver does; with drawables=2 one frame fewer waits for the screen
//   link        CAMetalDisplayLink on the main run loop in a mode of its own; the loop runs that
//               mode until an update arrives, then draws the frame into the update's drawable
//   linkthread  the same with the link on a second thread's run loop
// mode, without vsync (sync=0): frames come at <fps> a second from a sleep to each one's time
//   queue       a drawable at the frame's start when fewer than 2 frames wait for the screen;
//               otherwise the frame is drawn into a texture of our own and not shown
//   late        always drawn into our own texture; copied to a drawable at the end when fewer than
//               2 frames wait for the screen
// mode=scan (no vsync): scanline sync, as RivaTuner's: one frame a refresh, each meant to reach
//   the screen <flip> ms from a refresh (negative: before it), in the blank between two pictures,
//   where switching pictures shows no tear. The frame starts <budget> ms before that time. With
//   hold=1 (the default) it is drawn, the GPU finishes it, and the drawable is presented by itself
//   <lead> ms before the time; hold=2 presents it then in a command buffer of its own; hold=3
//   draws into a texture of our own and copies it to the drawable in that command buffer; hold=0
//   presents it with the drawing, so it shows when the GPU is done. at=1 (with hold=0) uses
//   presentDrawable:atTime:. The refreshes come from a CVDisplayLink;
//   offset=<ms> is how much later than its timestamps the screen takes a frame with vsync on (the
//   presentedTime of mode=next), and moves the goal by that much.
// Every mode with a CVDisplayLink running reports where in the refresh frames reached the screen,
// less <offset>.
// dump: a line a frame: start, handed over, GPU done, shown, the refresh before, the period, goal
// mode=timer: no frames; how late the main thread wakes from sleeps of 1 and 9 ms, by the call used
// cpu: the frame's CPU work, ms.  gpu: fragment shader loop count, sets the GPU time (it is printed).
// delay: with wait, waitq and link, ms to sleep after the wake-up before the frame starts.
// hide: for the middle third of the run the window is 1 ordered out, 2 minimized, 3 covered by
//       another window; the three thirds are reported apart.
// x, y: where the window goes (120, 120), so that two probes can run side by side: a frame can miss
//       its refresh because of what else is drawn on the screen.
#import <Cocoa/Cocoa.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#import <CoreVideo/CoreVideo.h>
#import <os/lock.h>
#import <libproc.h>
#import <mach/mach_time.h>
#import <pthread/qos.h>
#import <stdatomic.h>
#import <sys/event.h>
#import <sys/resource.h>

#define MAXF 60000

typedef struct
{
	double start;    // the frame began: input would be read here
	double shown;    // on the screen (the drawable's presentedTime); 0 when never shown
	double handler;  // the presented handler ran; 0 when it never did
	double gpu;      // GPU seconds of the frame's command buffer
	double ready;    // from the frame's start until the GPU finished it
	double acquire;  // blocked taking a drawable
	double waited;   // blocked for the screen, for the link, or asleep for the frame's time
	double cb;       // link: the update arrived
	double target;   // link: the update's targetTimestamp
	double target_p; // link: the update's targetPresentationTimestamp
	int presented;   // given to the screen
	int part;        // hide: 0 before, 1 while hidden, 2 after
	double handed;   // handed over: just before the command buffer was committed
	double done;     // the GPU finished it
	double vbl;      // the last refresh the CVDisplayLink saw when it was handed over, and the period
	double vper;
	double goal;     // scan: when it should reach the screen
	double sched;    // hold=2: the present-only command buffer was scheduled, its GPU began and ended
	double sgpu0, sgpu1;
} frame_t;

enum { QUEUE, LATE, WAIT, WAITQ, LINK, LINKTHREAD, TIMER, NEXT, SCAN };

static frame_t F[MAXF];
static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static CAMetalLayer *layer;
static id<MTLRenderPipelineState> pipeline;
static id<MTLTexture> offscreen;
static _Atomic int queued;
static dispatch_semaphore_t shown_sem, update_sem;
static int mode = QUEUE, opt_gpu = 100, opt_latency = 2, opt_drawables = 3, opt_sync = 1, opt_hide;
static double opt_cpu = 2.0, opt_secs = 8.0, opt_delay = 0.0, opt_fps = 100.0;
static double opt_flip = -0.5, opt_budget = 6.0, opt_lead = 0.0, opt_offset = 0.0;
static int opt_at, opt_hold = 1, opt_qos;
static const char *opt_dump;

// the screen's refreshes, from a CVDisplayLink: its callback comes once a refresh with the time of
// the one that just began (CVTimeStamp hostTime, the same clock as CACurrentMediaTime)
static os_unfair_lock vbl_lock = OS_UNFAIR_LOCK_INIT;
static double vbl_last, vbl_period;
static int vbl_count;
static NSString *const kLinkMode = @"PacingProbeLink";
static mach_timebase_info_data_t tb;

// the link's update, and when it came
static NSLock *update_lock;
static CAMetalDisplayLinkUpdate *pending;
static double pending_time;
static int updates, updates_dropped;

static const char *shader_src =
	"#include <metal_stdlib>\n"
	"using namespace metal;\n"
	"struct V { float4 pos [[position]]; float2 uv; };\n"
	"vertex V vs( uint vid [[vertex_id]] ) {\n"
	"	float2 p = float2(( vid << 1 ) & 2, vid & 2 );\n"
	"	V o; o.pos = float4( p * 2.0 - 1.0, 0.0, 1.0 ); o.uv = p; return o; }\n"
	"fragment float4 fs( V in [[stage_in]], constant float4 &u [[buffer(0)]] ) {\n"
	"	float acc = 0.0; int n = int( u.y );\n"
	"	for( int i = 0; i < n; i++ ) acc += sin( in.uv.x * 6.283 + float( i ) * 0.37 + u.x ) * cos( in.uv.y * 3.1 + float( i ));\n"
	"	float bar = step( fract( u.x / 120.0 ), in.uv.x ) ;\n"
	"	return float4( bar * 0.6, 0.5 + 0.5 * sin( acc * 0.01 ), in.uv.y * 0.5, 1.0 ); }\n";

static uint64_t ticks( double seconds ) { return (uint64_t)( seconds * 1e9 ) * tb.denom / tb.numer; }
static double seconds_of( uint64_t t ) { return (double)t * tb.numer / tb.denom / 1e9; }

static CVReturn vbl_callback( CVDisplayLinkRef l, const CVTimeStamp *now, const CVTimeStamp *out, CVOptionFlags in_flags,
	CVOptionFlags *out_flags, void *ctx )
{
	double t = seconds_of( now->hostTime );
	double p = now->videoTimeScale ? (double)now->videoRefreshPeriod / now->videoTimeScale : 0.0;

	os_unfair_lock_lock( &vbl_lock );
	vbl_last = t;
	if( p > 0.0 )
		vbl_period = p;
	vbl_count++;
	os_unfair_lock_unlock( &vbl_lock );
	return kCVReturnSuccess;
}

// the last refresh and the period; 0 when the link hasn't run yet
static double vbl_read( double *period )
{
	os_unfair_lock_lock( &vbl_lock );
	double t = vbl_last;
	*period = vbl_period;
	os_unfair_lock_unlock( &vbl_lock );
	return t;
}

static void spin_ms( double ms )
{
	double end = CACurrentMediaTime() + ms / 1e3;

	while( CACurrentMediaTime() < end )
		;
}

enum { S_NANOSLEEP, S_WAIT_UNTIL, S_KEVENT_CRITICAL };
static int kq = -1;

// sleeps until a mach time with the given call
static void sleep_until( int how, uint64_t deadline )
{
	uint64_t now = mach_absolute_time();

	if( deadline <= now )
		return;
	if( how == S_NANOSLEEP )
	{
		uint64_t ns = ( deadline - now ) * tb.numer / tb.denom;
		struct timespec ts = { ns / 1000000000ull, ns % 1000000000ull };

		nanosleep( &ts, NULL );
	}
	else if( how == S_WAIT_UNTIL )
		mach_wait_until( deadline );
	else
	{
		struct kevent64_s ev, out;

		// a timer macOS may not put off to save power (kqueue(2), NOTE_CRITICAL)
		EV_SET64( &ev, 1, EVFILT_TIMER, EV_ADD | EV_ONESHOT, NOTE_MACHTIME | NOTE_ABSOLUTE | NOTE_CRITICAL, deadline, 0, 0, 0 );
		kevent64( kq, &ev, 1, &out, 1, 0, NULL );
	}
}

// what a frame limiter would do: sleep until 0.3 ms before the time, then check the clock
static void wait_for( uint64_t deadline )
{
	sleep_until( S_KEVENT_CRITICAL, deadline - ticks( 0.0003 ));
	while( mach_absolute_time() < deadline )
		;
}

static void pump( void )
{
	NSEvent *e;

	while(( e = [NSApp nextEventMatchingMask:NSEventMaskAny untilDate:nil inMode:NSDefaultRunLoopMode dequeue:YES] ))
		[NSApp sendEvent:e];
}

@interface Probe : NSObject <CAMetalDisplayLinkDelegate>
@end

@implementation Probe
- (void)metalDisplayLink:(CAMetalDisplayLink *)link needsUpdate:(CAMetalDisplayLinkUpdate *)update
{
	[update_lock lock];
	if( pending )
		updates_dropped++; // the loop didn't take the last one in time
	pending = update;
	pending_time = CACurrentMediaTime();
	updates++;
	[update_lock unlock];
	if( mode == LINKTHREAD )
		dispatch_semaphore_signal( update_sem );
	else
		CFRunLoopStop( CFRunLoopGetCurrent( ));
}
@end

static id<MTLCommandBuffer> encode( id<MTLTexture> target, int i )
{
	id<MTLCommandBuffer> cmd = [queue commandBuffer];
	MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
	float u[4] = { (float)i, (float)opt_gpu, 0.0f, 0.0f };

	rp.colorAttachments[0].texture = target;
	rp.colorAttachments[0].loadAction = MTLLoadActionDontCare;
	rp.colorAttachments[0].storeAction = MTLStoreActionStore;
	id<MTLRenderCommandEncoder> enc = [cmd renderCommandEncoderWithDescriptor:rp];
	[enc setRenderPipelineState:pipeline];
	[enc setFragmentBytes:u length:sizeof( u ) atIndex:0];
	[enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
	[enc endEncoding];
	return cmd;
}

static void commit( id<MTLCommandBuffer> cmd, id<CAMetalDrawable> d, int i )
{
	if( d )
	{
		F[i].presented = 1;
		atomic_fetch_add( &queued, 1 );
		[d addPresentedHandler:^( id<MTLDrawable> dd ) {
			F[i].shown = dd.presentedTime;
			F[i].handler = CACurrentMediaTime();
			atomic_fetch_sub( &queued, 1 );
			dispatch_semaphore_signal( shown_sem );
		}];
		if( opt_at && !opt_hold && F[i].goal > 0.0 )
			[cmd presentDrawable:d atTime:F[i].goal];
		else
			[cmd presentDrawable:d];
	}
	[cmd addCompletedHandler:^( id<MTLCommandBuffer> b ) {
		F[i].gpu = b.GPUEndTime - b.GPUStartTime;
		F[i].ready = b.GPUEndTime - F[i].start;
		F[i].done = b.GPUEndTime;
	}];
	F[i].handed = CACurrentMediaTime();
	F[i].vbl = vbl_read( &F[i].vper );
	[cmd commit];
}

static int cmp( const void *a, const void *b )
{
	double x = *(const double *)a, y = *(const double *)b;

	return ( x > y ) - ( x < y );
}

static double pct( double *v, int n, double p )
{
	return n ? v[(int)(( n - 1 ) * p )] : 0.0;
}

static double mean( double *v, int n )
{
	double s = 0.0;

	for( int i = 0; i < n; i++ )
		s += v[i];
	return n ? s / n : 0.0;
}

// frames first..n-1
static void report( const char *title, int first, int n, double refresh )
{
	static double shown[MAXF], delay[MAXF], gaps[MAXF], phase[MAXF], ready[MAXF], longest[MAXF];
	int ns = 0, nd = 0, ng = 0, np = 0, nr = 0, missed = 0, unshown = 0, nl = 0, handlers = 0, zero = 0, presented = 0, late = 0;
	double gpu = 0.0, waited = 0.0, acquire = 0.0, hlate = 0.0, lead_t = 0.0, lead_p = 0.0, err_p = 0.0, err_p_max = 0.0, frame_max = 0.0;

	if( n - first < 5 )
	{
		printf( "%stoo few frames (%d)\n", title, n - first );
		return;
	}
	for( int i = first; i < n; i++ )
	{
		gpu += F[i].gpu;
		waited += F[i].waited;
		acquire += F[i].acquire;
		if( F[i].ready > 0.0 )
			ready[nr++] = F[i].ready;
		if( i > first && F[i].start - F[i - 1].start > frame_max )
			frame_max = F[i].start - F[i - 1].start;
		presented += F[i].presented;
		if( F[i].handler > 0.0 )
		{
			handlers++;
			if( F[i].shown <= 0.0 )
				zero++;
		}
		if( F[i].shown <= 0.0 )
		{
			unshown++;
			continue;
		}
		shown[ns++] = F[i].shown;
		delay[nd++] = F[i].shown - F[i].start;
		hlate += F[i].handler - F[i].shown;
		if( F[i].cb > 0.0 )
		{
			double e = F[i].shown - F[i].target_p;

			lead_t += F[i].target - F[i].cb;
			lead_p += F[i].target_p - F[i].cb;
			err_p += e;
			if( fabs( e ) > fabs( err_p_max ))
				err_p_max = e;
			nl++;
		}
	}
	qsort( shown, ns, sizeof( double ), cmp );
	for( int i = 1; i < ns; i++ )
		gaps[ng++] = shown[i] - shown[i - 1];
	memcpy( longest, gaps, ng * sizeof( double ));
	qsort( gaps, ng, sizeof( double ), cmp );
	double T = 1.0 / refresh;
	for( int i = 0; i < ng; i++ )
	{
		int k = (int)( gaps[i] / T + 0.5 );

		if( k > 1 )
			missed += k - 1;
	}
	// where in the refresh the frames began: time since the last refresh that showed a frame
	for( int i = first; i < n; i++ )
	{
		int lo = 0, hi = ns - 1, j = -1;

		while( lo <= hi )
		{
			int mid = ( lo + hi ) / 2;

			if( shown[mid] <= F[i].start )
				j = mid, lo = mid + 1;
			else
				hi = mid - 1;
		}
		if( j >= 0 )
			phase[np++] = fmod( F[i].start - shown[j], T );
	}
	qsort( delay, nd, sizeof( double ), cmp );
	qsort( phase, np, sizeof( double ), cmp );
	qsort( ready, nr, sizeof( double ), cmp );
	// frames shown a refresh or more later than most
	for( int i = 0; i < nd; i++ )
	{
		if( delay[i] > pct( delay, nd, 0.5 ) + 0.5 * T )
			late++;
	}

	double span = F[n - 1].start - F[first].start, m = n - first;

	printf( "%sloop %.1f fps, shown %.1f fps on a %.0f Hz screen, %d refreshes without a new frame of %d (%.1f%%), %d of %d frames not shown\n",
		title, ( m - 1 ) / span, ns > 1 ? ( ns - 1 ) / ( shown[ns - 1] - shown[0] ) : 0.0, refresh, missed, ng + missed,
		( ng + missed ) ? missed * 100.0 / ( ng + missed ) : 0.0, unshown, (int)m );
	printf( "  on screen after the frame began: mean %.1f, median %.1f, 95%% %.1f, worst %.1f ms (median %.2f refreshes); %d frames a refresh late\n",
		mean( delay, nd ) * 1e3, pct( delay, nd, 0.5 ) * 1e3, pct( delay, nd, 0.95 ) * 1e3, pct( delay, nd, 1.0 ) * 1e3,
		pct( delay, nd, 0.5 ) / T, late );
	printf( "  a frame: GPU %.2f ms; done on the GPU %.1f ms after it began (median; 95%% %.1f, worst %.1f); blocked %.2f ms for a drawable, %.2f ms waiting; longest frame %.1f ms\n",
		gpu / m * 1e3, pct( ready, nr, 0.5 ) * 1e3, pct( ready, nr, 0.95 ) * 1e3, pct( ready, nr, 1.0 ) * 1e3,
		acquire / m * 1e3, waited / m * 1e3, frame_max * 1e3 );
	printf( "  presented handlers: %d of %d presented frames, %d of them never shown, %.2f ms after the frame showed; frames began %.1f ms (median; 5%% %.1f, 95%% %.1f) after a refresh\n",
		handlers, presented, zero, ns ? hlate / ns * 1e3 : 0.0, pct( phase, np, 0.5 ) * 1e3, pct( phase, np, 0.05 ) * 1e3, pct( phase, np, 0.95 ) * 1e3 );
	// where in the refresh frames reached the screen (0: as a refresh began, negative: before it),
	// from handing them over to the screen, and with scan how far from their goal
	{
		static double ph[MAXF], hs[MAXF], gs[MAXF];
		int nph = 0, nhs = 0, ngs = 0, near = 0;

		for( int i = first; i < n; i++ )
		{
			if( F[i].shown <= 0.0 )
				continue;
			if( F[i].handed > 0.0 )
				hs[nhs++] = F[i].shown - F[i].handed;
			if( F[i].goal > 0.0 )
				gs[ngs++] = F[i].shown - F[i].goal;
			if( F[i].vbl > 0.0 && F[i].vper > 0.0 )
			{
				double p = fmod( F[i].shown - F[i].vbl - opt_offset / 1e3, F[i].vper );

				if( p < 0.0 )
					p += F[i].vper;
				if( p > F[i].vper / 2 )
					p -= F[i].vper;
				ph[nph++] = p;
				near += fabs( p ) < 0.0005;
			}
		}
		qsort( ph, nph, sizeof( double ), cmp );
		qsort( hs, nhs, sizeof( double ), cmp );
		qsort( gs, ngs, sizeof( double ), cmp );
		if( nph )
			printf( "  reached the screen %.2f ms from a refresh (median; 5%% %.2f, 95%% %.2f), %d of %d within 0.5 ms of one\n",
				pct( ph, nph, 0.5 ) * 1e3, pct( ph, nph, 0.05 ) * 1e3, pct( ph, nph, 0.95 ) * 1e3, near, nph );
		if( nhs )
			printf( "  from handing over to the screen: %.2f ms (median; 5%% %.2f, 95%% %.2f)\n",
				pct( hs, nhs, 0.5 ) * 1e3, pct( hs, nhs, 0.05 ) * 1e3, pct( hs, nhs, 0.95 ) * 1e3 );
		if( ngs )
			printf( "  scan: on screen %.2f ms after the goal (median; 5%% %.2f, 95%% %.2f, worst %.2f)\n",
				pct( gs, ngs, 0.5 ) * 1e3, pct( gs, ngs, 0.05 ) * 1e3, pct( gs, ngs, 0.95 ) * 1e3, pct( gs, ngs, 1.0 ) * 1e3 );
	}
	if( nl )
		printf( "  link: %d updates, %d not taken in time; update to its targetTimestamp %.2f ms, to its targetPresentationTimestamp %.2f ms (%.2f refreshes); shown %.2f ms after that on average, worst %.2f ms\n",
			updates, updates_dropped, lead_t / nl * 1e3, lead_p / nl * 1e3, lead_p / nl / T, err_p / nl * 1e3, err_p_max * 1e3 );
	fflush( stdout );
}

// how late the main thread of this program wakes from a sleep
static void timer_test( void )
{
	static const char *names[] = { "nanosleep", "mach_wait_until", "kevent NOTE_CRITICAL" };
	static const double sleeps[] = { 1.0, 9.0 };
	static double late[400];

	for( int how = 0; how < 3; how++ )
	{
		for( int s = 0; s < 2; s++ )
		{
			int n = 300;

			for( int i = 0; i < n; i++ )
			{
				pump();
				spin_ms( 1.0 );
				uint64_t deadline = mach_absolute_time() + ticks( sleeps[s] / 1e3 );

				sleep_until( how, deadline );
				uint64_t woke = mach_absolute_time();

				late[i] = woke > deadline ? seconds_of( woke - deadline ) * 1e6 : -seconds_of( deadline - woke ) * 1e6;
			}
			qsort( late, n, sizeof( double ), cmp );
			printf( "%-22s sleep %4.1f ms: late by mean %7.1f, median %7.1f, 95%% %7.1f, 99%% %7.1f, worst %7.1f usec\n",
				names[how], sleeps[s], mean( late, n ), late[n / 2], late[n * 95 / 100], late[n * 99 / 100], late[n - 1] );
			fflush( stdout );
		}
	}
}

int main( int argc, char **argv )
{
	@autoreleasepool
	{
		int full = 0, w = 1280, h = 800, x = 120, y = 120;
		NSString *mode_name = @"queue";

		mach_timebase_info( &tb );
		kq = kqueue();
		for( int i = 1; i < argc; i++ )
		{
			NSString *a = @( argv[i] );
			NSArray<NSString *> *kv = [a componentsSeparatedByString:@"="];

			if( kv.count != 2 )
				continue;
			if( [kv[0] isEqual:@"mode"] ) mode_name = kv[1];
			else if( [kv[0] isEqual:@"cpu"] ) opt_cpu = kv[1].doubleValue;
			else if( [kv[0] isEqual:@"gpu"] ) opt_gpu = kv[1].intValue;
			else if( [kv[0] isEqual:@"secs"] ) opt_secs = kv[1].doubleValue;
			else if( [kv[0] isEqual:@"latency"] ) opt_latency = kv[1].intValue;
			else if( [kv[0] isEqual:@"drawables"] ) opt_drawables = kv[1].intValue;
			else if( [kv[0] isEqual:@"delay"] ) opt_delay = kv[1].doubleValue;
			else if( [kv[0] isEqual:@"sync"] ) opt_sync = kv[1].intValue;
			else if( [kv[0] isEqual:@"fps"] ) opt_fps = kv[1].doubleValue;
			else if( [kv[0] isEqual:@"hide"] ) opt_hide = kv[1].intValue;
			else if( [kv[0] isEqual:@"full"] ) full = kv[1].intValue;
			else if( [kv[0] isEqual:@"w"] ) w = kv[1].intValue;
			else if( [kv[0] isEqual:@"h"] ) h = kv[1].intValue;
			else if( [kv[0] isEqual:@"x"] ) x = kv[1].intValue;
			else if( [kv[0] isEqual:@"y"] ) y = kv[1].intValue;
			else if( [kv[0] isEqual:@"flip"] ) opt_flip = kv[1].doubleValue;
			else if( [kv[0] isEqual:@"budget"] ) opt_budget = kv[1].doubleValue;
			else if( [kv[0] isEqual:@"at"] ) opt_at = kv[1].intValue;
			else if( [kv[0] isEqual:@"hold"] ) opt_hold = kv[1].intValue;
			else if( [kv[0] isEqual:@"lead"] ) opt_lead = kv[1].doubleValue;
			else if( [kv[0] isEqual:@"offset"] ) opt_offset = kv[1].doubleValue;
			else if( [kv[0] isEqual:@"qos"] ) opt_qos = kv[1].intValue;
			else if( [kv[0] isEqual:@"dump"] ) opt_dump = strdup( kv[1].UTF8String );
		}
		NSArray *names = @[ @"queue", @"late", @"wait", @"waitq", @"link", @"linkthread", @"timer", @"next", @"scan" ];
		NSUInteger mi = [names indexOfObject:mode_name];
		if( mi == NSNotFound )
		{
			fprintf( stderr, "unknown mode\n" );
			return 2;
		}
		mode = (int)mi;
		if( mode == SCAN )
			opt_sync = 0;
		if( !opt_sync && mode != QUEUE && mode != LATE && mode != SCAN )
		{
			fprintf( stderr, "sync=0 goes with mode=queue, late or scan\n" );
			return 2;
		}

		[NSApplication sharedApplication];
		[NSApp setActivationPolicy:NSApplicationActivationPolicyRegular];
		NSRect r = NSMakeRect( x, y, w, h );
		NSWindow *win = [[NSWindow alloc] initWithContentRect:r
			styleMask:NSWindowStyleMaskTitled | NSWindowStyleMaskClosable | NSWindowStyleMaskResizable | NSWindowStyleMaskMiniaturizable
			backing:NSBackingStoreBuffered defer:NO];
		NSView *view = [[NSView alloc] initWithFrame:r];
		NSWindow *cover = nil;

		device = MTLCreateSystemDefaultDevice();
		queue = [device newCommandQueue];
		layer = [CAMetalLayer layer];
		layer.device = device;
		layer.pixelFormat = MTLPixelFormatBGRA8Unorm;
		layer.framebufferOnly = NO;
		layer.opaque = YES;
		view.layer = layer;
		view.wantsLayer = YES;
		win.contentView = view;
		win.title = @"pacingprobe";
		win.collectionBehavior = NSWindowCollectionBehaviorFullScreenPrimary;
		[win makeKeyAndOrderFront:nil];
		[NSApp finishLaunching];
		[NSApp activateIgnoringOtherApps:YES];
		pump();
		if( full )
		{
			[win toggleFullScreen:nil];
			// until the window is in full screen and its view covers the screen, then a little longer
			// for the animation to end
			for( double end = CACurrentMediaTime() + 8.0; CACurrentMediaTime() < end && !(( win.styleMask & NSWindowStyleMaskFullScreen ) &&
				NSEqualSizes( view.bounds.size, win.screen.frame.size )); )
			{
				pump();
				usleep( 10000 );
			}
			for( double end = CACurrentMediaTime() + 1.0; CACurrentMediaTime() < end; )
			{
				pump();
				usleep( 10000 );
			}
		}
		if( full && !NSEqualSizes( view.bounds.size, win.screen.frame.size ))
			printf( "NOT FULL SCREEN: the view is %.0fx%.0f points, the screen %.0fx%.0f\n", view.bounds.size.width,
				view.bounds.size.height, win.screen.frame.size.width, win.screen.frame.size.height );
		CGFloat scale = win.backingScaleFactor;
		CGSize px = CGSizeMake( view.bounds.size.width * scale, view.bounds.size.height * scale );
		layer.contentsScale = scale;
		layer.drawableSize = px;
		layer.displaySyncEnabled = opt_sync != 0;
		layer.maximumDrawableCount = opt_drawables;
		double refresh = win.screen.maximumFramesPerSecond;

		// the refreshes of the screen the window is on
		CVDisplayLinkRef vbl_link = NULL;
		if( CVDisplayLinkCreateWithActiveCGDisplays( &vbl_link ) == kCVReturnSuccess )
		{
			CGDirectDisplayID shown_on = [win.screen.deviceDescription[@"NSScreenNumber"] unsignedIntValue];

			CVDisplayLinkSetCurrentCGDisplay( vbl_link, shown_on );
			CVDisplayLinkSetOutputCallback( vbl_link, vbl_callback, NULL );
			CVDisplayLinkStart( vbl_link );
		}

		// how the system runs this program: the main thread's class, and at the end how much of its
		// work ran on the fast cores
		// qos=1: the main thread asks to be user-interactive, as a game's render thread may
		if( opt_qos )
			pthread_set_qos_class_self_np( QOS_CLASS_USER_INTERACTIVE, 0 );
		qos_class_t qos = qos_class_self();
		printf( "mode %s, %dx%d pixels, cpu %.1f ms, gpu loop %d, latency %d, drawables %d, delay %.1f ms%s%s; main thread %s\n", mode_name.UTF8String,
			(int)px.width, (int)px.height, opt_cpu, opt_gpu, opt_latency, opt_drawables, opt_delay, full ? ", full screen" : "",
			opt_sync ? "" : [NSString stringWithFormat:@", no vsync at %.0f fps", opt_fps].UTF8String,
			qos == QOS_CLASS_USER_INTERACTIVE ? "user-interactive" : qos == QOS_CLASS_USER_INITIATED ? "user-initiated" :
			qos == QOS_CLASS_DEFAULT ? "default" : qos == QOS_CLASS_UTILITY ? "utility" : qos == QOS_CLASS_BACKGROUND ? "background" : "unspecified" );

		if( mode == TIMER )
		{
			timer_test();
			return 0;
		}

		NSError *err = nil;
		id<MTLLibrary> lib = [device newLibraryWithSource:@( shader_src ) options:nil error:&err];
		if( !lib )
		{
			fprintf( stderr, "shader: %s\n", err.localizedDescription.UTF8String );
			return 1;
		}
		MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
		pd.vertexFunction = [lib newFunctionWithName:@"vs"];
		pd.fragmentFunction = [lib newFunctionWithName:@"fs"];
		pd.colorAttachments[0].pixelFormat = layer.pixelFormat;
		pipeline = [device newRenderPipelineStateWithDescriptor:pd error:&err];
		if( !pipeline )
		{
			fprintf( stderr, "pipeline: %s\n", err.localizedDescription.UTF8String );
			return 1;
		}
		MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:layer.pixelFormat
			width:(NSUInteger)px.width height:(NSUInteger)px.height mipmapped:NO];
		td.usage = MTLTextureUsageRenderTarget;
		td.storageMode = MTLStorageModePrivate;
		offscreen = [device newTextureWithDescriptor:td];

		shown_sem = dispatch_semaphore_create( 0 );
		update_sem = dispatch_semaphore_create( 0 );
		update_lock = [NSLock new];

		Probe *probe = [Probe new];
		CAMetalDisplayLink *link = nil;
		__block BOOL running = YES;

		if( mode == LINK || mode == LINKTHREAD )
		{
			link = [[CAMetalDisplayLink alloc] initWithMetalLayer:layer];
			link.delegate = probe;
			link.preferredFrameLatency = opt_latency;
			if( mode == LINK )
				[link addToRunLoop:NSRunLoop.mainRunLoop forMode:kLinkMode];
			else
			{
				NSThread *t = [[NSThread alloc] initWithBlock:^{
					[link addToRunLoop:NSRunLoop.currentRunLoop forMode:NSDefaultRunLoopMode];
					while( running )
						@autoreleasepool { [NSRunLoop.currentRunLoop runMode:NSDefaultRunLoopMode beforeDate:[NSDate dateWithTimeIntervalSinceNow:0.25]]; }
				}];
				t.qualityOfService = NSQualityOfServiceUserInteractive;
				[t start];
			}
		}

		int i = 0, timeouts = 0, part = 0, first[4] = { 0, 0, 0, 0 };
		double t_begin = CACurrentMediaTime();
		uint64_t next = mach_absolute_time();

		for( ; i < MAXF && CACurrentMediaTime() - t_begin < opt_secs; i++ )
		{
			@autoreleasepool
			{
				id<CAMetalDrawable> d = nil;
				id<MTLTexture> target = nil;
				double t0, t = CACurrentMediaTime() - t_begin;

				// the middle third with the window hidden
				if( opt_hide && part == 0 && t > opt_secs / 3 )
				{
					part = 1;
					first[1] = i;
					if( opt_hide == 1 )
						[win orderOut:nil];
					else if( opt_hide == 2 )
						[win miniaturize:nil];
					else
					{
						cover = [[NSWindow alloc] initWithContentRect:NSInsetRect( win.frame, -20, -20 )
							styleMask:NSWindowStyleMaskBorderless backing:NSBackingStoreBuffered defer:NO];
						cover.backgroundColor = NSColor.blackColor;
						cover.opaque = YES;
						cover.level = NSFloatingWindowLevel;
						[cover orderFront:nil];
					}
				}
				else if( opt_hide && part == 1 && t > opt_secs * 2 / 3 )
				{
					part = 2;
					first[2] = i;
					if( opt_hide == 1 )
						[win makeKeyAndOrderFront:nil];
					else if( opt_hide == 2 )
						[win deminiaturize:nil];
					else
					{
						[cover orderOut:nil];
						cover = nil;
					}
				}
				F[i].part = part;

				pump();
				if( mode == SCAN )
				{
					// the first refresh whose goal leaves the frame its budget from now, and never two
					// frames for one refresh
					static double last_goal;
					double per, v = vbl_read( &per ), now = CACurrentMediaTime(), goal;

					if( v <= 0.0 || per <= 0.0 )
					{
						usleep( 16000 );
						F[i].start = CACurrentMediaTime();
						continue;
					}
					goal = v + per + ( opt_offset + opt_flip ) / 1e3;
					while( goal - opt_budget / 1e3 < now || goal < last_goal + 0.5 * per )
						goal += per;
					last_goal = goal;
					wait_for( ticks( goal - opt_budget / 1e3 ));
					F[i].waited += CACurrentMediaTime() - now;
					F[i].goal = goal;
				}
				if( !opt_sync && mode != SCAN )
				{
					// the frame limiter: frames at a set rate
					t0 = CACurrentMediaTime();
					next += ticks( 1.0 / opt_fps );
					if( next < mach_absolute_time( ))
						next = mach_absolute_time();
					wait_for( next );
					F[i].waited += CACurrentMediaTime() - t0;
				}
				if( link )
				{
					CAMetalDisplayLinkUpdate *u = nil;

					t0 = CACurrentMediaTime();
					for( ;; )
					{
						[update_lock lock];
						u = pending;
						pending = nil;
						F[i].cb = pending_time;
						[update_lock unlock];
						if( u )
							break;
						if( mode == LINK )
							CFRunLoopRunInMode( (__bridge CFStringRef)kLinkMode, 0.25, true );
						else
							dispatch_semaphore_wait( update_sem, dispatch_time( DISPATCH_TIME_NOW, 250 * NSEC_PER_MSEC ));
						if( CACurrentMediaTime() - t0 > 1.0 )
						{
							timeouts++;
							break;
						}
					}
					F[i].waited += CACurrentMediaTime() - t0;
					if( !u )
					{
						F[i].start = CACurrentMediaTime();
						F[i].cb = 0.0;
						continue;
					}
					F[i].target = u.targetTimestamp;
					F[i].target_p = u.targetPresentationTimestamp;
					d = u.drawable;
				}
				if( mode == NEXT )
				{
					// the wait for a buffer comes before the frame starts and reads its input
					t0 = CACurrentMediaTime();
					d = [layer nextDrawable];
					F[i].waited += CACurrentMediaTime() - t0;
				}
				if( opt_delay > 0.0 && opt_sync && mode >= WAIT )
					sleep_until( S_KEVENT_CRITICAL, mach_absolute_time() + ticks( opt_delay / 1e3 ));

				F[i].start = CACurrentMediaTime();
				if(( mode == QUEUE || mode == WAITQ || mode == SCAN ) && ( opt_sync || atomic_load( &queued ) < ( mode == SCAN ? opt_drawables : 2 )))
				{
					t0 = CACurrentMediaTime();
					d = [layer nextDrawable];
					F[i].acquire += CACurrentMediaTime() - t0;
				}
				spin_ms( opt_cpu );

				if( mode == SCAN && opt_hold )
				{
					// drawn and finished first; the drawable is then presented by itself at its time,
					// so it reaches the screen when we choose, not whenever the GPU is done
					id<MTLCommandBuffer> draw = encode( d && opt_hold != 3 ? d.texture : offscreen, i );
					double hand = F[i].goal - opt_lead / 1e3;

					[draw commit];
					[draw waitUntilCompleted];
					F[i].gpu = draw.GPUEndTime - draw.GPUStartTime;
					F[i].ready = draw.GPUEndTime - F[i].start;
					F[i].done = draw.GPUEndTime;
					t0 = CACurrentMediaTime();
					if( t0 < hand )
						wait_for( ticks( hand ));
					F[i].waited += CACurrentMediaTime() - t0;
					if( d )
					{
						F[i].presented = 1;
						atomic_fetch_add( &queued, 1 );
						[d addPresentedHandler:^( id<MTLDrawable> dd ) {
							F[i].shown = dd.presentedTime;
							F[i].handler = CACurrentMediaTime();
							atomic_fetch_sub( &queued, 1 );
							dispatch_semaphore_signal( shown_sem );
						}];
						F[i].handed = CACurrentMediaTime();
						F[i].vbl = vbl_read( &F[i].vper );
						if( opt_hold >= 2 )
						{
							// a command buffer of its own with the present: with hold=3 the frame, drawn into
							// a texture of our own, is copied into the drawable first, so it has GPU work
							id<MTLCommandBuffer> show = [queue commandBuffer];

							if( opt_hold == 3 )
							{
								id<MTLBlitCommandEncoder> blit = [show blitCommandEncoder];

								[blit copyFromTexture:offscreen sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake( 0, 0, 0 )
									sourceSize:MTLSizeMake( MIN( offscreen.width, d.texture.width ), MIN( offscreen.height, d.texture.height ), 1 )
									toTexture:d.texture destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake( 0, 0, 0 )];
								[blit endEncoding];
							}
							[show presentDrawable:d];
							[show addScheduledHandler:^( id<MTLCommandBuffer> b ) { F[i].sched = CACurrentMediaTime(); }];
							[show addCompletedHandler:^( id<MTLCommandBuffer> b ) {
								F[i].sgpu0 = b.GPUStartTime;
								F[i].sgpu1 = b.GPUEndTime;
							}];
							[show commit];
						}
						else
							[d present];
					}
					continue;
				}

				target = d ? d.texture : offscreen;
				id<MTLCommandBuffer> cmd = encode( target, i );

				if(( mode == LATE || mode == WAIT ) && ( opt_sync || atomic_load( &queued ) < 2 ))
				{
					t0 = CACurrentMediaTime();
					d = [layer nextDrawable];
					F[i].acquire += CACurrentMediaTime() - t0;
					if( d )
					{
						id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];

						[blit copyFromTexture:offscreen sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake( 0, 0, 0 )
							sourceSize:MTLSizeMake( MIN( offscreen.width, d.texture.width ), MIN( offscreen.height, d.texture.height ), 1 )
							toTexture:d.texture destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake( 0, 0, 0 )];
						[blit endEncoding];
					}
				}
				commit( cmd, d, i );

				if( d && ( mode == WAIT || mode == WAITQ ))
				{
					t0 = CACurrentMediaTime();
					while( atomic_load( &queued ) >= opt_latency )
					{
						if( dispatch_semaphore_wait( shown_sem, dispatch_time( DISPATCH_TIME_NOW, 100 * NSEC_PER_MSEC )))
						{
							timeouts++;
							break;
						}
					}
					F[i].waited += CACurrentMediaTime() - t0;
				}
			}
		}
		running = NO;
		link.paused = YES;
		for( double end = CACurrentMediaTime() + 0.4; CACurrentMediaTime() < end; )
		{
			pump();
			usleep( 10000 );
		}
		if( vbl_link )
		{
			CVDisplayLinkStop( vbl_link );
			CVDisplayLinkRelease( vbl_link );
			printf( "refresh clock: %d refreshes seen\n", vbl_count );
		}
		if( opt_dump )
		{
			FILE *f = fopen( opt_dump, "w" );

			if( f )
			{
				// times in ms from the first frame's start; 0 when not known
				double t0 = F[0].start;
#define MS( x ) (( x ) > 0.0 ? (( x ) - t0 ) * 1e3 : 0.0 )
				fprintf( f, "frame start handed done shown refresh period goal sched gpu_start gpu_end\n" );
				for( int k = 0; k < i; k++ )
					fprintf( f, "%d %.3f %.3f %.3f %.3f %.3f %.4f %.3f %.3f %.3f %.3f\n", k, MS( F[k].start ), MS( F[k].handed ), MS( F[k].done ),
						MS( F[k].shown ), MS( F[k].vbl ), F[k].vper * 1e3, MS( F[k].goal ), MS( F[k].sched ), MS( F[k].sgpu0 ), MS( F[k].sgpu1 ));
#undef MS
				fclose( f );
			}
		}
		if( timeouts )
			printf( "waits that ran out (0.1 s for the screen, 1 s for the link): %d\n", timeouts );
		if( opt_hide )
		{
			first[3] = i - 5;
			report( "before:  ", first[0] + 30, first[1], refresh );
			report( "hidden:  ", first[1] + 5, first[2], refresh );
			report( "after:   ", first[2] + 5, first[3], refresh );
		}
		else
		{
			int f = 0;

			// leave out the first second and the last frames, whose handlers may not have run
			while( f < i && F[f].start < F[0].start + 1.0 )
				f++;
			report( "", f, i - 5, refresh );
		}

		struct rusage_info_v6 ri;

		if( proc_pid_rusage( getpid(), RUSAGE_INFO_V6, (rusage_info_t *)&ri ) == 0 && ri.ri_cycles )
			printf( "  the program: %.0f%% of its CPU cycles on the fast cores, %.2f W CPU energy\n", ri.ri_pcycles * 100.0 / ri.ri_cycles,
				ri.ri_energy_nj / 1e9 / ( CACurrentMediaTime() - t_begin ));
		[link invalidate];
	}
	return 0;
}
