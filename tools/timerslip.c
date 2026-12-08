// timerslip: how late a thread wakes from a sleep to a deadline on this Mac, by the call used, the
// length of the sleep and the thread's scheduling class. The numbers decide how the engine's frame
// limiter may sleep (../patches, Host_Autosleep). Uses one core lightly for about a minute.
//   clang -O2 -o timerslip timerslip.c
//   timerslip [work_ms]      work_ms: busy time before each sleep, like a frame's work (default 1.0)
// One line per case: the sleep asked for, then how late the wake-up was in microseconds (mean,
// median, 99th percentile, worst).
#include <errno.h>
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <mach/thread_policy.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/event.h>
#include <time.h>

static mach_timebase_info_data_t tb;

static uint64_t ns_to_ticks( uint64_t ns ) { return ns * tb.denom / tb.numer; }
static double ticks_to_us( uint64_t t ) { return (double)t * tb.numer / tb.denom / 1e3; }

static void busy( double ms )
{
	uint64_t end = mach_absolute_time() + ns_to_ticks( (uint64_t)( ms * 1e6 ));

	while( mach_absolute_time() < end )
		;
}

enum { M_NANOSLEEP, M_WAIT_UNTIL, M_KEVENT_CRITICAL, M_COUNT };
static const char *method_name[M_COUNT] = { "nanosleep", "mach_wait_until", "kevent NOTE_CRITICAL" };

static int kq;

// sleeps until the deadline (in ticks) with the given call
static void sleep_until( int method, uint64_t deadline )
{
	uint64_t now = mach_absolute_time();

	if( deadline <= now )
		return;

	switch( method )
	{
	case M_NANOSLEEP:
		{
			uint64_t ns = ( deadline - now ) * tb.numer / tb.denom;
			struct timespec ts = { ns / 1000000000ull, ns % 1000000000ull };

			nanosleep( &ts, NULL );
		}
		break;
	case M_WAIT_UNTIL:
		mach_wait_until( deadline );
		break;
	case M_KEVENT_CRITICAL:
		{
			struct kevent64_s ev, out;

			// a timer at an absolute mach time that the system may not put off to save power
			EV_SET64( &ev, 1, EVFILT_TIMER, EV_ADD | EV_ONESHOT, NOTE_MACHTIME | NOTE_ABSOLUTE | NOTE_CRITICAL, deadline, 0, 0, 0 );
			kevent64( kq, &ev, 1, &out, 1, 0, NULL );
		}
		break;
	}
}

static int cmp( const void *a, const void *b )
{
	double x = *(const double *)a, y = *(const double *)b;

	return ( x > y ) - ( x < y );
}

static void run( const char *cls, int method, double sleep_ms, double work_ms, int n )
{
	double *late = malloc( n * sizeof( *late )), sum = 0.0;

	for( int i = 0; i < n; i++ )
	{
		busy( work_ms );
		uint64_t deadline = mach_absolute_time() + ns_to_ticks( (uint64_t)( sleep_ms * 1e6 ));

		sleep_until( method, deadline );
		uint64_t woke = mach_absolute_time();

		late[i] = woke > deadline ? ticks_to_us( woke - deadline ) : -ticks_to_us( deadline - woke );
		sum += late[i];
	}
	qsort( late, n, sizeof( *late ), cmp );
	printf( "%-16s %-22s sleep %5.1f ms: late by mean %7.1f, median %7.1f, 99%% %7.1f, worst %7.1f usec\n",
		cls, method_name[method], sleep_ms, sum / n, late[n / 2], late[n * 99 / 100], late[n - 1] );
	fflush( stdout );
	free( late );
}

static void run_class( const char *cls, double work_ms )
{
	static const double sleeps[] = { 0.1, 1.0, 4.0, 9.0 };

	for( int m = 0; m < M_COUNT; m++ )
		for( unsigned s = 0; s < sizeof( sleeps ) / sizeof( sleeps[0] ); s++ )
			run( cls, m, sleeps[s], work_ms, sleeps[s] >= 4.0 ? 250 : 500 );
}

static void *as_user_interactive( void *arg )
{
	pthread_set_qos_class_self_np( QOS_CLASS_USER_INTERACTIVE, 0 );
	run_class( "user-interactive", *(double *)arg );
	return NULL;
}

static void *as_realtime( void *arg )
{
	// Apple's TN2169 "High Precision Timers in iOS / OS X": a thread in the real-time class
	thread_time_constraint_policy_data_t p = {
		.period = (uint32_t)ns_to_ticks( 10000000 ), .computation = (uint32_t)ns_to_ticks( 2000000 ),
		.constraint = (uint32_t)ns_to_ticks( 5000000 ), .preemptible = 1 };

	if( thread_policy_set( mach_thread_self(), THREAD_TIME_CONSTRAINT_POLICY, (thread_policy_t)&p,
		THREAD_TIME_CONSTRAINT_POLICY_COUNT ) != KERN_SUCCESS )
		printf( "real-time class refused\n" );
	run_class( "real-time", *(double *)arg );
	return NULL;
}

int main( int argc, char **argv )
{
	double work_ms = argc > 1 ? atof( argv[1] ) : 1.0;
	pthread_t t;

	mach_timebase_info( &tb );
	kq = kqueue();
	printf( "work before each sleep: %.1f ms\n", work_ms );

	// the main thread as the shell started it (a game started by Finder runs its main thread as
	// user-interactive)
	run_class( "as started", work_ms );
	pthread_create( &t, NULL, as_user_interactive, &work_ms );
	pthread_join( t, NULL );
	pthread_create( &t, NULL, as_realtime, &work_ms );
	pthread_join( t, NULL );
	return 0;
}
