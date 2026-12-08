// socpower.c - the power the chip itself reports for its CPU and GPU over a span of time, in
// watts, from the "Energy Model" counters of IOReport. These are the counters powermetrics
// prints; reading them this way needs no sudo (macmon and socpowerbud read them the same way).
// The numbers are for the whole Mac, not one program: the CPU's includes everything else that
// runs, the GPU's little besides the game and the window server.
//
//   clang -O2 -o socpower socpower.c -framework CoreFoundation -lIOReport
//   socpower <seconds>
#include <CoreFoundation/CoreFoundation.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

// IOReport has no public header
typedef struct IOReportSubscription *IOReportSubscriptionRef;
extern CFDictionaryRef IOReportCopyChannelsInGroup( CFStringRef group, CFStringRef subgroup, uint64_t a, uint64_t b, uint64_t c );
extern IOReportSubscriptionRef IOReportCreateSubscription( void *a, CFMutableDictionaryRef channels, CFMutableDictionaryRef *subscribed, uint64_t b, CFTypeRef c );
extern CFDictionaryRef IOReportCreateSamples( IOReportSubscriptionRef sub, CFMutableDictionaryRef subscribed, CFTypeRef a );
extern CFDictionaryRef IOReportCreateSamplesDelta( CFDictionaryRef before, CFDictionaryRef after, CFTypeRef a );
extern CFStringRef IOReportChannelGetChannelName( CFDictionaryRef channel );
extern CFStringRef IOReportChannelGetUnitLabel( CFDictionaryRef channel );
extern int64_t IOReportSimpleGetIntegerValue( CFDictionaryRef channel, int32_t index );

static int ends_with( const char *s, const char *end )
{
	size_t n = strlen( s ), m = strlen( end );

	return n >= m && !strcmp( s + n - m, end );
}

int main( int argc, char **argv )
{
	double secs = argc > 1 ? atof( argv[1] ) : 5.0, cpu = 0.0, gpu = 0.0;
	CFDictionaryRef all = IOReportCopyChannelsInGroup( CFSTR( "Energy Model" ), NULL, 0, 0, 0 );
	CFMutableDictionaryRef channels, subscribed = NULL;
	IOReportSubscriptionRef sub;
	char rest[1024] = "";

	if( !all )
	{
		fprintf( stderr, "socpower: no Energy Model counters\n" );
		return 1;
	}
	channels = CFDictionaryCreateMutableCopy( kCFAllocatorDefault, 0, all );
	sub = IOReportCreateSubscription( NULL, channels, &subscribed, 0, NULL );
	if( !sub )
	{
		fprintf( stderr, "socpower: no subscription\n" );
		return 1;
	}

	CFDictionaryRef before = IOReportCreateSamples( sub, subscribed, NULL );
	uint64_t t0 = clock_gettime_nsec_np( CLOCK_UPTIME_RAW );
	usleep( (useconds_t)( secs * 1e6 ));
	CFDictionaryRef after = IOReportCreateSamples( sub, subscribed, NULL );
	double dt = ( clock_gettime_nsec_np( CLOCK_UPTIME_RAW ) - t0 ) / 1e9;
	CFDictionaryRef delta = before && after ? IOReportCreateSamplesDelta( before, after, NULL ) : NULL;
	CFArrayRef list = delta ? CFDictionaryGetValue( delta, CFSTR( "IOReportChannels" )) : NULL;

	if( !list )
	{
		fprintf( stderr, "socpower: no samples\n" );
		return 1;
	}
	for( CFIndex i = 0; i < CFArrayGetCount( list ); i++ )
	{
		CFDictionaryRef c = CFArrayGetValueAtIndex( list, i );
		CFStringRef name = IOReportChannelGetChannelName( c ), unit = IOReportChannelGetUnitLabel( c );
		char n[128] = "", u[32] = "";
		double scale, watts;

		if( !name || !unit || !CFStringGetCString( name, n, sizeof( n ), kCFStringEncodingUTF8 )
			|| !CFStringGetCString( unit, u, sizeof( u ), kCFStringEncodingUTF8 ))
			continue;
		if( argc > 2 ) // any second argument: every counter as it is, to see what a chip has
			printf( "%s [%s] %lld\n", n, u, (long long)IOReportSimpleGetIntegerValue( c, 0 ));
		// the unit label comes padded with spaces
		if( strstr( u, "mJ" )) scale = 1e-3;
		else if( strstr( u, "uJ" )) scale = 1e-6;
		else if( strstr( u, "nJ" )) scale = 1e-9;
		else continue;
		watts = IOReportSimpleGetIntegerValue( c, 0 ) * scale / dt;
		if( ends_with( n, "CPU Energy" ))
			cpu += watts;
		else if( ends_with( n, "GPU Energy" ))
			gpu += watts;
		// the parts of those two (cores, clusters) are left out
		else if( watts >= 0.05 && !strstr( n, "CPU" ) && !strstr( n, "GPU" ) && !strstr( n, "CPM" ) && !strstr( n, "DTL" )
			&& strlen( rest ) < sizeof( rest ) - 160 )
			snprintf( rest + strlen( rest ), sizeof( rest ) - strlen( rest ), ", %s %.2f", n, watts );
	}
	// an M5 with macOS 27 gives only the GPU's counter to a program without root: the others read 0
	printf( "the chip over %.0f s: GPU %.2f W", dt, gpu );
	if( cpu > 0.0 )
		printf( ", CPU %.2f W", cpu );
	if( rest[0] )
		printf( "; other counters above 0.05 W:%s", rest + 1 );
	printf( "\n" );
	return 0;
}
