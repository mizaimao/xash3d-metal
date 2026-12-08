// proccost <pid>: one line with what macOS has counted for a process so far: CPU energy, instructions, CPU time, GPU time, and how much of it ran on the fast (P) cores
// and how often the process woke up (the columns are listed at the printf).
// These are the process's own counts, so other programs running at the same time barely change
// them, unlike the whole Mac's power. No sudo needed for your own processes.
//   CPU: proc_pid_rusage( RUSAGE_INFO_V6 )
//   GPU: the "accumulatedGPUTime" of the process's GPU clients in the I/O Registry (what Activity
//        Monitor's GPU Time column shows)
#include <libproc.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOKitLib.h>
#include <mach/mach_time.h>

static unsigned long long gpu_time( int pid )
{
	char creator[64];
	unsigned long long total = 0;
	io_iterator_t it;
	io_object_t obj;

	snprintf( creator, sizeof( creator ), "pid %d,", pid );
	if( IOServiceGetMatchingServices( kIOMainPortDefault, IOServiceMatching( "IOAccelerator" ), &it ) != KERN_SUCCESS )
		return 0;
	while(( obj = IOIteratorNext( it )))
	{
		io_iterator_t kids;
		io_object_t kid;

		if( IORegistryEntryGetChildIterator( obj, kIOServicePlane, &kids ) == KERN_SUCCESS )
		{
			while(( kid = IOIteratorNext( kids )))
			{
				CFStringRef who = IORegistryEntryCreateCFProperty( kid, CFSTR( "IOUserClientCreator" ), NULL, 0 );
				char buf[128] = "";

				if( who && CFGetTypeID( who ) == CFStringGetTypeID())
					CFStringGetCString( who, buf, sizeof( buf ), kCFStringEncodingUTF8 );
				if( strncmp( buf, creator, strlen( creator )) == 0 )
				{
					CFArrayRef usage = IORegistryEntryCreateCFProperty( kid, CFSTR( "AppUsage" ), NULL, 0 );

					if( usage && CFGetTypeID( usage ) == CFArrayGetTypeID())
					{
						for( CFIndex i = 0; i < CFArrayGetCount( usage ); i++ )
						{
							CFDictionaryRef d = CFArrayGetValueAtIndex( usage, i );
							CFNumberRef n = CFGetTypeID( d ) == CFDictionaryGetTypeID() ?
								CFDictionaryGetValue( d, CFSTR( "accumulatedGPUTime" )) : NULL;
							long long v = 0;

							if( n && CFNumberGetValue( n, kCFNumberLongLongType, &v ) && v > 0 )
								total += (unsigned long long)v;
						}
					}
					if( usage )
						CFRelease( usage );
				}
				if( who )
					CFRelease( who );
				IOObjectRelease( kid );
			}
			IOObjectRelease( kids );
		}
		IOObjectRelease( obj );
	}
	IOObjectRelease( it );
	return total;
}

int main( int argc, char **argv )
{
	struct rusage_info_v6 ri;
	mach_timebase_info_data_t tb;
	int pid;

	if( argc != 2 || ( pid = atoi( argv[1] )) <= 0 )
	{
		fprintf( stderr, "usage: proccost <pid>\n" );
		return 2;
	}
	if( proc_pid_rusage( pid, RUSAGE_INFO_V6, (rusage_info_t *)&ri ) != 0 )
	{
		perror( "proc_pid_rusage" );
		return 1;
	}
	// the CPU times are in mach time units (ticks on Apple silicon)
	mach_timebase_info( &tb );
	// 1 CPU energy nJ, 2 instructions, 3 CPU time ns, 4 GPU time ns, 5 energy on the fast (P) cores nJ,
	// 6 instructions on the P cores, 7 cycles, 8 cycles on the P cores, 9 wakeups from timers and
	// interrupts, 10 wakeups of an idle CPU package
	printf( "%llu %llu %llu %llu %llu %llu %llu %llu %llu %llu\n", (unsigned long long)ri.ri_energy_nj,
		(unsigned long long)ri.ri_instructions, (unsigned long long)(( ri.ri_user_time + ri.ri_system_time ) * tb.numer / tb.denom ),
		gpu_time( pid ), (unsigned long long)ri.ri_penergy_nj, (unsigned long long)ri.ri_pinstructions,
		(unsigned long long)ri.ri_cycles, (unsigned long long)ri.ri_pcycles, (unsigned long long)ri.ri_interrupt_wkups,
		(unsigned long long)ri.ri_pkg_idle_wkups );
	return 0;
}
