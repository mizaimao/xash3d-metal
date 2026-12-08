// memfoot: how much memory a process uses, as Activity Monitor's Memory column counts it (the
// kernel's phys_footprint, which on Apple silicon includes what the GPU holds for it), and the
// most it has used since it started. Prints both in bytes.
//   clang -O2 -o memfoot memfoot.c
//   memfoot <pid>
#include <libproc.h>
#include <stdio.h>
#include <stdlib.h>

int main( int argc, char **argv )
{
	struct rusage_info_v6 ri;

	if( argc < 2 )
	{
		fprintf( stderr, "memfoot <pid>\n" );
		return 2;
	}
	if( proc_pid_rusage( atoi( argv[1] ), RUSAGE_INFO_V6, (rusage_info_t *)&ri ))
	{
		perror( "proc_pid_rusage" );
		return 1;
	}
	printf( "%llu %llu\n", ri.ri_phys_footprint, ri.ri_lifetime_max_phys_footprint );
	return 0;
}
