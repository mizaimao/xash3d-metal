/*
mtl_shim.m - fixed function OpenGL over Metal for ref_gl on macOS
xash3d-metal, after FWGS's ref/gl/gnm_shim for the PS4

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.
*/

// Implements the OpenGL 1.1 calls ref_gl makes, with Metal and no OpenGL below. ref_gl's map,
// model and effect code stays as it is; its state goes into a few Metal pipeline and depth states
// and two small uniform blocks for the shaders in mtl_shaders.metal.
//
// Draws are collected: one-vertex-at-a-time drawing (glBegin) and vertex arrays are copied into
// per-frame buffers as triangle, line or point lists, and draws in a row with the same state
// become one Metal draw. ref_gl sorts the world by texture, so a frame needs far fewer draws than
// glBegin/glEnd pairs.
//
// Textures are kept as RGBA, in shared memory, and updated in place. An update reaches frames the
// GPU hasn't finished yet (dynamic lightmaps a frame early at most).

#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>
#include <simd/simd.h>
#include <stdatomic.h>
#include <limits.h>
#include <dlfcn.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "xash3d_types.h"
#include "gl_export.h"
#include "mtl_shim.h"
// mtl_shaders.metal, made into a string by wscript
extern const char mtl_shader_source[];
// mtl_screen.m: the refresh period of the screen the view's window is on, 0 when it is on none
extern double MTL_ScreenPeriod( void *view );
extern int MTL_WindowVisible( void *view );
extern int MTL_MoveToNextScreen( void *view );

#ifndef GL_MIRRORED_REPEAT
#define GL_MIRRORED_REPEAT 0x8370
#endif
#ifndef GL_INCR_WRAP
#define GL_INCR_WRAP 0x8507
#endif
#ifndef GL_DECR_WRAP
#define GL_DECR_WRAP 0x8508
#endif
#ifndef GL_VIEWPORT
#define GL_VIEWPORT 0x0BA2
#endif
#ifndef GL_INVERT
#define GL_INVERT 0x150A
#endif
#ifndef GL_CURRENT_COLOR
#define GL_CURRENT_COLOR 0x0B00
#endif
#ifndef GL_DEPTH_RANGE
#define GL_DEPTH_RANGE 0x0B70
#endif
#ifndef GL_COLOR_CLEAR_VALUE
#define GL_COLOR_CLEAR_VALUE 0x0C22
#endif
#ifndef GL_RED_BITS
#define GL_RED_BITS 0x0D52
#define GL_GREEN_BITS 0x0D53
#define GL_BLUE_BITS 0x0D54
#define GL_ALPHA_BITS 0x0D55
#define GL_DEPTH_BITS 0x0D56
#define GL_STENCIL_BITS 0x0D57
#endif

extern void *objc_autoreleasePoolPush( void );
extern void objc_autoreleasePoolPop( void *pool );

#define MAX_UNITS      2
#define MAX_LEVELS     15
#define FRAMES         3            // frames the CPU may be ahead of the GPU
#define DRAWABLES      3            // the window's buffers; CAMetalLayer allows 2 or 3
#define LOST_AFTER     0.25         // s a frame given to the screen may go unreported, see pace_waiting
#define GIVEN_RING     8            // the times frames were given, see pace_waiting
#define VCHUNK         ( 1 << 17 )  // vertices in one buffer of the frame
#define ICHUNK         ( 1 << 19 )  // indices in one buffer of the frame
#define DEPTH_FORMAT   MTLPixelFormatDepth32Float_Stencil8
#define COLOR_FORMAT   MTLPixelFormatBGRA8Unorm

static void (*shim_log)( const char *fmt, ... );
#define LOG( ... ) do { if( shim_log ) shim_log( "Metal: " __VA_ARGS__ ); } while( 0 )

/*
==============================================================================

Types shared with the shaders, see mtl_shaders.metal

==============================================================================
*/
typedef struct
{
	float pos[3];
	float color[4];
	float tc[MAX_UNITS][2];
} vert_t;

typedef struct
{
	simd_float4x4 mvp;
	simd_float4 eyez;
	simd_float4x4 tex[MAX_UNITS];
	float point_size;
	uint32_t flags;
} vs_uniforms_t;

typedef struct
{
	int32_t mode;
	int32_t format;
	float scale;
	int32_t src0;
	simd_float4 env;
} tex_unit_t;

typedef struct
{
	tex_unit_t unit[MAX_UNITS];
	simd_float4 fog_color;
	float fog_start;
	float fog_end;
	float fog_density;
	int32_t fog_mode;
	int32_t alpha_func;
	float alpha_ref;
} fs_uniforms_t;

// what a texture's own format gives, see texenv() in the shader
enum
{
	TEXF_COLOR = 1,
	TEXF_ALPHA = 2,
	TEXF_INTENSITY = 4,
	TEXF_LUMINANCE = 8, // only for the upload, the shader doesn't look at it
};

static inline int imax( int a, int b ) { return a > b ? a : b; }
static inline int imin( int a, int b ) { return a < b ? a : b; }

/*
==============================================================================

State

==============================================================================
*/
typedef struct
{
	id<MTLTexture> tex;          // nil until the texture is first needed
	id<MTLSamplerState> sampler; // nil after a parameter changed
	int width, height, levels;   // of tex
	int format;                  // TEXF_ bits
	uint8_t *data[MAX_LEVELS];   // levels given before the texture was made, as RGBA
	int dw[MAX_LEVELS], dh[MAX_LEVELS];
	GLenum min_filter, mag_filter, wrap_s, wrap_t;
	float aniso;
	uint64_t used;               // cmd_serial of the newest command buffer that samples tex
} mtex_t;

// everything that changes how a draw comes out: a change starts a new Metal draw
typedef struct
{
	bool blend, alpha_test, depth_test, cull, fog, poly_offset, scissor_test, stencil_test;
	bool tex1d[MAX_UNITS], tex2d[MAX_UNITS];
	GLenum blend_src, blend_dst;
	GLenum depth_func;
	bool depth_mask;
	float depth_near, depth_far;
	bool color_mask[4];
	GLenum cull_face, front_face;
	GLenum polygon_mode;
	float offset_factor, offset_units;
	int viewport[4], scissor[4];
	GLenum alpha_func;
	float alpha_ref;
	GLenum fog_mode;
	float fog_density, fog_start, fog_end, fog_color[4];
	GLenum stencil_func;
	int stencil_ref;
	GLuint stencil_vmask, stencil_wmask;
	GLenum stencil_fail, stencil_zfail, stencil_zpass;
	GLenum env_mode[MAX_UNITS], combine_rgb[MAX_UNITS], src0_rgb[MAX_UNITS];
	float rgb_scale[MAX_UNITS], env_color[MAX_UNITS][4];
	GLuint bound[MAX_UNITS];
	float point_size;
	float mv[16], proj[16], texm[MAX_UNITS][16];
	bool tex_ident[MAX_UNITS];
} draw_state_t;

typedef struct
{
	bool enabled;
	GLint size;
	GLenum type;
	GLsizei stride;
	const uint8_t *ptr;
} array_t;

typedef struct
{
	NSMutableArray<id<MTLBuffer>> *bufs; // reused frame after frame
	int cur;                             // buffer in use
	size_t used;                         // elements used in it
	size_t elem;                         // element size
	size_t per;                          // elements in a buffer
} arena_t;

static draw_state_t gs;   // the current state
static bool dirty = true; // gs changed since the last Metal draw started

// state that doesn't change a draw by itself
static GLenum matrix_mode = GL_MODELVIEW;
static int active_unit, client_unit;
static float clear_color[4], clear_depth = 1.0f;
static int clear_stencil;
static int unpack_align = 4, pack_align = 4;
static float cur_color[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
static float cur_tc[MAX_UNITS][2];
static array_t va_vertex, va_color, va_tc[MAX_UNITS];
static bool viewport_set;

// glBegin .. glEnd
static vert_t *imm;
static int imm_count, imm_cap;
static GLenum imm_mode;
static bool in_begin;

// MTL_SHIM_STATS=1 in the environment: counts per frame in the console, every 500 frames
static bool stats_on;
static struct
{
	uint64_t frames, prims, draws, applies, verts;
	double wait, wait_gpu, wait_ahead, lead, last, cpu;
	uint64_t unshown, ahead, lost;
} stats;
static _Atomic uint64_t gpu_ns;
static double frame_begin;                    // when this frame's drawing started,
static double frame_waited;                   // and how long it then waited for the GPU and for a buffer of the window
static double frame_let_go;                   // with a buffer taken ahead: when it came (let_go), else 0

/*
Pacing with vsync

With vsync the screen takes one frame at each refresh, and the frames given to it wait their turn in
the window's buffers (drawables). nextDrawable waits while every buffer is in use, and that wait is
what holds the game to the screen's rate.

Where the wait sits in the frame decides how old the picture is. The engine's frame is: read the
player's input, run the game, draw, give the frame to the screen. A buffer taken when the drawing
starts puts the wait between the input and the picture. So with vsync the buffer for the next frame
is taken right after a frame is given to the screen (MTL_ShimEndFrame), before the engine reads the
input for it. RetroArch's Metal driver takes its drawable there by default (gfx/drivers/metal.m,
swapBuffers: "Acquire the next drawable after presentation ... nextDrawable will block if no
drawable is available ... which naturally paces us to the display refresh rate").

How many frames wait is the number of buffers, CAMetalLayer's maximumDrawableCount: "2 drawables
(double-buffer) caps vsync-off frame rate but minimizes latency; 3 drawables enable deeper
pipelining at one extra frame of latency per added drawable" (Apple's game porting toolkit,
game-porting-skills/skills/presenting-metal-drawables/SKILL.md). 3 is the layer's own number and
this renderer's. MTL_SHIM_BUFFERS=2 in the environment makes it 2, which leaves a frame one
refresh less to be finished in.

Measured in a window on a 60 Hz screen (M1 Max, macOS 26.7, a Counter-Strike demo with
vsync), from when a frame is let go to when it is on the screen, at 60 fps each: 59 to 62 ms
with the buffer taken when the drawing starts, 48 ms with it taken ahead and 3 buffers, 31 ms
with 2.

An earlier version held the next frame back by a count of the frames the screen had shown, kept
by the drawables' presented handlers. It came to the same delays as 3 and 2 buffers, and those
handlers "can occasionally stall" (MoltenVK, MVKImage.mm, presentCAMetalDrawable), so with vsync
nothing waits on them here.

A window no part of which is on a screen (on another Space, fully covered) takes no frames.
Measured with the game on macOS 26.7 (tools/cover.m over every screen for 15 s of a demo
with vsync): nextDrawable waits its full second once, then comes back at once with
nothing to wait for, and the game runs as fast as the engine's limiter lets it: 100 frames a
second in that demo, and Host_CalcFPS allows 1000 in a single-player game with vsync. wgpu takes no buffer for a window that isn't visible, from the
moment it has been visible once (wgpu-hal src/metal/surface.rs, "this avoids a 1-second hang in
nextDrawable()"; "Only drawables presented while the window was visible get stuck"). The same
here with vsync: those frames go into a target of our own, and the game sleeps a refresh
between them.

Frame delay (gl_frame_delay 1, the default)

macOS shows a frame two refreshes after the refresh in which it was given to the screen, also
with no frame waiting before it (held back until the one before was shown: still 32 ms from the
input to the screen, at 30 fps). With the buffer taken ahead the game is let go right after a
refresh, its frame is ready a few ms later and then waits for the refresh to end. RetroArch's
frame delay (gfx/video_driver.c, video_frame_delay, and its "Automatic Frame Delay") lets the game
go later in the refresh instead, so the input it reads is that much newer; NVIDIA's Reflex does
the same on the GPU's side, submitting frames "just in time". Measured on an M1 Max (60 Hz)
with a fixed delay (MTL_SHIM_DELAY=ms, for tests): 32 ms became 28 at 4 ms of delay and 24 at 7;
at 9 the frames, about 5 ms of work each, no longer made their refresh. With the automatic delay
below, a Counter-Strike demo on a MacBook Air (M5, 60 Hz) went from 33.0 to 27.6 ms with no more
late refreshes; on the M1 Max, whose frames vary more, it gained 0 to 1 ms.

So the delay follows the frames, as RetroArch's automatic mode does: the most time any of the
last FD_FRAMES frames took from being let go to the GPU's end, and a reserve of FD_RESERVE, must
fit before the next refresh. It is never more than 3/4 of a refresh, RetroArch's starting target.
With 4 ms of delay, frames done up to 17 ms after the refresh they were let go in still made the
next one, so the reserve is small. A frame shown a refresh late adds a ms to the reserve when the
game was held for it and it was done within the reserve or after (macOS shows about ten frames a
minute late with no delay; those don't count); after FD_HOLD seconds without one the reserve
shrinks back slowly. The refreshes are taken from the drawables' presentedTime, a screen period
apart; nothing waits on those handlers, a late one only leaves an older refresh to count on from.
*/
#define FD_FRAMES      60      // the frames the delay follows, a second at 60 Hz
#define FD_RESERVE     0.0015  // the least time left free before a refresh, in s
#define FD_HOLD        3.0     // s without a late frame before the reserve shrinks
#define FD_RECENT      16      // frames whose work the presented handler can look up

static bool frame_delay_on = true;            // gl_frame_delay
static double frame_delayed;                  // how long the game was held after the refresh, for this frame
static double frame_start = -1.0;             // when it was let go, from that refresh; -1: not known

#define PACE_TRACE     32      // frames remembered for MTL_SHIM_STATS

static pthread_mutex_t pace_lock = PTHREAD_MUTEX_INITIALIZER;
static struct
{
	// under pace_lock: the presented and completed handlers run on threads of Metal's
	uint64_t presented;  // frames given to the screen
	uint64_t shown;      // the newest of them the screen has shown or dropped
	double given_at[GIVEN_RING]; // when frame n was given to the screen, at n % GIVEN_RING
	// frame delay
	double refresh;              // the newest presentedTime: a refresh of the screen
	double fd_period;            // the screen's period when the last frame ended
	double fd_work[FD_FRAMES];   // from letting the game go to the GPU's end, of the last frames
	uint64_t fd_works;           // frames written into fd_work
	uint64_t fd_recent_n[FD_RECENT]; // of the frame n: n, and its time as in fd_work
	double fd_recent_work[FD_RECENT];
	double fd_reserve;           // FD_RESERVE and what late frames added
	double fd_late_at;           // when the last frame shown late with the delay on was shown
	uint64_t fd_late;            // how many
	// MTL_SHIM_STATS
	double last_shown;   // when the screen showed its newest frame
	double period;       // the screen's refresh period, 0 when not known
	uint64_t s_frames, s_gaps;         // frames shown, refreshes without a new frame
	double s_delay, s_handler, s_gap;  // from drawing to the screen, from there to the handler, the longest gap
	// animation error, as Intel's PresentMon counts it (MsAnimationError): between two frames the
	// screen showed one after the other, how far the time between their starts (what the game
	// moved on by) differs from the time between their showings (what the eye sees go by). Even
	// motion has it near 0; a frame shown a refresh late or early, or frames that started unevenly,
	// make a step that isn't smooth: micro stutter
	double last_begun, s_anim, s_anim_max;
	uint64_t s_anim_n, s_anim_big;
	uint64_t s_slow;                   // the frame that ended a gap, to be printed with the ones around it
	int s_prints;
	struct
	{
		uint64_t n;
		double begun, let_go, buffer, drawn, done, gpu, shown, handler, waited, delayed;
		uint64_t pipes, tex_new, tex_bytes, draws; // the counts below when the frame ended
	} trace[PACE_TRACE];
} pace;

// MTL_SHIM_PACELOG=file in the environment: one line a frame in that file, written when the frame
// leaves the trace (PACE_TRACE frames later, when its handlers have long run). Counts of what
// can make a frame slow, since the start:
static FILE *pace_log;
static uint64_t pipes_made, textures_made, texture_bytes, draws_made;


// textures by OpenGL name
static mtex_t **textures;
static int num_textures;

// Metal
static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static CAMetalLayer *layer;
static int want_w, want_h;       // the engine's render size, see MTL_ShimSetSize
static void *sdl_view;
static id<MTLFunction> ff_vs, ff_fs, clear_vs, clear_fs;
static MTLVertexDescriptor *vdesc;
static id<MTLTexture> white;
static id<MTLSamplerState> white_sampler;
static NSMutableDictionary<NSNumber *, id<MTLRenderPipelineState>> *pipelines;
static NSMutableDictionary<NSNumber *, id<MTLDepthStencilState>> *depth_states;
static NSMutableDictionary<NSNumber *, id<MTLSamplerState>> *samplers;
static dispatch_semaphore_t frame_sem;
static char renderer_name[128];
static bool vsync_on = true;
static int buffers = DRAWABLES;               // the window's buffers with vsync, see "Pacing with vsync"
static int off_buffers = DRAWABLES;           // the window's buffers without vsync, MTL_SHIM_OFF_BUFFERS
static id<CAMetalDrawable> ahead;             // with vsync: the buffer for the next frame, taken ahead
static bool ahead_taken;                      //   (taken, and nil: the window gave none)
static double let_go;                         //   and when it came, which let the frame go
static bool closing;                          // MTL_ShimShutdown is running
static bool was_visible;                      // the window has been on a screen, see window_shows
static int waiting_limit = 2;                // MTL_SHIM_WAITING, see begin_frame
static double move_at = -1.0;               // MTL_SHIM_MOVE, see MTL_ShimEndFrame

// the frame
static id<CAMetalDrawable> drawable;
static id<MTLTexture> color_rt;  // what the frame draws into: the drawable's texture or offscreen
static id<MTLTexture> offscreen; // for frames that aren't shown
static id<MTLCommandBuffer> cmd;
// command buffers are numbered as they are committed, and done_serial is the newest the GPU has
// finished (set by completed handlers, on another thread): see orphan_texture
static uint64_t cmd_serial = 1;
static _Atomic uint64_t done_serial;
static id<MTLRenderCommandEncoder> enc;
static id<MTLTexture> depth_tex;
static void *frame_pool;
static bool in_frame;      // a drawable and a frame slot are taken
static bool restart_load;  // the next encoder keeps what was drawn (after a commit mid-frame)
static int slot;
static int fb_width, fb_height;
static arena_t varena[FRAMES], iarena[FRAMES];

// clears asked before the first draw of the frame, done as the encoder's load actions
static GLbitfield pending_clear;
static float pending_color[4];
static float pending_depth;
static int pending_stencil;

// the draw being collected
static uint32_t *bidx;
static size_t bidx_count, bidx_cap;
static MTLPrimitiveType bprim;
static bool vbuf_bound;

// what the encoder has, so unchanged state isn't set again
static __unsafe_unretained id<MTLRenderPipelineState> last_pipeline;
static __unsafe_unretained id<MTLDepthStencilState> last_depth;
static __unsafe_unretained id<MTLTexture> last_tex[MAX_UNITS];
static __unsafe_unretained id<MTLSamplerState> last_sampler[MAX_UNITS];

#define SET( field, value ) do { if( gs.field != ( value )) { gs.field = ( value ); dirty = true; } } while( 0 )

/*
==============================================================================

Matrices

==============================================================================
*/
static const float identity[16] = { 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1 };

static float *cur_matrix( void )
{
	switch( matrix_mode )
	{
	case GL_PROJECTION: return gs.proj;
	case GL_TEXTURE: return gs.texm[active_unit];
	default: return gs.mv;
	}
}

static void matrix_changed( void )
{
	if( matrix_mode == GL_TEXTURE )
		gs.tex_ident[active_unit] = !memcmp( gs.texm[active_unit], identity, sizeof( identity ));
	dirty = true;
}

// m = m * b, column-major as OpenGL
static void mat_mul( float *m, const float *b )
{
	float r[16];

	for( int c = 0; c < 4; c++ )
	{
		for( int row = 0; row < 4; row++ )
		{
			r[c * 4 + row] = m[0 * 4 + row] * b[c * 4 + 0] + m[1 * 4 + row] * b[c * 4 + 1]
				+ m[2 * 4 + row] * b[c * 4 + 2] + m[3 * 4 + row] * b[c * 4 + 3];
		}
	}
	memcpy( m, r, sizeof( r ));
}

static void gl_MatrixMode( GLenum mode )
{
	matrix_mode = mode;
}

static void gl_LoadIdentity( void )
{
	memcpy( cur_matrix(), identity, sizeof( identity ));
	matrix_changed();
}

static void gl_LoadMatrixf( const GLfloat *m )
{
	memcpy( cur_matrix(), m, sizeof( float ) * 16 );
	matrix_changed();
}

static void gl_MultMatrixf( const GLfloat *m )
{
	mat_mul( cur_matrix(), m );
	matrix_changed();
}

static void gl_Translatef( GLfloat x, GLfloat y, GLfloat z )
{
	float t[16];

	memcpy( t, identity, sizeof( t ));
	t[12] = x;
	t[13] = y;
	t[14] = z;
	gl_MultMatrixf( t );
}

static void gl_Scalef( GLfloat x, GLfloat y, GLfloat z )
{
	float s[16];

	memcpy( s, identity, sizeof( s ));
	s[0] = x;
	s[5] = y;
	s[10] = z;
	gl_MultMatrixf( s );
}

static void gl_Rotatef( GLfloat angle, GLfloat x, GLfloat y, GLfloat z )
{
	float r[16], len = sqrtf( x * x + y * y + z * z );
	float a = angle * (float)M_PI / 180.0f, c = cosf( a ), s = sinf( a ), ic = 1.0f - c;

	if( len == 0.0f )
		return;
	x /= len;
	y /= len;
	z /= len;
	memcpy( r, identity, sizeof( r ));
	r[0] = x * x * ic + c;
	r[1] = y * x * ic + z * s;
	r[2] = x * z * ic - y * s;
	r[4] = x * y * ic - z * s;
	r[5] = y * y * ic + c;
	r[6] = y * z * ic + x * s;
	r[8] = x * z * ic + y * s;
	r[9] = y * z * ic - x * s;
	r[10] = z * z * ic + c;
	gl_MultMatrixf( r );
}

static void gl_Ortho( GLdouble l, GLdouble r, GLdouble b, GLdouble t, GLdouble n, GLdouble f )
{
	float m[16];

	memcpy( m, identity, sizeof( m ));
	m[0] = (float)( 2.0 / ( r - l ));
	m[5] = (float)( 2.0 / ( t - b ));
	m[10] = (float)( -2.0 / ( f - n ));
	m[12] = (float)( -( r + l ) / ( r - l ));
	m[13] = (float)( -( t + b ) / ( t - b ));
	m[14] = (float)( -( f + n ) / ( f - n ));
	gl_MultMatrixf( m );
}

static void gl_Frustum( GLdouble l, GLdouble r, GLdouble b, GLdouble t, GLdouble n, GLdouble f )
{
	float m[16] = { 0 };

	m[0] = (float)( 2.0 * n / ( r - l ));
	m[5] = (float)( 2.0 * n / ( t - b ));
	m[8] = (float)(( r + l ) / ( r - l ));
	m[9] = (float)(( t + b ) / ( t - b ));
	m[10] = (float)( -( f + n ) / ( f - n ));
	m[11] = -1.0f;
	m[14] = (float)( -2.0 * f * n / ( f - n ));
	gl_MultMatrixf( m );
}

/*
==============================================================================

Simple state

==============================================================================
*/
static bool *cap_ptr( GLenum cap )
{
	switch( cap )
	{
	case GL_BLEND: return &gs.blend;
	case GL_ALPHA_TEST: return &gs.alpha_test;
	case GL_DEPTH_TEST: return &gs.depth_test;
	case GL_CULL_FACE: return &gs.cull;
	case GL_FOG: return &gs.fog;
	case GL_POLYGON_OFFSET_FILL: return &gs.poly_offset;
	case GL_SCISSOR_TEST: return &gs.scissor_test;
	case GL_STENCIL_TEST: return &gs.stencil_test;
	case GL_TEXTURE_1D: return &gs.tex1d[active_unit];
	case GL_TEXTURE_2D: return &gs.tex2d[active_unit];
	}
	return NULL; // the rest makes no difference here
}

static void set_cap( GLenum cap, bool on )
{
	bool *p = cap_ptr( cap );

	if( p && *p != on )
	{
		*p = on;
		dirty = true;
	}
}

static void gl_Enable( GLenum cap ) { set_cap( cap, true ); }
static void gl_Disable( GLenum cap ) { set_cap( cap, false ); }

static GLboolean gl_IsEnabled( GLenum cap )
{
	bool *p = cap_ptr( cap );
	return p && *p;
}

static void gl_BlendFunc( GLenum src, GLenum dst )
{
	SET( blend_src, src );
	SET( blend_dst, dst );
}

static void gl_DepthFunc( GLenum func ) { SET( depth_func, func ); }
static void gl_DepthMask( GLboolean flag ) { SET( depth_mask, flag != 0 ); }

static void gl_DepthRange( GLclampd n, GLclampd f )
{
	SET( depth_near, (float)n );
	SET( depth_far, (float)f );
}

static void gl_ColorMask( GLboolean r, GLboolean g, GLboolean b, GLboolean a )
{
	SET( color_mask[0], r != 0 );
	SET( color_mask[1], g != 0 );
	SET( color_mask[2], b != 0 );
	SET( color_mask[3], a != 0 );
}

static void gl_CullFace( GLenum mode ) { SET( cull_face, mode ); }
static void gl_FrontFace( GLenum mode ) { SET( front_face, mode ); }

static void gl_PolygonMode( GLenum face, GLenum mode )
{
	(void)face;
	SET( polygon_mode, mode );
}

static void gl_PolygonOffset( GLfloat factor, GLfloat units )
{
	SET( offset_factor, factor );
	SET( offset_units, units );
}

static void gl_Viewport( GLint x, GLint y, GLsizei w, GLsizei h )
{
	SET( viewport[0], x );
	SET( viewport[1], y );
	SET( viewport[2], w );
	SET( viewport[3], h );
	viewport_set = true;
}

static void gl_Scissor( GLint x, GLint y, GLsizei w, GLsizei h )
{
	SET( scissor[0], x );
	SET( scissor[1], y );
	SET( scissor[2], w );
	SET( scissor[3], h );
}

static void gl_AlphaFunc( GLenum func, GLclampf ref )
{
	SET( alpha_func, func );
	SET( alpha_ref, ref );
}

static void gl_ClearColor( GLclampf r, GLclampf g, GLclampf b, GLclampf a )
{
	clear_color[0] = r;
	clear_color[1] = g;
	clear_color[2] = b;
	clear_color[3] = a;
}

static void gl_ClearDepth( GLclampd d ) { clear_depth = (float)d; }
static void gl_ClearStencil( GLint s ) { clear_stencil = s; }

static void gl_StencilFunc( GLenum func, GLint ref, GLuint mask )
{
	SET( stencil_func, func );
	SET( stencil_ref, ref );
	SET( stencil_vmask, mask );
}

static void gl_StencilOp( GLenum fail, GLenum zfail, GLenum zpass )
{
	SET( stencil_fail, fail );
	SET( stencil_zfail, zfail );
	SET( stencil_zpass, zpass );
}

static void gl_StencilMask( GLuint mask ) { SET( stencil_wmask, mask ); }

static void fog_param( GLenum pname, const float *v )
{
	switch( pname )
	{
	case GL_FOG_MODE: SET( fog_mode, (GLenum)v[0] ); break;
	case GL_FOG_DENSITY: SET( fog_density, v[0] ); break;
	case GL_FOG_START: SET( fog_start, v[0] ); break;
	case GL_FOG_END: SET( fog_end, v[0] ); break;
	case GL_FOG_COLOR:
		for( int i = 0; i < 4; i++ )
			SET( fog_color[i], v[i] );
		break;
	}
}

static void gl_Fogf( GLenum pname, GLfloat param ) { fog_param( pname, &param ); }
static void gl_Fogfv( GLenum pname, const GLfloat *params ) { fog_param( pname, params ); }

static void gl_Fogi( GLenum pname, GLint param )
{
	float f = (float)param;
	fog_param( pname, &f );
}

static void tex_env( GLenum target, GLenum pname, const float *v )
{
	int u = active_unit;

	if( target != GL_TEXTURE_ENV )
		return;

	switch( pname )
	{
	case GL_TEXTURE_ENV_MODE: SET( env_mode[u], (GLenum)v[0] ); break;
	case GL_COMBINE_RGB_ARB: SET( combine_rgb[u], (GLenum)v[0] ); break;
	case GL_SOURCE0_RGB_ARB: SET( src0_rgb[u], (GLenum)v[0] ); break;
	case GL_RGB_SCALE_ARB: SET( rgb_scale[u], v[0] ); break;
	case GL_TEXTURE_ENV_COLOR:
		for( int i = 0; i < 4; i++ )
			SET( env_color[u][i], v[i] );
		break;
	}
}

static void gl_TexEnvf( GLenum target, GLenum pname, GLfloat param ) { tex_env( target, pname, &param ); }
static void gl_TexEnvfv( GLenum target, GLenum pname, const GLfloat *params ) { tex_env( target, pname, params ); }

static void gl_TexEnvi( GLenum target, GLenum pname, GLint param )
{
	float f = (float)param;
	tex_env( target, pname, &f );
}

static void gl_PointSize( GLfloat size ) { SET( point_size, size ); }

static void gl_ActiveTexture( GLenum unit )
{
	int u = (int)unit - GL_TEXTURE0_ARB;

	if( u >= 0 && u < MAX_UNITS )
		active_unit = u;
}

static void gl_ClientActiveTexture( GLenum unit )
{
	int u = (int)unit - GL_TEXTURE0_ARB;

	if( u >= 0 && u < MAX_UNITS )
		client_unit = u;
}

static void gl_PixelStorei( GLenum pname, GLint param )
{
	if( pname == GL_UNPACK_ALIGNMENT && ( param == 1 || param == 2 || param == 4 || param == 8 ))
		unpack_align = param;
	else if( pname == GL_PACK_ALIGNMENT && ( param == 1 || param == 2 || param == 4 || param == 8 ))
		pack_align = param;
}

static void gl_PixelStoref( GLenum pname, GLfloat param ) { gl_PixelStorei( pname, (GLint)param ); }

// nothing to do here
static void gl_Hint( GLenum target, GLenum mode ) { (void)target; (void)mode; }
static void gl_ShadeModel( GLenum mode ) { (void)mode; }
static void gl_LineWidth( GLfloat width ) { (void)width; }
static void gl_DrawBuffer( GLenum mode ) { (void)mode; }
static void gl_ReadBuffer( GLenum mode ) { (void)mode; }
static void gl_TexGeni( GLenum coord, GLenum pname, GLint param ) { (void)coord; (void)pname; (void)param; }
static void gl_Normal3f( GLfloat x, GLfloat y, GLfloat z ) { (void)x; (void)y; (void)z; }
static void gl_Normal3fv( const GLfloat *v ) { (void)v; }
static void gl_Flush( void ) { }
static GLenum gl_GetError( void ) { return GL_NO_ERROR; }

static const GLubyte *gl_GetString( GLenum name )
{
	switch( name )
	{
	case GL_VENDOR: return (const GLubyte *)"xash3d-metal";
	case GL_RENDERER: return (const GLubyte *)renderer_name;
	case GL_VERSION: return (const GLubyte *)"1.1 xash3d-metal";
	case GL_EXTENSIONS: return (const GLubyte *)"GL_ARB_multitexture GL_ARB_texture_non_power_of_two "
		"GL_EXT_texture_edge_clamp GL_EXT_texture_filter_anisotropic";
	}
	return (const GLubyte *)"";
}

static void gl_GetIntegerv( GLenum pname, GLint *v )
{
	static GLenum reported[32];
	int i;

	switch( pname )
	{
	case GL_MAX_TEXTURE_SIZE: *v = 16384; return;
	case GL_MAX_TEXTURE_UNITS_ARB:
	case GL_MAX_TEXTURE_IMAGE_UNITS_ARB:
	case GL_MAX_TEXTURE_COORDS_ARB: *v = MAX_UNITS; return;
	case GL_MAJOR_VERSION:
	case GL_MINOR_VERSION:
	case GL_NUM_EXTENSIONS: *v = 0; return; // not in OpenGL 1.1, ref_gl reads GL_VERSION
	case GL_VIEWPORT: memcpy( v, gs.viewport, sizeof( gs.viewport )); return;
	case GL_MAX_SAMPLES: *v = 0; return;
	case GL_STENCIL_BITS: *v = 8; return;
	case GL_DEPTH_BITS: *v = 24; return;
	case GL_RED_BITS:
	case GL_GREEN_BITS:
	case GL_BLUE_BITS:
	case GL_ALPHA_BITS: *v = 8; return;
	case GL_TEXTURE_BINDING_2D: *v = (GLint)gs.bound[active_unit]; return;
	case GL_MATRIX_MODE: *v = (GLint)matrix_mode; return;
	}

	// OpenGL leaves the caller's value as it was on a name it doesn't know
	for( i = 0; i < 32 && reported[i]; i++ )
	{
		if( reported[i] == pname )
			return;
	}
	if( i < 32 )
	{
		reported[i] = pname;
		LOG( "glGetIntegerv: unknown 0x%x\n", pname );
	}
}

static void gl_GetFloatv( GLenum pname, GLfloat *v )
{
	GLint i[4] = { INT_MIN };

	switch( pname )
	{
	case GL_MODELVIEW_MATRIX: memcpy( v, gs.mv, sizeof( gs.mv )); return;
	case GL_PROJECTION_MATRIX: memcpy( v, gs.proj, sizeof( gs.proj )); return;
	case GL_TEXTURE_MATRIX: memcpy( v, gs.texm[active_unit], sizeof( gs.texm[0] )); return;
	case GL_FOG_COLOR: memcpy( v, gs.fog_color, sizeof( gs.fog_color )); return;
	case GL_MAX_TEXTURE_MAX_ANISOTROPY_EXT: *v = 16.0f; return;
	case GL_CURRENT_COLOR: memcpy( v, cur_color, sizeof( cur_color )); return;
	case GL_COLOR_CLEAR_VALUE: memcpy( v, clear_color, sizeof( clear_color )); return;
	case GL_DEPTH_RANGE: v[0] = gs.depth_near; v[1] = gs.depth_far; return;
	case GL_VIEWPORT:
		for( int k = 0; k < 4; k++ )
			v[k] = (float)gs.viewport[k];
		return;
	}

	gl_GetIntegerv( pname, i );
	if( i[0] != INT_MIN )
		*v = (float)i[0];
}

static void gl_GetBooleanv( GLenum pname, GLboolean *v )
{
	GLint i[4] = { INT_MIN };

	gl_GetIntegerv( pname, i );
	if( i[0] != INT_MIN )
		*v = i[0] != 0;
}

/*
==============================================================================

Textures

==============================================================================
*/
static mtex_t *get_texture( GLuint name, bool create )
{
	if( name >= (GLuint)num_textures )
	{
		int n;

		if( !create )
			return NULL;

		n = num_textures ? num_textures : 1024;
		while( n <= (int)name )
			n *= 2;
		textures = realloc( textures, sizeof( *textures ) * n );
		memset( textures + num_textures, 0, sizeof( *textures ) * ( n - num_textures ));
		num_textures = n;
	}

	if( !textures[name] && create )
	{
		mtex_t *t = calloc( 1, sizeof( *t ));
		t->min_filter = GL_NEAREST_MIPMAP_LINEAR;
		t->mag_filter = GL_LINEAR;
		t->wrap_s = t->wrap_t = GL_REPEAT;
		t->aniso = 1.0f;
		t->format = TEXF_COLOR | TEXF_ALPHA;
		textures[name] = t;
	}

	return textures[name];
}

static mtex_t *bound_texture( void )
{
	return get_texture( gs.bound[active_unit], true );
}

// a texture bound to a unit changed in a way the encoder has to see
static void texture_changed( mtex_t *t )
{
	for( int u = 0; u < MAX_UNITS; u++ )
	{
		if( get_texture( gs.bound[u], false ) == t )
			dirty = true;
	}
}

static void free_texture_data( mtex_t *t )
{
	for( int i = 0; i < MAX_LEVELS; i++ )
	{
		free( t->data[i] );
		t->data[i] = NULL;
	}
}

static void gl_GenTextures( GLsizei n, GLuint *names )
{
	GLuint next = 1;

	for( GLsizei i = 0; i < n; i++ )
	{
		while( get_texture( next, false ))
			next++;
		get_texture( next, true );
		names[i] = next++;
	}
}

static void gl_DeleteTextures( GLsizei n, const GLuint *names )
{
	for( GLsizei i = 0; i < n; i++ )
	{
		mtex_t *t = get_texture( names[i], false );

		if( !t )
			continue;

		texture_changed( t );
		for( int u = 0; u < MAX_UNITS; u++ )
		{
			if( gs.bound[u] == names[i] )
				gs.bound[u] = 0;
		}
		free_texture_data( t );
		t->tex = nil;
		t->sampler = nil;
		free( t );
		textures[names[i]] = NULL;
	}
}

static GLboolean gl_IsTexture( GLuint name )
{
	return get_texture( name, false ) != NULL;
}

// 1D textures are 2D textures one texel high, a texture unit has one binding for both
static bool texture_target( GLenum target )
{
	return target == GL_TEXTURE_2D || target == GL_TEXTURE_1D;
}

static void gl_BindTexture( GLenum target, GLuint name )
{
	if( !texture_target( target ))
		return; // other kinds aren't offered

	get_texture( name, true );
	SET( bound[active_unit], name );
}

static void tex_parameter( GLenum target, GLenum pname, float v )
{
	mtex_t *t;

	if( !texture_target( target ))
		return;

	t = bound_texture();
	switch( pname )
	{
	case GL_TEXTURE_MIN_FILTER: t->min_filter = (GLenum)v; break;
	case GL_TEXTURE_MAG_FILTER: t->mag_filter = (GLenum)v; break;
	case GL_TEXTURE_WRAP_S: t->wrap_s = (GLenum)v; break;
	case GL_TEXTURE_WRAP_T: t->wrap_t = (GLenum)v; break;
	case GL_TEXTURE_MAX_ANISOTROPY_EXT: t->aniso = v; break;
	default: return;
	}
	t->sampler = nil;
	texture_changed( t );
}

static void gl_TexParameteri( GLenum target, GLenum pname, GLint param ) { tex_parameter( target, pname, (float)param ); }
static void gl_TexParameterf( GLenum target, GLenum pname, GLfloat param ) { tex_parameter( target, pname, param ); }

static void gl_TexParameterfv( GLenum target, GLenum pname, const GLfloat *params )
{
	tex_parameter( target, pname, params[0] );
}

// the TEXF_ bits of an internal format
static int base_format( GLint internalformat )
{
	switch( internalformat )
	{
	case 1:
	case GL_LUMINANCE:
	case GL_LUMINANCE8: return TEXF_COLOR | TEXF_LUMINANCE;
	case 2:
	case GL_LUMINANCE_ALPHA:
	case GL_LUMINANCE8_ALPHA8: return TEXF_COLOR | TEXF_ALPHA | TEXF_LUMINANCE;
	case GL_INTENSITY:
	case GL_INTENSITY8: return TEXF_COLOR | TEXF_ALPHA | TEXF_INTENSITY | TEXF_LUMINANCE;
	case GL_ALPHA:
	case GL_ALPHA8: return TEXF_ALPHA;
	case 3:
	case GL_RGB:
	case GL_RGB5:
	case GL_RGB8: return TEXF_COLOR;
	}
	return TEXF_COLOR | TEXF_ALPHA;
}

// copies OpenGL pixel data into RGBA for a texture of the given TEXF_ format, see texenv() in
// the shader; returns false for data it can't read
static bool convert_pixels( uint8_t *dst, const void *src, int w, int h, GLenum format, GLenum type, int texf )
{
	int bpp;
	size_t stride;

	if( type != GL_UNSIGNED_BYTE )
		return false;

	switch( format )
	{
	case GL_RGBA:
	case GL_BGRA: bpp = 4; break;
	case GL_RGB:
	case GL_BGR: bpp = 3; break;
	case GL_LUMINANCE_ALPHA: bpp = 2; break;
	case GL_LUMINANCE:
	case GL_ALPHA: bpp = 1; break;
	default: return false;
	}

	stride = (size_t)w * bpp;
	stride = ( stride + unpack_align - 1 ) / unpack_align * unpack_align;

	for( int y = 0; y < h; y++ )
	{
		const uint8_t *s = (const uint8_t *)src + stride * y;
		uint8_t *d = dst + (size_t)w * 4 * y;

		for( int x = 0; x < w; x++, s += bpp, d += 4 )
		{
			uint8_t r, g, b, a;

			switch( format )
			{
			case GL_RGBA: r = s[0]; g = s[1]; b = s[2]; a = s[3]; break;
			case GL_BGRA: r = s[2]; g = s[1]; b = s[0]; a = s[3]; break;
			case GL_RGB: r = s[0]; g = s[1]; b = s[2]; a = 255; break;
			case GL_BGR: r = s[2]; g = s[1]; b = s[0]; a = 255; break;
			case GL_LUMINANCE_ALPHA: r = g = b = s[0]; a = s[1]; break;
			case GL_LUMINANCE: r = g = b = s[0]; a = 255; break;
			default: r = g = b = 0; a = s[0]; break; // GL_ALPHA
			}

			if( texf & TEXF_INTENSITY )
				d[0] = d[1] = d[2] = d[3] = r;
			else if( !( texf & TEXF_COLOR ))
			{
				d[0] = d[1] = d[2] = 255;
				d[3] = a;
			}
			else
			{
				// OpenGL makes the luminance of a color from its red
				d[0] = r;
				d[1] = ( texf & TEXF_LUMINANCE ) ? r : g;
				d[2] = ( texf & TEXF_LUMINANCE ) ? r : b;
				d[3] = ( texf & TEXF_ALPHA ) ? a : 255;
			}
		}
	}
	return true;
}

static void upload_level( mtex_t *t, int level, int x, int y, int w, int h, const uint8_t *rgba )
{
	[t->tex replaceRegion:MTLRegionMake2D( x, y, w, h ) mipmapLevel:level withBytes:rgba bytesPerRow:(NSUInteger)w * 4];
	texture_bytes += (uint64_t)w * h * 4;
}

// makes the Metal texture from the levels given so far
static void realize_texture( mtex_t *t )
{
	int levels;

	if( t->tex || !t->data[0] )
		return;

	for( levels = 1; levels < MAX_LEVELS && t->data[levels]; levels++ )
	{
		if( t->dw[levels] != imax( 1, t->dw[0] >> levels ) || t->dh[levels] != imax( 1, t->dh[0] >> levels ))
			break;
	}

	@autoreleasepool
	{
		MTLTextureDescriptor *desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
			width:t->dw[0] height:t->dh[0] mipmapped:levels > 1];

		desc.mipmapLevelCount = levels;
		desc.usage = MTLTextureUsageShaderRead;
		desc.storageMode = MTLStorageModeShared;
		t->tex = [device newTextureWithDescriptor:desc];
		textures_made++;
	}

	t->width = t->dw[0];
	t->height = t->dh[0];
	t->levels = levels;
	t->sampler = nil;
	t->used = 0;

	for( int i = 0; i < levels; i++ )
		upload_level( t, i, 0, 0, t->dw[i], t->dh[i], t->data[i] );
	free_texture_data( t );
}

// Call before an update of t. When a draw that may not have run yet (collected, encoded or on the
// GPU) samples t, t gets a new Metal texture with the same contents, so the update doesn't reach that
// draw: it keeps the old one, bound on its encoder and kept by its command buffer. ref_gl does this
// with the flashlight's lightmap: it fills it, draws, and fills it again in the same frame. skip: a
// level the update replaces whole, which isn't copied
static void orphan_texture( mtex_t *t, int skip )
{
	id<MTLTexture> tex;
	uint8_t *buf;

	if( t->used <= atomic_load( &done_serial ))
		return;

	@autoreleasepool
	{
		MTLTextureDescriptor *desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
			width:t->width height:t->height mipmapped:t->levels > 1];

		desc.mipmapLevelCount = t->levels;
		desc.usage = MTLTextureUsageShaderRead;
		desc.storageMode = MTLStorageModeShared;
		tex = [device newTextureWithDescriptor:desc];
	}
	buf = malloc( (size_t)t->width * t->height * 4 );
	if( !tex || !buf )
	{
		free( buf );
		return;
	}
	for( int i = 0; i < t->levels; i++ )
	{
		int w = imax( 1, t->width >> i ), h = imax( 1, t->height >> i );

		if( i == skip )
			continue;
		[t->tex getBytes:buf bytesPerRow:(NSUInteger)w * 4 fromRegion:MTLRegionMake2D( 0, 0, w, h ) mipmapLevel:i];
		[tex replaceRegion:MTLRegionMake2D( 0, 0, w, h ) mipmapLevel:i withBytes:buf bytesPerRow:(NSUInteger)w * 4];
	}
	free( buf );
	t->tex = tex;
	t->used = 0;
	texture_changed( t );
}

// a realized texture gets more levels: the old ones are copied over
static void grow_levels( mtex_t *t, int levels )
{
	id<MTLTexture> old = t->tex;

	for( int i = 0; i < t->levels && i < MAX_LEVELS; i++ )
	{
		int w = imax( 1, t->width >> i ), h = imax( 1, t->height >> i );

		if( t->data[i] )
			continue; // a newer copy is waiting
		t->data[i] = malloc( (size_t)w * h * 4 );
		t->dw[i] = w;
		t->dh[i] = h;
		[old getBytes:t->data[i] bytesPerRow:(NSUInteger)w * 4 fromRegion:MTLRegionMake2D( 0, 0, w, h ) mipmapLevel:i];
	}
	(void)levels;
	t->tex = nil;
	realize_texture( t );
	texture_changed( t );
}

static void gl_TexImage2D( GLenum target, GLint level, GLint internalformat, GLsizei w, GLsizei h, GLint border,
	GLenum format, GLenum type, const GLvoid *pixels )
{
	mtex_t *t;
	uint8_t *rgba;
	int texf;

	(void)border;
	if( target != GL_TEXTURE_2D || level < 0 || level >= MAX_LEVELS || w <= 0 || h <= 0 )
		return;

	t = bound_texture();
	texf = base_format( internalformat );
	rgba = calloc( 1, (size_t)w * h * 4 );
	if( pixels && !convert_pixels( rgba, pixels, w, h, format, type, texf ))
	{
		LOG( "glTexImage2D: can't read format 0x%x type 0x%x\n", format, type );
		free( rgba );
		return;
	}

	if( t->tex )
	{
		int lw = imax( 1, t->width >> level ), lh = imax( 1, t->height >> level );

		if( texf == t->format && level < t->levels && w == lw && h == lh )
		{
			// the same texture again: updated in place, or in a copy, see orphan_texture
			orphan_texture( t, level );
			upload_level( t, level, 0, 0, w, h, rgba );
			free( rgba );
			return;
		}

		if( level == 0 )
		{
			// a new texture under the old name
			t->tex = nil;
			free_texture_data( t );
			texture_changed( t );
		}
		else if( texf == t->format && w == lw && h == lh )
		{
			// one more level of the same texture
			free( t->data[level] );
			t->data[level] = rgba;
			t->dw[level] = w;
			t->dh[level] = h;
			grow_levels( t, level + 1 );
			return;
		}
		else
		{
			free( rgba );
			return;
		}
	}

	t->format = texf;
	free( t->data[level] );
	t->data[level] = rgba;
	t->dw[level] = w;
	t->dh[level] = h;
	texture_changed( t );
}

static void gl_TexSubImage2D( GLenum target, GLint level, GLint x, GLint y, GLsizei w, GLsizei h,
	GLenum format, GLenum type, const GLvoid *pixels )
{
	mtex_t *t;
	uint8_t *rgba;

	if( target != GL_TEXTURE_2D || !pixels || w <= 0 || h <= 0 )
		return;

	t = bound_texture();
	if( !t->tex )
	{
		realize_texture( t );
		texture_changed( t );
	}
	if( !t->tex || level < 0 || level >= t->levels )
		return;

	rgba = malloc( (size_t)w * h * 4 );
	if( convert_pixels( rgba, pixels, w, h, format, type, t->format ))
	{
		int lw = imax( 1, t->width >> level ), lh = imax( 1, t->height >> level );

		orphan_texture( t, x == 0 && y == 0 && w == lw && h == lh ? level : -1 );
		upload_level( t, level, x, y, w, h, rgba );
	}
	else
		LOG( "glTexSubImage2D: can't read format 0x%x type 0x%x\n", format, type );
	free( rgba );
}

// ref_gl makes a texture one texel high a 1D texture (a model skin in Half-Life's c1a2 is one):
// it's a 2D texture here, as in ref/gl/gnm_shim
static void gl_TexImage1D( GLenum target, GLint level, GLint internalformat, GLsizei w, GLint border,
	GLenum format, GLenum type, const GLvoid *pixels )
{
	if( target == GL_TEXTURE_1D )
		gl_TexImage2D( GL_TEXTURE_2D, level, internalformat, w, 1, border, format, type, pixels );
}

static void gl_TexSubImage1D( GLenum target, GLint level, GLint x, GLsizei w, GLenum format, GLenum type,
	const GLvoid *pixels )
{
	if( target == GL_TEXTURE_1D )
		gl_TexSubImage2D( GL_TEXTURE_2D, level, x, 0, w, 1, format, type, pixels );
}

static MTLSamplerAddressMode address_mode( GLenum wrap )
{
	switch( wrap )
	{
	case GL_CLAMP:
	case GL_CLAMP_TO_EDGE: return MTLSamplerAddressModeClampToEdge;
	case GL_CLAMP_TO_BORDER: return MTLSamplerAddressModeClampToZero;
	case GL_MIRRORED_REPEAT: return MTLSamplerAddressModeMirrorRepeat;
	}
	return MTLSamplerAddressModeRepeat;
}

static id<MTLSamplerState> texture_sampler( mtex_t *t )
{
	bool mips = t->levels > 1;
	int min = t->min_filter, mag = t->mag_filter;
	int aniso = imin( 16, imax( 1, (int)t->aniso ));
	NSNumber *key;
	id<MTLSamplerState> s;

	if( t->sampler )
		return t->sampler;

	// the OpenGL values fit in 16 bits: 0x2600 .. 0x2703 for filters, 0x2900 .. 0x8370 for wraps
	key = @((uint64_t)( min & 0xffff ) | ((uint64_t)( mag & 0xffff ) << 16 ) | ((uint64_t)address_mode( t->wrap_s ) << 32 )
		| ((uint64_t)address_mode( t->wrap_t ) << 36 ) | ((uint64_t)aniso << 40 ) | ((uint64_t)mips << 48 ));
	s = samplers[key];
	if( !s )
	{
		@autoreleasepool
		{
			MTLSamplerDescriptor *d = [MTLSamplerDescriptor new];

			d.magFilter = mag == GL_NEAREST ? MTLSamplerMinMagFilterNearest : MTLSamplerMinMagFilterLinear;
			d.minFilter = ( min == GL_NEAREST || min == GL_NEAREST_MIPMAP_NEAREST || min == GL_NEAREST_MIPMAP_LINEAR )
				? MTLSamplerMinMagFilterNearest : MTLSamplerMinMagFilterLinear;
			if( !mips || min == GL_NEAREST || min == GL_LINEAR )
				d.mipFilter = MTLSamplerMipFilterNotMipmapped;
			else if( min == GL_NEAREST_MIPMAP_NEAREST || min == GL_LINEAR_MIPMAP_NEAREST )
				d.mipFilter = MTLSamplerMipFilterNearest;
			else
				d.mipFilter = MTLSamplerMipFilterLinear;
			d.sAddressMode = address_mode( t->wrap_s );
			d.tAddressMode = address_mode( t->wrap_t );
			d.maxAnisotropy = aniso;
			s = [device newSamplerStateWithDescriptor:d];
		}
		samplers[key] = s;
	}
	t->sampler = s;
	return s;
}

/*
==============================================================================

Metal states

==============================================================================
*/
static int blend_index( GLenum f )
{
	switch( f )
	{
	case GL_ZERO: return 0;
	case GL_ONE: return 1;
	case GL_SRC_COLOR: return 2;
	case GL_ONE_MINUS_SRC_COLOR: return 3;
	case GL_SRC_ALPHA: return 4;
	case GL_ONE_MINUS_SRC_ALPHA: return 5;
	case GL_DST_ALPHA: return 6;
	case GL_ONE_MINUS_DST_ALPHA: return 7;
	case GL_DST_COLOR: return 8;
	case GL_ONE_MINUS_DST_COLOR: return 9;
	case GL_SRC_ALPHA_SATURATE: return 10;
	}
	return 1;
}

static const MTLBlendFactor blend_factors[] =
{
	MTLBlendFactorZero, MTLBlendFactorOne, MTLBlendFactorSourceColor, MTLBlendFactorOneMinusSourceColor,
	MTLBlendFactorSourceAlpha, MTLBlendFactorOneMinusSourceAlpha, MTLBlendFactorDestinationAlpha,
	MTLBlendFactorOneMinusDestinationAlpha, MTLBlendFactorDestinationColor, MTLBlendFactorOneMinusDestinationColor,
	MTLBlendFactorSourceAlphaSaturated,
};

static MTLColorWriteMask write_mask( const bool *m )
{
	return ( m[0] ? MTLColorWriteMaskRed : 0 ) | ( m[1] ? MTLColorWriteMaskGreen : 0 )
		| ( m[2] ? MTLColorWriteMaskBlue : 0 ) | ( m[3] ? MTLColorWriteMaskAlpha : 0 );
}

// clear: the pipeline of the clear rectangle instead of the fixed function one
static id<MTLRenderPipelineState> pipeline_for( bool blend, int src, int dst, MTLColorWriteMask mask, bool clear )
{
	int key = ( clear << 13 ) | ( mask << 9 ) | ( blend ? ( 1 + src * 11 + dst ) : 0 );
	id<MTLRenderPipelineState> p = pipelines[@( key )];

	if( p )
		return p;

	@autoreleasepool
	{
		MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
		NSError *err = nil;

		d.vertexFunction = clear ? clear_vs : ff_vs;
		d.fragmentFunction = clear ? clear_fs : ff_fs;
		if( !clear )
			d.vertexDescriptor = vdesc;
		d.colorAttachments[0].pixelFormat = COLOR_FORMAT;
		d.colorAttachments[0].writeMask = mask;
		if( blend )
		{
			d.colorAttachments[0].blendingEnabled = YES;
			d.colorAttachments[0].sourceRGBBlendFactor = d.colorAttachments[0].sourceAlphaBlendFactor = blend_factors[src];
			d.colorAttachments[0].destinationRGBBlendFactor = d.colorAttachments[0].destinationAlphaBlendFactor = blend_factors[dst];
		}
		d.depthAttachmentPixelFormat = DEPTH_FORMAT;
		d.stencilAttachmentPixelFormat = DEPTH_FORMAT;
		p = [device newRenderPipelineStateWithDescriptor:d error:&err];
		pipes_made++;
		if( !p )
			LOG( "can't make a pipeline: %s\n", err.localizedDescription.UTF8String );
	}

	if( p )
		pipelines[@( key )] = p;
	return p;
}

static MTLStencilOperation stencil_op( GLenum op )
{
	switch( op )
	{
	case GL_ZERO: return MTLStencilOperationZero;
	case GL_REPLACE: return MTLStencilOperationReplace;
	case GL_INCR: return MTLStencilOperationIncrementClamp;
	case GL_DECR: return MTLStencilOperationDecrementClamp;
	case GL_INVERT: return MTLStencilOperationInvert;
	case GL_INCR_WRAP: return MTLStencilOperationIncrementWrap;
	case GL_DECR_WRAP: return MTLStencilOperationDecrementWrap;
	}
	return MTLStencilOperationKeep;
}

static MTLCompareFunction compare_func( GLenum f )
{
	if( f < GL_NEVER || f > GL_ALWAYS )
		return MTLCompareFunctionAlways;
	return (MTLCompareFunction)( f - GL_NEVER ); // the same order in both
}

static id<MTLDepthStencilState> depth_state_for( bool test, GLenum func, bool write, bool stencil, GLenum sfunc,
	GLuint vmask, GLuint wmask, GLenum sfail, GLenum zfail, GLenum zpass )
{
	uint64_t key = (uint64_t)test | ((uint64_t)write << 1 ) | ((uint64_t)( func & 7 ) << 2 ) | ((uint64_t)stencil << 5 );
	id<MTLDepthStencilState> s;

	if( stencil )
	{
		key |= ((uint64_t)( sfunc & 7 ) << 6 ) | ((uint64_t)( vmask & 0xff ) << 9 ) | ((uint64_t)( wmask & 0xff ) << 17 )
			| ((uint64_t)stencil_op( sfail ) << 25 ) | ((uint64_t)stencil_op( zfail ) << 29 ) | ((uint64_t)stencil_op( zpass ) << 33 );
	}

	s = depth_states[@( key )];
	if( s )
		return s;

	@autoreleasepool
	{
		MTLDepthStencilDescriptor *d = [MTLDepthStencilDescriptor new];

		// with the test off OpenGL doesn't write the depth either
		d.depthCompareFunction = test ? compare_func( func ) : MTLCompareFunctionAlways;
		d.depthWriteEnabled = test && write;
		if( stencil )
		{
			MTLStencilDescriptor *sd = [MTLStencilDescriptor new];

			sd.stencilCompareFunction = compare_func( sfunc );
			sd.stencilFailureOperation = stencil_op( sfail );
			sd.depthFailureOperation = stencil_op( zfail );
			sd.depthStencilPassOperation = stencil_op( zpass );
			sd.readMask = vmask & 0xff;
			sd.writeMask = wmask & 0xff;
			d.frontFaceStencil = sd;
			d.backFaceStencil = sd;
		}
		s = [device newDepthStencilStateWithDescriptor:d];
	}

	depth_states[@( key )] = s;
	return s;
}

/*
==============================================================================

Frame

==============================================================================
*/
static void arena_reset( arena_t *a )
{
	a->cur = 0;
	a->used = 0;
}

// room for n elements in one buffer; returns false when the current one is full and a new one was
// taken, so a draw that uses the current buffer has to be finished first
static bool arena_fits( arena_t *a, size_t n )
{
	return a->cur < (int)a->bufs.count && a->used + n <= a->bufs[a->cur].length / a->elem;
}

static void *arena_alloc( arena_t *a, size_t n, id<MTLBuffer> __strong *buf, size_t *first )
{
	if( !arena_fits( a, n ))
	{
		if( a->cur < (int)a->bufs.count && a->used )
			a->cur++;
		a->used = 0;
		while( a->cur < (int)a->bufs.count && a->bufs[a->cur].length / a->elem < n )
			a->cur++;
		if( a->cur >= (int)a->bufs.count )
		{
			size_t count = a->per > n ? a->per : n;
			id<MTLBuffer> b = [device newBufferWithLength:count * a->elem options:MTLResourceStorageModeShared | MTLResourceCPUCacheModeWriteCombined];

			[a->bufs addObject:b];
			a->cur = (int)a->bufs.count - 1;
		}
	}

	*buf = a->bufs[a->cur];
	*first = a->used;
	a->used += n;
	return (uint8_t *)( *buf ).contents + *first * a->elem;
}

/*
==============================================================================

Pacing (see pace above)

==============================================================================
*/
// makes the window's buffers the engine's render size, see MTL_ShimSetSize. SDL sets them to the
// window's pixels when it changes size
static void set_size( void )
{
	if( layer && want_w > 0 && want_h > 0 && ( layer.drawableSize.width != want_w || layer.drawableSize.height != want_h ))
		layer.drawableSize = CGSizeMake( want_w, want_h );
}

// frames given to the screen that it hasn't shown yet. The screen reports each frame, shown or
// dropped, but not the ones it held when the window's Space was dragged to another screen in
// Mission Control: two of those would keep every frame after them off the screen for good. So a
// frame it hasn't reported LOST_AFTER after it was given counts as gone, with those after it
static int pace_waiting( void )
{
	static bool logged;
	int lost = 0;

	pthread_mutex_lock( &pace_lock );
	if( pace.shown < pace.presented && CACurrentMediaTime() - pace.given_at[( pace.shown + 1 ) % GIVEN_RING] > LOST_AFTER )
	{
		lost = (int)( pace.presented - pace.shown );
		pace.shown = pace.presented;
	}
	int n = (int)( pace.presented - pace.shown );
	pthread_mutex_unlock( &pace_lock );

	stats.lost += lost;
	if( lost && !logged )
	{
		logged = true;
		LOG( "the screen didn't report %d frames given to it; they no longer count as waiting\n", lost );
	}
	return n;
}

// whether the window takes frames now, see "Pacing with vsync"
static bool window_shows( void )
{
	if( MTL_WindowVisible( sdl_view ))
		was_visible = true;
	else if( was_visible )
		return false;
	return true;
}

// MTL_SHIM_STATS: the frames around one that came after a refresh without a new frame
static void pace_print_slow( void )
{
	char text[8][256];
	int lines = 0;

	pthread_mutex_lock( &pace_lock );
	uint64_t slow = pace.s_slow;

	if( !slow || pace.shown < slow + 2 )
	{
		pthread_mutex_unlock( &pace_lock );
		return;
	}
	for( uint64_t n = slow > 5 ? slow - 5 : 1; n <= slow + 2; n++ )
	{
		__typeof__( pace.trace[0] ) *f = &pace.trace[n % PACE_TRACE];

		if( f->n != n )
			continue;
		snprintf( text[lines++], sizeof( text[0] ), "  frame %llu: let go %.1f ms before, waited %.1f, drawn in %.1f, GPU %.1f, done at %.1f, "
			"on screen at %.1f (%.1f after the frame before it), handler %.1f later; then %.1f for the next buffer",
			(unsigned long long)n, f->let_go > 0.0 ? ( f->begun - f->let_go ) * 1e3 : 0.0, f->buffer * 1e3, f->drawn * 1e3,
			f->gpu * 1e3, f->done > 0.0 ? ( f->done - f->begun ) * 1e3 : 0.0, f->shown > 0.0 ? ( f->shown - f->begun ) * 1e3 : 0.0,
			f->shown > 0.0 && pace.trace[( n - 1 ) % PACE_TRACE].n == n - 1 && pace.trace[( n - 1 ) % PACE_TRACE].shown > 0.0
				? ( f->shown - pace.trace[( n - 1 ) % PACE_TRACE].shown ) * 1e3 : 0.0,
			( f->handler - f->shown ) * 1e3, f->waited * 1e3 );
	}
	pace.s_slow = 0;
	pthread_mutex_unlock( &pace_lock );

	LOG( "a refresh passed without a new frame before frame %llu; times in ms from when each frame's drawing began:\n", (unsigned long long)slow );
	for( int i = 0; i < lines; i++ )
		LOG( "%s\n", text[i] );
}

// MTL_SHIM_PACELOG: one frame's line, times in ms. pre: from when the frame before let the game go
// to this frame's first drawing (the engine's own work); buffer: waiting for a frame slot and a
// window buffer; cpu: the drawing calls; gpu: the GPU's time; done and shown: from the first
// drawing to the GPU's end and to the screen showing it; gap: from the frame shown before;
// wait: after it was given to the screen, waiting for the next buffer (vsync). Then what the
// frame made: pipelines, textures, texture data in KB, draws; and delay: how long frame delay held
// the game before the frame
static void pace_write( const __typeof__( pace.trace[0] ) *f )
{
	static double first, prev_shown;
	static uint64_t prev_pipes, prev_tex, prev_bytes, prev_draws;

	if( !first )
	{
		first = f->begun;
		fprintf( pace_log, "frame t_s pre buffer cpu gpu done shown gap wait pipes textures tex_kb draws delay\n" );
	}
	fprintf( pace_log, "%llu %.3f %.2f %.2f %.2f %.2f %.2f %.2f %.2f %.2f %llu %llu %llu %llu %.2f\n",
		(unsigned long long)f->n, f->begun - first, f->let_go > 0.0 ? ( f->begun - f->let_go ) * 1e3 : 0.0,
		f->buffer * 1e3, f->drawn * 1e3, f->gpu * 1e3, f->done > 0.0 ? ( f->done - f->begun ) * 1e3 : 0.0,
		f->shown > 0.0 ? ( f->shown - f->begun ) * 1e3 : 0.0,
		f->shown > 0.0 && prev_shown > 0.0 ? ( f->shown - prev_shown ) * 1e3 : 0.0, f->waited * 1e3,
		(unsigned long long)( f->pipes - prev_pipes ), (unsigned long long)( f->tex_new - prev_tex ),
		(unsigned long long)(( f->tex_bytes - prev_bytes ) / 1024 ), (unsigned long long)( f->draws - prev_draws ), f->delayed * 1e3 );
	if( f->shown > 0.0 )
		prev_shown = f->shown;
	prev_pipes = f->pipes;
	prev_tex = f->tex_new;
	prev_bytes = f->tex_bytes;
	prev_draws = f->draws;
}

// takes a frame slot and the target the frame draws into
static bool begin_frame( void )
{
	if( in_frame )
		return true;

	frame_pool = objc_autoreleasePoolPush();
	double t0 = CACurrentMediaTime();
	frame_begin = t0;
	dispatch_semaphore_wait( frame_sem, DISPATCH_TIME_FOREVER );
	frame_waited = CACurrentMediaTime() - t0;
	stats.wait_gpu += frame_waited;
	in_frame = true;
	slot = ( slot + 1 ) % FRAMES;
	arena_reset( &varena[slot] );
	arena_reset( &iarena[slot] );

	// The frame is drawn into a buffer of the window (drawable). With vsync it was taken when the
	// frame before was given to the screen (MTL_ShimEndFrame). Without vsync a frame the screen
	// can't take yet isn't shown, as with OpenGL: when two shown frames still wait for the screen,
	// this one goes into a target of our own instead of waiting for a buffer. So does a frame
	// that gets no buffer (nextDrawable gives up after a second), and with vsync every frame
	// while no part of the window is on a screen.
	bool take = true;

	drawable = nil;
	frame_let_go = 0.0;
	if( ahead_taken )
	{
		CGSize size = layer.drawableSize;

		drawable = ahead;
		ahead = nil;
		ahead_taken = false;
		// A buffer keeps the size it was taken with. The window may have changed size since
		// (SDL sets the layer's when the engine reads the events, after MTL_ShimEndFrame):
		// then this frame takes a new one, as it would without vsync
		if( drawable && ( drawable.texture.width != (NSUInteger)size.width || drawable.texture.height != (NSUInteger)size.height ))
			drawable = nil;
		else
		{
			frame_let_go = let_go;
			stats.lead += t0 - let_go;
			stats.ahead++;
			take = false; // also when the window gave none
		}
	}
	set_size();
	if( take && ( vsync_on || waiting_limit <= 0 ? window_shows() : pace_waiting() < waiting_limit ))
	{
		double t1 = CACurrentMediaTime();

		drawable = [layer nextDrawable];
		frame_waited += CACurrentMediaTime() - t1;
		stats.wait += CACurrentMediaTime() - t1;
	}
	if( drawable )
		color_rt = drawable.texture;
	else
	{
		CGSize size = layer.drawableSize;

		if( !offscreen || offscreen.width != (NSUInteger)size.width || offscreen.height != (NSUInteger)size.height )
		{
			MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:COLOR_FORMAT
				width:imax( 1, (int)size.width ) height:imax( 1, (int)size.height ) mipmapped:NO];

			d.usage = MTLTextureUsageRenderTarget;
			d.storageMode = MTLStorageModePrivate;
			offscreen = [device newTextureWithDescriptor:d];
		}
		color_rt = offscreen;
		stats.unshown++;
	}

	fb_width = (int)color_rt.width;
	fb_height = (int)color_rt.height;
	if( !depth_tex || (int)depth_tex.width != fb_width || (int)depth_tex.height != fb_height )
	{
		MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:DEPTH_FORMAT
			width:fb_width height:fb_height mipmapped:NO];

		d.usage = MTLTextureUsageRenderTarget;
		d.storageMode = MTLStorageModePrivate;
		depth_tex = [device newTextureWithDescriptor:d];
	}

	if( !viewport_set )
	{
		gs.viewport[2] = gs.scissor[2] = fb_width;
		gs.viewport[3] = gs.scissor[3] = fb_height;
		viewport_set = true;
	}

	return true;
}

static bool begin_encoder( void )
{
	MTLRenderPassDescriptor *rp;

	if( enc )
		return true;
	if( !begin_frame( ))
		return false;

	if( !cmd )
		cmd = [queue commandBuffer];

	rp = [MTLRenderPassDescriptor renderPassDescriptor];
	rp.colorAttachments[0].texture = color_rt;
	rp.colorAttachments[0].storeAction = MTLStoreActionStore;
	if( pending_clear & GL_COLOR_BUFFER_BIT )
	{
		rp.colorAttachments[0].loadAction = MTLLoadActionClear;
		rp.colorAttachments[0].clearColor = MTLClearColorMake( pending_color[0], pending_color[1], pending_color[2], pending_color[3] );
	}
	else if( restart_load )
		rp.colorAttachments[0].loadAction = MTLLoadActionLoad;
	else
	{
		// black where the frame draws nothing (ref_gl clears only with gl_clear 1): with DontCare
		// those pixels show whatever the GPU's tile memory held, and Clear costs the same there
		rp.colorAttachments[0].loadAction = MTLLoadActionClear;
		rp.colorAttachments[0].clearColor = MTLClearColorMake( 0.0, 0.0, 0.0, 1.0 );
	}

	rp.depthAttachment.texture = depth_tex;
	rp.depthAttachment.storeAction = MTLStoreActionUnknown;
	rp.depthAttachment.loadAction = ( restart_load && !( pending_clear & GL_DEPTH_BUFFER_BIT )) ? MTLLoadActionLoad : MTLLoadActionClear;
	rp.depthAttachment.clearDepth = ( pending_clear & GL_DEPTH_BUFFER_BIT ) ? pending_depth : 1.0;
	rp.stencilAttachment.texture = depth_tex;
	rp.stencilAttachment.storeAction = MTLStoreActionUnknown;
	rp.stencilAttachment.loadAction = ( restart_load && !( pending_clear & GL_STENCIL_BUFFER_BIT )) ? MTLLoadActionLoad : MTLLoadActionClear;
	rp.stencilAttachment.clearStencil = ( pending_clear & GL_STENCIL_BUFFER_BIT ) ? pending_stencil : 0;

	enc = [cmd renderCommandEncoderWithDescriptor:rp];
	pending_clear = 0;
	restart_load = false;
	dirty = true;
	vbuf_bound = false;
	last_pipeline = nil;
	last_depth = nil;
	for( int u = 0; u < MAX_UNITS; u++ )
	{
		last_tex[u] = nil;
		last_sampler[u] = nil;
	}
	return true;
}

static void flush_batch( void )
{
	id<MTLBuffer> ib;
	size_t first;
	uint32_t *dst;

	if( !bidx_count || !enc )
	{
		bidx_count = 0;
		return;
	}

	dst = arena_alloc( &iarena[slot], bidx_count, &ib, &first );
	memcpy( dst, bidx, bidx_count * sizeof( *bidx ));
	[enc drawIndexedPrimitives:bprim indexCount:bidx_count indexType:MTLIndexTypeUInt32 indexBuffer:ib indexBufferOffset:first * sizeof( *bidx )];
	stats.draws++;
	draws_made++;
	bidx_count = 0;
}

// keep: the depth and stencil are needed after this (a commit in the middle of a frame)
static void end_encoder( bool keep )
{
	if( !enc )
		return;

	flush_batch();
	[enc setDepthStoreAction:keep ? MTLStoreActionStore : MTLStoreActionDontCare];
	[enc setStencilStoreAction:keep ? MTLStoreActionStore : MTLStoreActionDontCare];
	[enc endEncoding];
	enc = nil;
}

// runs what was drawn so far and waits for it, the frame goes on afterwards
static void commit_and_wait( void )
{
	if( pending_clear )
		begin_encoder();
	end_encoder( true );
	if( cmd )
	{
		uint64_t serial = cmd_serial++;

		[cmd commit];
		[cmd waitUntilCompleted];
		atomic_store( &done_serial, serial );
		cmd = nil;
		restart_load = true;
	}
}

/*
==============================================================================

Drawing

==============================================================================
*/
static int env_code( int u )
{
	switch( gs.env_mode[u] )
	{
	case GL_REPLACE: return 2;
	case GL_DECAL: return 3;
	case GL_ADD: return 4;
	case GL_COMBINE_ARB: return gs.combine_rgb[u] == GL_REPLACE ? 2 : 5;
	}
	return 1;
}

static int combine_source( GLenum src )
{
	switch( src )
	{
	case GL_TEXTURE: return 1;
	case GL_CONSTANT_ARB: return 2;
	case GL_PRIMARY_COLOR_ARB: return 3;
	}
	return 0;
}

static void apply_state( void )
{
	id<MTLRenderPipelineState> pipe;
	id<MTLDepthStencilState> ds;
	vs_uniforms_t vu;
	fs_uniforms_t fu;
	simd_float4x4 mv, proj;
	MTLViewport vp;
	MTLScissorRect sr;

	dirty = false;
	stats.applies++;

	pipe = pipeline_for( gs.blend, blend_index( gs.blend_src ), blend_index( gs.blend_dst ), write_mask( gs.color_mask ), false );
	if( pipe && pipe != last_pipeline )
	{
		[enc setRenderPipelineState:pipe];
		last_pipeline = pipe;
	}

	ds = depth_state_for( gs.depth_test, gs.depth_func, gs.depth_mask, gs.stencil_test, gs.stencil_func,
		gs.stencil_vmask, gs.stencil_wmask, gs.stencil_fail, gs.stencil_zfail, gs.stencil_zpass );
	if( ds != last_depth )
	{
		[enc setDepthStencilState:ds];
		last_depth = ds;
	}
	if( gs.stencil_test )
		[enc setStencilReferenceValue:(uint32_t)gs.stencil_ref & 0xff];

	if( !gs.cull )
		[enc setCullMode:MTLCullModeNone];
	else
		[enc setCullMode:gs.cull_face == GL_FRONT ? MTLCullModeFront : MTLCullModeBack];
	[enc setFrontFacingWinding:gs.front_face == GL_CW ? MTLWindingClockwise : MTLWindingCounterClockwise];
	[enc setTriangleFillMode:gs.polygon_mode == GL_LINE ? MTLTriangleFillModeLines : MTLTriangleFillModeFill];
	if( gs.poly_offset )
		[enc setDepthBias:gs.offset_units slopeScale:gs.offset_factor clamp:0.0f];
	else
		[enc setDepthBias:0.0f slopeScale:0.0f clamp:0.0f];

	// OpenGL counts from the bottom of the window, Metal from the top
	vp.originX = gs.viewport[0];
	vp.originY = fb_height - ( gs.viewport[1] + gs.viewport[3] );
	vp.width = gs.viewport[2];
	vp.height = gs.viewport[3];
	vp.znear = gs.depth_near;
	vp.zfar = gs.depth_far;
	[enc setViewport:vp];

	if( gs.scissor_test )
	{
		int x0 = imax( 0, gs.scissor[0] ), y0 = imax( 0, fb_height - ( gs.scissor[1] + gs.scissor[3] ));
		int x1 = imin( fb_width, gs.scissor[0] + gs.scissor[2] ), y1 = imin( fb_height, fb_height - gs.scissor[1] );

		sr.x = x0;
		sr.y = y0;
		sr.width = imax( 1, x1 - x0 );
		sr.height = imax( 1, y1 - y0 );
	}
	else
	{
		sr.x = sr.y = 0;
		sr.width = fb_width;
		sr.height = fb_height;
	}
	[enc setScissorRect:sr];

	memcpy( &mv, gs.mv, sizeof( mv ));
	memcpy( &proj, gs.proj, sizeof( proj ));
	memset( &vu, 0, sizeof( vu ));
	vu.mvp = simd_mul( proj, mv );
	vu.eyez = simd_make_float4( gs.mv[2], gs.mv[6], gs.mv[10], gs.mv[14] );
	vu.point_size = gs.point_size;
	for( int u = 0; u < MAX_UNITS; u++ )
	{
		memcpy( &vu.tex[u], gs.texm[u], sizeof( vu.tex[u] ));
		if( !gs.tex_ident[u] )
			vu.flags |= 1u << u;
	}
	[enc setVertexBytes:&vu length:sizeof( vu ) atIndex:1];

	memset( &fu, 0, sizeof( fu ));
	for( int u = 0; u < MAX_UNITS; u++ )
	{
		mtex_t *t = gs.tex2d[u] || gs.tex1d[u] ? get_texture( gs.bound[u], false ) : NULL;
		id<MTLTexture> tex = white;
		id<MTLSamplerState> smp = white_sampler;

		if( t )
			realize_texture( t );

		if( t && t->tex )
		{
			tex = t->tex;
			t->used = cmd_serial;
			smp = texture_sampler( t );
			fu.unit[u].mode = env_code( u );
			fu.unit[u].format = t->format;
			fu.unit[u].scale = gs.rgb_scale[u];
			fu.unit[u].src0 = combine_source( gs.src0_rgb[u] );
			fu.unit[u].env = simd_make_float4( gs.env_color[u][0], gs.env_color[u][1], gs.env_color[u][2], gs.env_color[u][3] );
		}

		if( tex != last_tex[u] )
		{
			[enc setFragmentTexture:tex atIndex:u];
			last_tex[u] = tex;
		}
		if( smp != last_sampler[u] )
		{
			[enc setFragmentSamplerState:smp atIndex:u];
			last_sampler[u] = smp;
		}
	}

	if( gs.fog )
	{
		fu.fog_mode = gs.fog_mode == GL_LINEAR ? 1 : gs.fog_mode == GL_EXP2 ? 3 : 2;
		fu.fog_color = simd_make_float4( gs.fog_color[0], gs.fog_color[1], gs.fog_color[2], gs.fog_color[3] );
		fu.fog_start = gs.fog_start;
		fu.fog_end = gs.fog_end;
		fu.fog_density = gs.fog_density;
	}
	if( gs.alpha_test )
	{
		fu.alpha_func = (int)( gs.alpha_func - GL_NEVER ) + 1;
		fu.alpha_ref = gs.alpha_ref;
	}
	[enc setFragmentBytes:&fu length:sizeof( fu ) atIndex:0];
}

// how many indices a primitive of n vertices gives, and its Metal type
static size_t prim_indices( GLenum mode, size_t n, MTLPrimitiveType *type )
{
	switch( mode )
	{
	case GL_POINTS: *type = MTLPrimitiveTypePoint; return n;
	case GL_LINES: *type = MTLPrimitiveTypeLine; return n / 2 * 2;
	case GL_LINE_STRIP: *type = MTLPrimitiveTypeLine; return n >= 2 ? ( n - 1 ) * 2 : 0;
	case GL_LINE_LOOP: *type = MTLPrimitiveTypeLine; return n >= 2 ? n * 2 : 0;
	case GL_TRIANGLES: *type = MTLPrimitiveTypeTriangle; return n / 3 * 3;
	case GL_TRIANGLE_STRIP:
	case GL_TRIANGLE_FAN:
	case GL_POLYGON: *type = MTLPrimitiveTypeTriangle; return n >= 3 ? ( n - 2 ) * 3 : 0;
	case GL_QUADS: *type = MTLPrimitiveTypeTriangle; return n / 4 * 6;
	case GL_QUAD_STRIP: *type = MTLPrimitiveTypeTriangle; return n >= 4 ? ( n - 2 ) / 2 * 6 : 0;
	}
	*type = MTLPrimitiveTypeTriangle;
	return 0;
}

// writes the list indices of a primitive; vertex k of it is base + ( map ? map[k] : k )
static void write_indices( uint32_t *out, GLenum mode, size_t n, uint32_t base, const uint32_t *map )
{
#define V( k ) ( base + ( map ? map[k] : (uint32_t)( k )))
	size_t i, o = 0;

	switch( mode )
	{
	case GL_POINTS:
	case GL_LINES:
	case GL_TRIANGLES:
	{
		MTLPrimitiveType t;
		size_t count = prim_indices( mode, n, &t );
		for( i = 0; i < count; i++ )
			out[o++] = V( i );
		break;
	}
	case GL_LINE_STRIP:
	case GL_LINE_LOOP:
		for( i = 1; i < n; i++ )
		{
			out[o++] = V( i - 1 );
			out[o++] = V( i );
		}
		if( mode == GL_LINE_LOOP && n >= 2 )
		{
			out[o++] = V( n - 1 );
			out[o++] = V( 0 );
		}
		break;
	case GL_TRIANGLE_STRIP:
		for( i = 2; i < n; i++ )
		{
			// every other triangle turned around, so they all face the same way
			if( i & 1 )
			{
				out[o++] = V( i - 1 );
				out[o++] = V( i - 2 );
			}
			else
			{
				out[o++] = V( i - 2 );
				out[o++] = V( i - 1 );
			}
			out[o++] = V( i );
		}
		break;
	case GL_TRIANGLE_FAN:
	case GL_POLYGON:
		for( i = 2; i < n; i++ )
		{
			out[o++] = V( 0 );
			out[o++] = V( i - 1 );
			out[o++] = V( i );
		}
		break;
	case GL_QUADS:
		for( i = 0; i + 3 < n; i += 4 )
		{
			out[o++] = V( i );
			out[o++] = V( i + 1 );
			out[o++] = V( i + 2 );
			out[o++] = V( i );
			out[o++] = V( i + 2 );
			out[o++] = V( i + 3 );
		}
		break;
	case GL_QUAD_STRIP:
		for( i = 0; i + 3 < n; i += 2 )
		{
			out[o++] = V( i );
			out[o++] = V( i + 1 );
			out[o++] = V( i + 3 );
			out[o++] = V( i );
			out[o++] = V( i + 3 );
			out[o++] = V( i + 2 );
		}
		break;
	}
#undef V
}

// adds a primitive to the draw being collected; with map, its vertex k is verts[map[k]]
static void emit( const vert_t *verts, size_t nverts, GLenum mode, const uint32_t *map, size_t nmap )
{
	MTLPrimitiveType type;
	size_t n = map ? nmap : nverts;
	size_t count = prim_indices( mode, n, &type );
	id<MTLBuffer> vb;
	size_t first;
	vert_t *dst;

	if( !count || !nverts || ( gs.cull && gs.cull_face == GL_FRONT_AND_BACK && type == MTLPrimitiveTypeTriangle ))
		return;
	stats.prims++;
	stats.verts += nverts;
	if( !begin_encoder( ))
		return;

	if( dirty || type != bprim )
	{
		flush_batch();
		if( dirty )
			apply_state();
		bprim = type;
	}

	if( !vbuf_bound || !arena_fits( &varena[slot], nverts ))
	{
		flush_batch();
		dst = arena_alloc( &varena[slot], nverts, &vb, &first );
		[enc setVertexBuffer:vb offset:0 atIndex:0];
		vbuf_bound = true;
	}
	else
		dst = arena_alloc( &varena[slot], nverts, &vb, &first );
	memcpy( dst, verts, nverts * sizeof( *verts ));

	if( bidx_count + count > bidx_cap )
	{
		bidx_cap = bidx_cap * 2 > bidx_count + count + 4096 ? bidx_cap * 2 : bidx_count + count + 4096;
		bidx = realloc( bidx, bidx_cap * sizeof( *bidx ));
	}
	write_indices( bidx + bidx_count, mode, n, (uint32_t)first, map );
	bidx_count += count;
}

/*
==============================================================================

glBegin .. glEnd

==============================================================================
*/
static void gl_Begin( GLenum mode )
{
	imm_mode = mode;
	imm_count = 0;
	in_begin = true;
}

static void imm_vertex( float x, float y, float z )
{
	vert_t *v;

	if( imm_count >= imm_cap )
	{
		imm_cap = imm_cap ? imm_cap * 2 : 1024;
		imm = realloc( imm, sizeof( *imm ) * imm_cap );
	}

	v = &imm[imm_count++];
	v->pos[0] = x;
	v->pos[1] = y;
	v->pos[2] = z;
	memcpy( v->color, cur_color, sizeof( cur_color ));
	memcpy( v->tc, cur_tc, sizeof( cur_tc ));
}

static void gl_Vertex2f( GLfloat x, GLfloat y ) { imm_vertex( x, y, 0.0f ); }
static void gl_Vertex3f( GLfloat x, GLfloat y, GLfloat z ) { imm_vertex( x, y, z ); }
static void gl_Vertex3fv( const GLfloat *v ) { imm_vertex( v[0], v[1], v[2] ); }

static void gl_End( void )
{
	in_begin = false;
	if( imm_count )
		emit( imm, imm_count, imm_mode, NULL, 0 );
	imm_count = 0;
}

static void set_color( float r, float g, float b, float a )
{
	cur_color[0] = r;
	cur_color[1] = g;
	cur_color[2] = b;
	cur_color[3] = a;
}

static void gl_Color3f( GLfloat r, GLfloat g, GLfloat b ) { set_color( r, g, b, 1.0f ); }
static void gl_Color3fv( const GLfloat *v ) { set_color( v[0], v[1], v[2], 1.0f ); }
static void gl_Color4f( GLfloat r, GLfloat g, GLfloat b, GLfloat a ) { set_color( r, g, b, a ); }
static void gl_Color4fv( const GLfloat *v ) { set_color( v[0], v[1], v[2], v[3] ); }
static void gl_Color3ub( GLubyte r, GLubyte g, GLubyte b ) { set_color( r / 255.0f, g / 255.0f, b / 255.0f, 1.0f ); }
static void gl_Color4ub( GLubyte r, GLubyte g, GLubyte b, GLubyte a ) { set_color( r / 255.0f, g / 255.0f, b / 255.0f, a / 255.0f ); }
static void gl_Color4ubv( const GLubyte *v ) { gl_Color4ub( v[0], v[1], v[2], v[3] ); }

static void set_tc( int u, float s, float t )
{
	if( u < 0 || u >= MAX_UNITS )
		return;
	cur_tc[u][0] = s;
	cur_tc[u][1] = t;
}

static void gl_TexCoord1f( GLfloat s ) { set_tc( 0, s, 0.0f ); }
static void gl_TexCoord2f( GLfloat s, GLfloat t ) { set_tc( 0, s, t ); }
static void gl_TexCoord2fv( const GLfloat *v ) { set_tc( 0, v[0], v[1] ); }
static void gl_TexCoord3f( GLfloat s, GLfloat t, GLfloat r ) { (void)r; set_tc( 0, s, t ); }
static void gl_TexCoord3fv( const GLfloat *v ) { set_tc( 0, v[0], v[1] ); }
static void gl_TexCoord4f( GLfloat s, GLfloat t, GLfloat r, GLfloat q ) { (void)r; set_tc( 0, s / q, t / q ); }
static void gl_MultiTexCoord1f( GLenum unit, GLfloat s ) { set_tc( (int)unit - GL_TEXTURE0_ARB, s, 0.0f ); }
static void gl_MultiTexCoord2f( GLenum unit, GLfloat s, GLfloat t ) { set_tc( (int)unit - GL_TEXTURE0_ARB, s, t ); }

static void gl_MultiTexCoord3f( GLenum unit, GLfloat s, GLfloat t, GLfloat r )
{
	(void)r;
	set_tc( (int)unit - GL_TEXTURE0_ARB, s, t );
}

static void gl_MultiTexCoord4f( GLenum unit, GLfloat s, GLfloat t, GLfloat r, GLfloat q )
{
	(void)r;
	set_tc( (int)unit - GL_TEXTURE0_ARB, s / q, t / q );
}

/*
==============================================================================

Vertex arrays

==============================================================================
*/
static array_t *client_array( GLenum array )
{
	switch( array )
	{
	case GL_VERTEX_ARRAY: return &va_vertex;
	case GL_COLOR_ARRAY: return &va_color;
	case GL_TEXTURE_COORD_ARRAY: return &va_tc[client_unit];
	}
	return NULL;
}

static void set_pointer( array_t *a, GLint size, GLenum type, GLsizei stride, const GLvoid *ptr )
{
	a->size = size;
	a->type = type;
	a->stride = stride;
	a->ptr = ptr;
}

static void gl_VertexPointer( GLint size, GLenum type, GLsizei stride, const GLvoid *ptr ) { set_pointer( &va_vertex, size, type, stride, ptr ); }
static void gl_ColorPointer( GLint size, GLenum type, GLsizei stride, const GLvoid *ptr ) { set_pointer( &va_color, size, type, stride, ptr ); }
static void gl_TexCoordPointer( GLint size, GLenum type, GLsizei stride, const GLvoid *ptr ) { set_pointer( &va_tc[client_unit], size, type, stride, ptr ); }

static void gl_NormalPointer( GLenum type, GLsizei stride, const GLvoid *ptr )
{
	(void)type;
	(void)stride;
	(void)ptr;
}

static void gl_EnableClientState( GLenum array )
{
	array_t *a = client_array( array );
	if( a ) a->enabled = true;
}

static void gl_DisableClientState( GLenum array )
{
	array_t *a = client_array( array );
	if( a ) a->enabled = false;
}

static size_t type_size( GLenum type )
{
	switch( type )
	{
	case GL_UNSIGNED_BYTE:
	case GL_BYTE: return 1;
	case GL_SHORT:
	case GL_UNSIGNED_SHORT: return 2;
	case GL_DOUBLE: return 8;
	}
	return 4;
}

static const uint8_t *array_at( const array_t *a, size_t i )
{
	size_t stride = a->stride ? (size_t)a->stride : (size_t)a->size * type_size( a->type );
	return a->ptr + stride * i;
}

static void read_floats( const array_t *a, size_t i, float *out, int n, float fill_last )
{
	const uint8_t *p = array_at( a, i );

	for( int k = 0; k < n; k++ )
	{
		if( k >= a->size )
			out[k] = ( k == n - 1 ) ? fill_last : 0.0f;
		else if( a->type == GL_UNSIGNED_BYTE )
			out[k] = p[k] / 255.0f;
		else if( a->type == GL_SHORT )
			out[k] = ((const int16_t *)p )[k];
		else if( a->type == GL_DOUBLE )
			out[k] = (float)((const double *)p )[k];
		else
			out[k] = ((const float *)p )[k];
	}
}

static vert_t *gather_buf;
static size_t gather_cap;

// the vertices first .. first + count - 1 of the enabled arrays
static vert_t *gather( size_t first, size_t count )
{
	if( count > gather_cap )
	{
		gather_cap = count + 1024;
		gather_buf = realloc( gather_buf, gather_cap * sizeof( *gather_buf ));
	}

	for( size_t i = 0; i < count; i++ )
	{
		vert_t *v = &gather_buf[i];

		if( va_vertex.enabled )
			read_floats( &va_vertex, first + i, v->pos, 3, 0.0f );
		else
			memset( v->pos, 0, sizeof( v->pos ));

		if( va_color.enabled )
			read_floats( &va_color, first + i, v->color, 4, 1.0f );
		else
			memcpy( v->color, cur_color, sizeof( cur_color ));

		for( int u = 0; u < MAX_UNITS; u++ )
		{
			if( va_tc[u].enabled )
				read_floats( &va_tc[u], first + i, v->tc[u], 2, 0.0f );
			else
				memcpy( v->tc[u], cur_tc[u], sizeof( cur_tc[u] ));
		}
	}
	return gather_buf;
}

static void gl_DrawArrays( GLenum mode, GLint first, GLsizei count )
{
	if( !va_vertex.enabled || count <= 0 || first < 0 )
		return;
	emit( gather( first, count ), count, mode, NULL, 0 );
}

static uint32_t read_index( const void *indices, GLenum type, size_t i )
{
	switch( type )
	{
	case GL_UNSIGNED_BYTE: return ((const uint8_t *)indices )[i];
	case GL_UNSIGNED_SHORT: return ((const uint16_t *)indices )[i];
	}
	return ((const uint32_t *)indices )[i];
}

static uint32_t *map_buf;
static size_t map_cap;

static void draw_elements( GLenum mode, GLsizei count, GLenum type, const GLvoid *indices )
{
	uint32_t lo = UINT32_MAX, hi = 0;

	if( !va_vertex.enabled || count <= 0 || !indices )
		return;

	if( (size_t)count > map_cap )
	{
		map_cap = count + 1024;
		map_buf = realloc( map_buf, map_cap * sizeof( *map_buf ));
	}

	for( GLsizei i = 0; i < count; i++ )
	{
		uint32_t k = read_index( indices, type, i );

		map_buf[i] = k;
		if( k < lo ) lo = k;
		if( k > hi ) hi = k;
	}
	for( GLsizei i = 0; i < count; i++ )
		map_buf[i] -= lo;

	emit( gather( lo, hi - lo + 1 ), hi - lo + 1, mode, map_buf, count );
}

static void gl_DrawElements( GLenum mode, GLsizei count, GLenum type, const GLvoid *indices )
{
	draw_elements( mode, count, type, indices );
}

static void gl_DrawRangeElements( GLenum mode, GLuint start, GLuint end, GLsizei count, GLenum type, const GLvoid *indices )
{
	(void)start;
	(void)end;
	draw_elements( mode, count, type, indices );
}

/*
==============================================================================

Clear, read, finish

==============================================================================
*/
static void clear_rect( GLbitfield mask )
{
	id<MTLRenderPipelineState> pipe;
	id<MTLDepthStencilState> ds;
	MTLViewport vp = { 0, 0, fb_width, fb_height, 0.0, 1.0 };
	MTLScissorRect sr = { 0, 0, (NSUInteger)fb_width, (NSUInteger)fb_height };
	MTLColorWriteMask cm = ( mask & GL_COLOR_BUFFER_BIT ) ? write_mask( gs.color_mask ) : MTLColorWriteMaskNone;
	bool stencil = ( mask & GL_STENCIL_BUFFER_BIT ) != 0;
	float depth[4] = { clear_depth, 0, 0, 0 };

	flush_batch();

	pipe = pipeline_for( false, 0, 0, cm, true );
	ds = depth_state_for( ( mask & GL_DEPTH_BUFFER_BIT ) != 0, GL_ALWAYS, gs.depth_mask, stencil, GL_ALWAYS,
		0xff, gs.stencil_wmask, GL_REPLACE, GL_REPLACE, GL_REPLACE );
	if( !pipe )
		return;

	if( gs.scissor_test )
	{
		int x0 = imax( 0, gs.scissor[0] ), y0 = imax( 0, fb_height - ( gs.scissor[1] + gs.scissor[3] ));
		int x1 = imin( fb_width, gs.scissor[0] + gs.scissor[2] ), y1 = imin( fb_height, fb_height - gs.scissor[1] );

		if( x1 <= x0 || y1 <= y0 )
			return;
		sr = (MTLScissorRect){ (NSUInteger)x0, (NSUInteger)y0, (NSUInteger)( x1 - x0 ), (NSUInteger)( y1 - y0 ) };
	}

	[enc setRenderPipelineState:pipe];
	[enc setDepthStencilState:ds];
	if( stencil )
		[enc setStencilReferenceValue:(uint32_t)clear_stencil & 0xff];
	[enc setViewport:vp];
	[enc setScissorRect:sr];
	[enc setCullMode:MTLCullModeNone];
	[enc setTriangleFillMode:MTLTriangleFillModeFill];
	[enc setDepthBias:0.0f slopeScale:0.0f clamp:0.0f];
	[enc setVertexBytes:depth length:sizeof( depth ) atIndex:0];
	[enc setFragmentBytes:clear_color length:sizeof( clear_color ) atIndex:0];
	[enc drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];

	// the fixed function state goes back on at the next draw
	dirty = true;
	vbuf_bound = false;
	last_pipeline = nil;
	last_depth = nil;
}

static void gl_Clear( GLbitfield mask )
{
	bool full_color = gs.color_mask[0] && gs.color_mask[1] && gs.color_mask[2] && gs.color_mask[3];
	bool simple = !gs.scissor_test && ( !( mask & GL_COLOR_BUFFER_BIT ) || full_color )
		&& ( !( mask & GL_DEPTH_BUFFER_BIT ) || gs.depth_mask )
		&& ( !( mask & GL_STENCIL_BUFFER_BIT ) || ( gs.stencil_wmask & 0xff ) == 0xff );

	mask &= GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT;
	if( !mask || !begin_frame( ))
		return;

	// before the first draw of the frame it's the encoder's load action, which costs nothing
	if( !enc && simple )
	{
		pending_clear |= mask;
		if( mask & GL_COLOR_BUFFER_BIT )
			memcpy( pending_color, clear_color, sizeof( clear_color ));
		if( mask & GL_DEPTH_BUFFER_BIT )
			pending_depth = clear_depth;
		if( mask & GL_STENCIL_BUFFER_BIT )
			pending_stencil = clear_stencil;
		return;
	}

	if( begin_encoder( ))
		clear_rect( mask );
}

static void gl_Finish( void )
{
	if( in_frame && ( enc || cmd ))
		commit_and_wait();
}

static void gl_ReadPixels( GLint x, GLint y, GLsizei w, GLsizei h, GLenum format, GLenum type, GLvoid *pixels )
{
	int bpp = format == GL_RGB || format == GL_BGR ? 3 : 4;
	size_t stride = ( (size_t)w * bpp + pack_align - 1 ) / pack_align * pack_align;
	id<MTLBuffer> buf;
	id<MTLCommandBuffer> rb;
	id<MTLBlitCommandEncoder> blit;
	const uint8_t *src;

	if( w <= 0 || h <= 0 || !pixels )
		return;
	memset( pixels, 0, stride * h );
	if( type != GL_UNSIGNED_BYTE || ( format != GL_RGB && format != GL_RGBA && format != GL_BGR && format != GL_BGRA ))
		return;
	if( !in_frame )
		return;

	commit_and_wait();
	if( x < 0 || y < 0 || x + w > fb_width || y + h > fb_height )
		return;

	@autoreleasepool
	{
		buf = [device newBufferWithLength:(size_t)w * h * 4 options:MTLResourceStorageModeShared];
		rb = [queue commandBuffer];
		blit = [rb blitCommandEncoder];
		[blit copyFromTexture:color_rt sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake( x, fb_height - ( y + h ), 0 )
			sourceSize:MTLSizeMake( w, h, 1 ) toBuffer:buf destinationOffset:0 destinationBytesPerRow:(NSUInteger)w * 4
			destinationBytesPerImage:(NSUInteger)w * h * 4];
		[blit endEncoding];
		[rb commit];
		[rb waitUntilCompleted];
	}

	// Metal's rows run from the top, OpenGL's from the bottom; the target is BGRA
	src = buf.contents;
	for( int row = 0; row < h; row++ )
	{
		const uint8_t *s = src + (size_t)( h - 1 - row ) * w * 4;
		uint8_t *d = (uint8_t *)pixels + stride * row;

		for( int i = 0; i < w; i++, s += 4, d += bpp )
		{
			bool bgr = format == GL_BGR || format == GL_BGRA;

			d[0] = bgr ? s[0] : s[2];
			d[1] = s[1];
			d[2] = bgr ? s[2] : s[0];
			if( bpp == 4 )
				d[3] = s[3];
		}
	}
}

/*
==============================================================================

Exports

==============================================================================
*/
#define PROC( name, func ) { name, (void *)( func ) }

static const struct
{
	const char *name;
	void *func;
} procs[] =
{
	PROC( "glActiveTexture", gl_ActiveTexture ),
	PROC( "glActiveTextureARB", gl_ActiveTexture ),
	PROC( "glAlphaFunc", gl_AlphaFunc ),
	PROC( "glBegin", gl_Begin ),
	PROC( "glBindTexture", gl_BindTexture ),
	PROC( "glBlendFunc", gl_BlendFunc ),
	PROC( "glClear", gl_Clear ),
	PROC( "glClearColor", gl_ClearColor ),
	PROC( "glClearDepth", gl_ClearDepth ),
	PROC( "glClearStencil", gl_ClearStencil ),
	PROC( "glClientActiveTexture", gl_ClientActiveTexture ),
	PROC( "glClientActiveTextureARB", gl_ClientActiveTexture ),
	PROC( "glColor3f", gl_Color3f ),
	PROC( "glColor3fv", gl_Color3fv ),
	PROC( "glColor3ub", gl_Color3ub ),
	PROC( "glColor4f", gl_Color4f ),
	PROC( "glColor4fv", gl_Color4fv ),
	PROC( "glColor4ub", gl_Color4ub ),
	PROC( "glColor4ubv", gl_Color4ubv ),
	PROC( "glColorMask", gl_ColorMask ),
	PROC( "glColorPointer", gl_ColorPointer ),
	PROC( "glCullFace", gl_CullFace ),
	PROC( "glDeleteTextures", gl_DeleteTextures ),
	PROC( "glDepthFunc", gl_DepthFunc ),
	PROC( "glDepthMask", gl_DepthMask ),
	PROC( "glDepthRange", gl_DepthRange ),
	PROC( "glDisable", gl_Disable ),
	PROC( "glDisableClientState", gl_DisableClientState ),
	PROC( "glDrawArrays", gl_DrawArrays ),
	PROC( "glDrawBuffer", gl_DrawBuffer ),
	PROC( "glDrawElements", gl_DrawElements ),
	PROC( "glDrawRangeElements", gl_DrawRangeElements ),
	PROC( "glDrawRangeElementsEXT", gl_DrawRangeElements ),
	PROC( "glEnable", gl_Enable ),
	PROC( "glEnableClientState", gl_EnableClientState ),
	PROC( "glEnd", gl_End ),
	PROC( "glFinish", gl_Finish ),
	PROC( "glFlush", gl_Flush ),
	PROC( "glFogf", gl_Fogf ),
	PROC( "glFogfv", gl_Fogfv ),
	PROC( "glFogi", gl_Fogi ),
	PROC( "glFrontFace", gl_FrontFace ),
	PROC( "glFrustum", gl_Frustum ),
	PROC( "glGenTextures", gl_GenTextures ),
	PROC( "glGetBooleanv", gl_GetBooleanv ),
	PROC( "glGetError", gl_GetError ),
	PROC( "glGetFloatv", gl_GetFloatv ),
	PROC( "glGetIntegerv", gl_GetIntegerv ),
	PROC( "glGetString", gl_GetString ),
	PROC( "glHint", gl_Hint ),
	PROC( "glIsEnabled", gl_IsEnabled ),
	PROC( "glIsTexture", gl_IsTexture ),
	PROC( "glLineWidth", gl_LineWidth ),
	PROC( "glLoadIdentity", gl_LoadIdentity ),
	PROC( "glLoadMatrixf", gl_LoadMatrixf ),
	PROC( "glMatrixMode", gl_MatrixMode ),
	PROC( "glMultMatrixf", gl_MultMatrixf ),
	PROC( "glMultiTexCoord1f", gl_MultiTexCoord1f ),
	PROC( "glMultiTexCoord2f", gl_MultiTexCoord2f ),
	PROC( "glMultiTexCoord3f", gl_MultiTexCoord3f ),
	PROC( "glMultiTexCoord4f", gl_MultiTexCoord4f ),
	PROC( "glNormal3f", gl_Normal3f ),
	PROC( "glNormal3fv", gl_Normal3fv ),
	PROC( "glNormalPointer", gl_NormalPointer ),
	PROC( "glOrtho", gl_Ortho ),
	PROC( "glPixelStoref", gl_PixelStoref ),
	PROC( "glPixelStorei", gl_PixelStorei ),
	PROC( "glPointSize", gl_PointSize ),
	PROC( "glPolygonMode", gl_PolygonMode ),
	PROC( "glPolygonOffset", gl_PolygonOffset ),
	PROC( "glReadBuffer", gl_ReadBuffer ),
	PROC( "glReadPixels", gl_ReadPixels ),
	PROC( "glRotatef", gl_Rotatef ),
	PROC( "glScalef", gl_Scalef ),
	PROC( "glScissor", gl_Scissor ),
	PROC( "glShadeModel", gl_ShadeModel ),
	PROC( "glStencilFunc", gl_StencilFunc ),
	PROC( "glStencilMask", gl_StencilMask ),
	PROC( "glStencilOp", gl_StencilOp ),
	PROC( "glTexCoord1f", gl_TexCoord1f ),
	PROC( "glTexCoord2f", gl_TexCoord2f ),
	PROC( "glTexCoord2fv", gl_TexCoord2fv ),
	PROC( "glTexCoord3f", gl_TexCoord3f ),
	PROC( "glTexCoord3fv", gl_TexCoord3fv ),
	PROC( "glTexCoord4f", gl_TexCoord4f ),
	PROC( "glTexCoordPointer", gl_TexCoordPointer ),
	PROC( "glTexEnvf", gl_TexEnvf ),
	PROC( "glTexEnvfv", gl_TexEnvfv ),
	PROC( "glTexEnvi", gl_TexEnvi ),
	PROC( "glTexGeni", gl_TexGeni ),
	PROC( "glTexImage1D", gl_TexImage1D ),
	PROC( "glTexImage2D", gl_TexImage2D ),
	PROC( "glTexParameterf", gl_TexParameterf ),
	PROC( "glTexParameterfv", gl_TexParameterfv ),
	PROC( "glTexParameteri", gl_TexParameteri ),
	PROC( "glTexSubImage1D", gl_TexSubImage1D ),
	PROC( "glTexSubImage2D", gl_TexSubImage2D ),
	PROC( "glTranslatef", gl_Translatef ),
	PROC( "glVertex2f", gl_Vertex2f ),
	PROC( "glVertex3f", gl_Vertex3f ),
	PROC( "glVertex3fv", gl_Vertex3fv ),
	PROC( "glVertexPointer", gl_VertexPointer ),
	PROC( "glViewport", gl_Viewport ),
};

void *MTL_ShimGetProcAddress( const char *name )
{
	for( size_t i = 0; i < sizeof( procs ) / sizeof( procs[0] ); i++ )
	{
		if( !strcmp( procs[i].name, name ))
			return procs[i].func;
	}
	return NULL;
}

const char *MTL_ShimDeviceName( void )
{
	return renderer_name;
}

/*
==============================================================================

Start and end

==============================================================================
*/
static void reset_state( void )
{
	memset( &gs, 0, sizeof( gs ));
	gs.blend_src = GL_ONE;
	gs.blend_dst = GL_ZERO;
	gs.depth_func = GL_LESS;
	gs.depth_mask = true;
	gs.depth_far = 1.0f;
	gs.color_mask[0] = gs.color_mask[1] = gs.color_mask[2] = gs.color_mask[3] = true;
	gs.cull_face = GL_BACK;
	gs.front_face = GL_CCW;
	gs.polygon_mode = GL_FILL;
	gs.alpha_func = GL_ALWAYS;
	gs.fog_mode = GL_EXP;
	gs.fog_density = 1.0f;
	gs.fog_end = 1.0f;
	gs.stencil_func = GL_ALWAYS;
	gs.stencil_vmask = gs.stencil_wmask = ~0u;
	gs.stencil_fail = gs.stencil_zfail = gs.stencil_zpass = GL_KEEP;
	gs.point_size = 1.0f;
	memcpy( gs.mv, identity, sizeof( identity ));
	memcpy( gs.proj, identity, sizeof( identity ));
	for( int u = 0; u < MAX_UNITS; u++ )
	{
		gs.env_mode[u] = GL_MODULATE;
		gs.combine_rgb[u] = GL_MODULATE;
		gs.src0_rgb[u] = GL_PREVIOUS_ARB;
		gs.rgb_scale[u] = 1.0f;
		memcpy( gs.texm[u], identity, sizeof( identity ));
		gs.tex_ident[u] = true;
	}
	dirty = true;

	matrix_mode = GL_MODELVIEW;
	active_unit = client_unit = 0;
	memset( clear_color, 0, sizeof( clear_color ));
	clear_depth = 1.0f;
	clear_stencil = 0;
	unpack_align = pack_align = 4;
	cur_color[0] = cur_color[1] = cur_color[2] = cur_color[3] = 1.0f;
	memset( cur_tc, 0, sizeof( cur_tc ));
	memset( &va_vertex, 0, sizeof( va_vertex ));
	memset( &va_color, 0, sizeof( va_color ));
	memset( va_tc, 0, sizeof( va_tc ));
	viewport_set = false;
	in_begin = false;
	imm_count = 0;
	bidx_count = 0;
	pending_clear = 0;
}

static bool make_shaders( void )
{
	NSError *err = nil;
	id<MTLLibrary> lib;
	MTLCompileOptions *opts = [MTLCompileOptions new];

	// as close to OpenGL's results as it gets
	if( @available( macOS 15.0, * ))
		opts.mathMode = MTLMathModeSafe;
	else
		opts.fastMathEnabled = NO;
	lib = [device newLibraryWithSource:@( mtl_shader_source ) options:opts error:&err];
	if( !lib )
	{
		LOG( "can't compile the shaders: %s\n", err.localizedDescription.UTF8String );
		return false;
	}

	ff_vs = [lib newFunctionWithName:@"ff_vertex"];
	ff_fs = [lib newFunctionWithName:@"ff_fragment"];
	clear_vs = [lib newFunctionWithName:@"clear_vertex"];
	clear_fs = [lib newFunctionWithName:@"clear_fragment"];
	if( !ff_vs || !ff_fs || !clear_vs || !clear_fs )
	{
		LOG( "the shaders lack a function\n" );
		return false;
	}

	vdesc = [MTLVertexDescriptor vertexDescriptor];
	vdesc.attributes[0].format = MTLVertexFormatFloat3;
	vdesc.attributes[0].offset = offsetof( vert_t, pos );
	vdesc.attributes[1].format = MTLVertexFormatFloat4;
	vdesc.attributes[1].offset = offsetof( vert_t, color );
	vdesc.attributes[2].format = MTLVertexFormatFloat2;
	vdesc.attributes[2].offset = offsetof( vert_t, tc[0] );
	vdesc.attributes[3].format = MTLVertexFormatFloat2;
	vdesc.attributes[3].offset = offsetof( vert_t, tc[1] );
	for( int i = 0; i < 4; i++ )
		vdesc.attributes[i].bufferIndex = 0;
	vdesc.layouts[0].stride = sizeof( vert_t );
	return true;
}

int MTL_ShimInit( void *window, void (*log)( const char *fmt, ... ))
{
	void *(*create_view)( void * ) = (void *(*)( void * ))dlsym( RTLD_DEFAULT, "SDL_Metal_CreateView" );
	void *(*get_layer)( void * ) = (void *(*)( void * ))dlsym( RTLD_DEFAULT, "SDL_Metal_GetLayer" );

	shim_log = log;
	stats_on = getenv( "MTL_SHIM_STATS" ) != NULL;
	// MTL_SHIM_WAITING=n, for tests: without vsync, a frame is drawn for the screen while fewer than n
	// frames wait for it (2); 0: always, waiting for a window buffer if none is free
	if( getenv( "MTL_SHIM_WAITING" ))
		waiting_limit = atoi( getenv( "MTL_SHIM_WAITING" ));
	// MTL_SHIM_MOVE=s, for tests: moves the window onto the next screen that long after the start
	if( getenv( "MTL_SHIM_MOVE" ) && move_at < 0.0 )
		move_at = CACurrentMediaTime() + atof( getenv( "MTL_SHIM_MOVE" ));
	if( getenv( "MTL_SHIM_PACELOG" ) && !pace_log )
		pace_log = fopen( getenv( "MTL_SHIM_PACELOG" ), "w" );
	if( pace_log )
		setvbuf( pace_log, NULL, _IOLBF, 0 ); // a line a frame, kept when the game is killed
	memset( &stats, 0, sizeof( stats ));

	@autoreleasepool
	{
		if( !create_view || !get_layer )
		{
			LOG( "SDL has no Metal views\n" );
			return 0;
		}

		device = MTLCreateSystemDefaultDevice();
		if( !device )
		{
			LOG( "no Metal device\n" );
			return 0;
		}

		sdl_view = create_view( window );
		if( !sdl_view )
		{
			LOG( "can't make a Metal view in the window\n" );
			return 0;
		}

		layer = (__bridge CAMetalLayer *)get_layer( sdl_view );
		layer.device = device;
		layer.pixelFormat = COLOR_FORMAT;
		layer.framebufferOnly = NO; // glReadPixels copies from it
		layer.opaque = YES;
		layer.maximumDrawableCount = DRAWABLES;
		layer.displaySyncEnabled = vsync_on;

		queue = [device newCommandQueue];
		if( !make_shaders( ))
			return 0;

		pipelines = [NSMutableDictionary new];
		depth_states = [NSMutableDictionary new];
		samplers = [NSMutableDictionary new];
		for( int i = 0; i < FRAMES; i++ )
		{
			varena[i] = (arena_t){ [NSMutableArray new], 0, 0, sizeof( vert_t ), VCHUNK };
			iarena[i] = (arena_t){ [NSMutableArray new], 0, 0, sizeof( uint32_t ), ICHUNK };
		}
		frame_sem = dispatch_semaphore_create( FRAMES );

		{
			uint32_t px = 0xffffffff;
			MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:1 height:1 mipmapped:NO];
			MTLSamplerDescriptor *sd = [MTLSamplerDescriptor new];

			d.usage = MTLTextureUsageShaderRead;
			white = [device newTextureWithDescriptor:d];
			[white replaceRegion:MTLRegionMake2D( 0, 0, 1, 1 ) mipmapLevel:0 withBytes:&px bytesPerRow:4];
			white_sampler = [device newSamplerStateWithDescriptor:sd];
		}

		snprintf( renderer_name, sizeof( renderer_name ), "Metal: %s", device.name.UTF8String );
	}

	reset_state();
	in_frame = restart_load = false;

	// pace.presented and pace.shown keep counting over a restart of the renderer: a handler of
	// the renderer before may still come
	{
		// MTL_SHIM_BUFFERS=2 in the environment: two window buffers with vsync, for tests
		const char *count = getenv( "MTL_SHIM_BUFFERS" );

		buffers = count && atoi( count ) == 2 ? 2 : DRAWABLES;
		// MTL_SHIM_OFF_BUFFERS=2: two without vsync, for tests
		count = getenv( "MTL_SHIM_OFF_BUFFERS" );
		off_buffers = count && atoi( count ) == 2 ? 2 : DRAWABLES;
		layer.maximumDrawableCount = vsync_on ? buffers : off_buffers;
		ahead = nil;
		ahead_taken = closing = was_visible = false;
		frame_delayed = 0.0;
		frame_start = -1.0;
		pthread_mutex_lock( &pace_lock );
		pace.refresh = 0.0;
		pace.fd_works = 0;
		pthread_mutex_unlock( &pace_lock );
		if( stats_on )
		{
			double period = MTL_ScreenPeriod( sdl_view );

			pthread_mutex_lock( &pace_lock );
			pace.period = period;
			pace.last_shown = 0.0;
			pthread_mutex_unlock( &pace_lock );
		}
	}

	LOG( "drawing with %s\n", renderer_name );
	return 1;
}

// see "Frame delay": with vsync, once the buffer for the next frame came, holds the game until as
// late in the refresh as the last frames allow. Returns how long it held it
static double frame_delay( void )
{
	static double fixed = -1.0; // MTL_SHIM_DELAY=ms: always that long after the refresh, for tests
	double period = MTL_ScreenPeriod( sdl_view ), now = CACurrentMediaTime();
	double refresh, work = 0.0, reserve, delay, wake, last;
	uint64_t works;

	if( fixed < 0.0 )
		fixed = getenv( "MTL_SHIM_DELAY" ) ? atof( getenv( "MTL_SHIM_DELAY" )) / 1e3 : 0.0;

	pthread_mutex_lock( &pace_lock );
	pace.fd_period = period;
	refresh = pace.refresh;
	works = pace.fd_works;
	for( int i = 0; i < FD_FRAMES && i < (int)works; i++ )
		work = fmax( work, pace.fd_work[i] );
	// back by 0.25 ms a second
	if( pace.fd_reserve < FD_RESERVE )
		pace.fd_reserve = FD_RESERVE;
	else if( now - pace.fd_late_at > FD_HOLD )
		pace.fd_reserve = fmax( FD_RESERVE, pace.fd_reserve - 0.00025 * period );
	reserve = pace.fd_reserve;
	pthread_mutex_unlock( &pace_lock );

	frame_start = -1.0;
	if( period <= 0.0 || refresh <= 0.0 || now < refresh )
		return 0.0;
	// the refresh that began last, counted on from the newest one the handlers saw
	last = refresh + floor(( now - refresh ) / period ) * period;
	frame_start = now - last;
	if( works < FD_FRAMES / 4 )
		return 0.0;
	delay = fixed > 0.0 ? fixed : fmin( period - reserve - work, 0.75 * period );
	wake = last + delay;
	if( delay <= 0.0 || wake <= now )
		return 0.0;
	usleep( (useconds_t)(( wake - now ) * 1e6 ));
	frame_start = delay;
	return wake - now;
}

// the engine's render size, from ref_gl before each MTL_ShimEndFrame. The window's pixels, but in
// full screen on a screen macOS draws at more pixels than its panel has: then the panel's, and the
// display scales the buffers (the engine's VID_ScreenPixels)
void MTL_ShimSetSize( int width, int height )
{
	want_w = width;
	want_h = height;
	set_size();
}

void MTL_ShimEndFrame( int vsync, int frame_delay_cvar )
{
	frame_delay_on = frame_delay_cvar != 0;

	if( move_at > 0.0 && CACurrentMediaTime() >= move_at && sdl_view )
	{
		move_at = 0.0;
		LOG( "MTL_SHIM_MOVE: %s the window to the next screen, %d frames waiting for the screen\n",
			MTL_MoveToNextScreen( sdl_view ) ? "moved" : "couldn't move", pace_waiting() );
	}

	if(( vsync != 0 ) != vsync_on )
	{
		vsync_on = vsync != 0;
		layer.displaySyncEnabled = vsync_on;
		if( buffers != DRAWABLES )
			layer.maximumDrawableCount = vsync_on ? buffers : off_buffers;
	}

	if( !in_frame )
		return;

	// what the handlers below need of this frame
	double begun = frame_begin;
	// from when the game was let go for it, and how long it was held before (frame delay)
	double went = frame_let_go > 0.0 ? frame_let_go : begun, delayed = frame_delayed, start = frame_start;
	double drawn = CACurrentMediaTime() - frame_begin - frame_waited;
	uint64_t n = 0;

	stats.cpu += drawn;
	if( pending_clear )
		begin_encoder();
	end_encoder( false );
	if( !cmd )
		cmd = [queue commandBuffer];

	if( drawable )
	{
		bool timed = stats_on || pace_log;
		__typeof__( pace.trace[0] ) old = { 0 };

		pthread_mutex_lock( &pace_lock );
		n = ++pace.presented;
		pace.given_at[n % GIVEN_RING] = CACurrentMediaTime();
		if( timed )
		{
			__typeof__( pace.trace[0] ) *f = &pace.trace[n % PACE_TRACE];

			old = *f;
			memset( f, 0, sizeof( *f ));
			f->n = n;
			f->begun = begun;
			f->let_go = frame_let_go;
			f->delayed = delayed;
			f->buffer = frame_waited;
			f->drawn = drawn;
			f->pipes = pipes_made;
			f->tex_new = textures_made;
			f->tex_bytes = texture_bytes;
			f->draws = draws_made;
		}
		pthread_mutex_unlock( &pace_lock );
		if( pace_log && old.n )
			pace_write( &old );
		[drawable addPresentedHandler:^( id<MTLDrawable> d ) {
			// on the clock of CACurrentMediaTime; 0 when the screen never showed the frame
			double t = d.presentedTime, now = CACurrentMediaTime();

			pthread_mutex_lock( &pace_lock );
			if( n > pace.shown )
				pace.shown = n;
			if( t > 0.0 )
			{
				// a refresh late, with the game held for it and done within the reserve or after it
				// (see "Frame delay"): more reserve. Not known when it was done: counted too
				bool known = pace.fd_recent_n[n % FD_RECENT] == n;
				double done_at = known ? start + pace.fd_recent_work[n % FD_RECENT] : 1e9;

				if( delayed > 0.0 && pace.refresh > 0.0 && pace.fd_period > 0.0 && t - pace.refresh > 1.5 * pace.fd_period
					&& done_at > pace.fd_period - pace.fd_reserve )
				{
					pace.fd_reserve = fmin( pace.fd_reserve + 0.001, 0.5 * pace.fd_period );
					pace.fd_late_at = t;
					pace.fd_late++;
				}
				if( t > pace.refresh )
					pace.refresh = t;
			}
			if( timed && t > 0.0 )
			{
				if( t > pace.last_shown )
				{
					double gap = pace.last_shown > 0.0 ? t - pace.last_shown : 0.0;

					if( gap > pace.s_gap )
						pace.s_gap = gap;
					if( pace.period > 0.0 && gap > 1.5 * pace.period )
					{
						pace.s_gaps += (uint64_t)( gap / pace.period + 0.5 ) - 1;
						if( !pace.s_slow && pace.s_prints < 3 )
						{
							pace.s_slow = n;
							pace.s_prints++;
						}
					}
					if( pace.last_shown > 0.0 && gap < 0.25 )
					{
						double err = fabs(( begun - pace.last_begun ) - gap );

						pace.s_anim += err;
						pace.s_anim_n++;
						if( err > pace.s_anim_max )
							pace.s_anim_max = err;
						if( err > 0.004 )
							pace.s_anim_big++;
					}
					pace.last_shown = t;
					pace.last_begun = begun;
				}
				pace.s_frames++;
				pace.s_delay += t - begun;
				pace.s_handler += now - t;
				if( pace.trace[n % PACE_TRACE].n == n )
				{
					pace.trace[n % PACE_TRACE].shown = t;
					pace.trace[n % PACE_TRACE].handler = now;
				}
			}
			pthread_mutex_unlock( &pace_lock );
		}];
		[cmd presentDrawable:drawable];
	}

	dispatch_semaphore_t sem = frame_sem;
	bool timed = ( stats_on || pace_log ) && n;
	uint64_t serial = cmd_serial++;
	[cmd addCompletedHandler:^( id<MTLCommandBuffer> b ) {
		double gpu = b.GPUEndTime > b.GPUStartTime ? b.GPUEndTime - b.GPUStartTime : 0.0;

		gpu_ns += (uint64_t)( gpu * 1e9 );
		if( b.GPUEndTime > went )
		{
			pthread_mutex_lock( &pace_lock );
			pace.fd_work[pace.fd_works++ % FD_FRAMES] = b.GPUEndTime - went;
			pace.fd_recent_n[n % FD_RECENT] = n;
			pace.fd_recent_work[n % FD_RECENT] = b.GPUEndTime - went;
			pthread_mutex_unlock( &pace_lock );
		}
		if( timed )
		{
			pthread_mutex_lock( &pace_lock );
			if( pace.trace[n % PACE_TRACE].n == n )
			{
				pace.trace[n % PACE_TRACE].done = b.GPUEndTime;
				pace.trace[n % PACE_TRACE].gpu = gpu;
			}
			pthread_mutex_unlock( &pace_lock );
		}
		atomic_store( &done_serial, serial );
		dispatch_semaphore_signal( sem );
	}];
	[cmd commit];

	cmd = nil;
	drawable = nil;
	color_rt = nil;
	in_frame = restart_load = false;
	pending_clear = 0;
	bidx_count = 0;
	objc_autoreleasePoolPop( frame_pool );
	frame_pool = NULL;

	// With vsync the buffer for the next frame is taken now, and this is where the game waits for
	// the screen (see "Pacing with vsync"): the engine reads the player's input right after this,
	// so the wait comes before the input and not between it and the picture. Frame delay then holds
	// the game some more, see "Frame delay".
	double waited = 0.0;

	frame_delayed = 0.0;
	frame_start = -1.0;
	if( vsync_on && !closing )
	{
		double t0 = CACurrentMediaTime();

		if( window_shows( ))
		{
			@autoreleasepool
			{
				ahead = [layer nextDrawable];
			}
			ahead_taken = true;

			if( frame_delay_on )
				frame_delayed = frame_delay();
		}
		else
		{
			// no part of the window is on a screen: there is no buffer to wait for, and the
			// game keeps about the rate it had
			double period = MTL_ScreenPeriod( sdl_view );

			usleep( (useconds_t)(( period > 0.0 ? period : 1.0 / 60 ) * 1e6 ));
		}
		let_go = CACurrentMediaTime();
		waited = let_go - t0;
		stats.wait_ahead += waited;
	}

	if( !stats_on && !pace_log )
		return;

	if( n )
	{
		pthread_mutex_lock( &pace_lock );
		if( pace.trace[n % PACE_TRACE].n == n )
			pace.trace[n % PACE_TRACE].waited = waited;
		pthread_mutex_unlock( &pace_lock );
	}
	if( !stats_on )
		return;
	pace_print_slow();

	if( ++stats.frames == 500 )
	{
		double now = CACurrentMediaTime(), frames = (double)stats.frames;
		// the screen the window is on now, for the count of refreshes without a new frame
		double period = MTL_ScreenPeriod( sdl_view );

		pthread_mutex_lock( &pace_lock );
		double shown = (double)pace.s_frames, delay = pace.s_delay, handler = pace.s_handler, gap = pace.s_gap;
		unsigned gaps = (unsigned)pace.s_gaps;
		double anim = pace.s_anim_n ? pace.s_anim / pace.s_anim_n : 0.0, anim_max = pace.s_anim_max;
		unsigned anim_big = (unsigned)pace.s_anim_big;

		pace.s_anim = pace.s_anim_max = 0.0;
		pace.s_anim_n = pace.s_anim_big = 0;

		pace.s_frames = pace.s_gaps = 0;
		pace.s_delay = pace.s_handler = pace.s_gap = 0.0;
		pace.s_prints = 0;
		pace.period = period;
		int waiting = (int)( pace.presented - pace.shown );
		pthread_mutex_unlock( &pace_lock );

		if( stats.last > 0.0 )
		{
			LOG( "%.0f fps, per frame: %.0f primitives, %.0f draws, %.0f state changes, %.0f vertices, GPU %.2f ms, CPU %.2f ms, "
				"waited %.2f ms for the GPU, %.2f ms for a window buffer at its start, %.2f ms for the next frame's, %.0f%% not shown; "
				"on screen %.1f ms after drawing began (let go %.1f ms before that, handler %.1f ms after), "
				"%u refreshes without a new frame (longest gap %.1f ms), animation error %.2f ms (largest %.1f ms, %u over 4 ms), "
				"%d window buffers, %.0f Hz screen%s, %d frames waiting for the screen, %llu never reported, drawn at %dx%d\n",
				frames / ( now - stats.last ), stats.prims / frames, stats.draws / frames, stats.applies / frames, stats.verts / frames,
				gpu_ns / frames / 1e6, stats.cpu / frames * 1e3,
				stats.wait_gpu / frames * 1e3, stats.wait / frames * 1e3, stats.wait_ahead / frames * 1e3, stats.unshown * 100.0 / frames,
				shown > 0.0 ? delay / shown * 1e3 : 0.0, stats.ahead ? stats.lead / stats.ahead * 1e3 : 0.0,
				shown > 0.0 ? handler / shown * 1e3 : 0.0, gaps, gap * 1e3,
				anim * 1e3, anim_max * 1e3, anim_big,
				(int)layer.maximumDrawableCount, period > 0.0 ? 1.0 / period : 0.0, vsync_on ? "" : " (vsync is off)", waiting, (unsigned long long)stats.lost , (int)layer.drawableSize.width, (int)layer.drawableSize.height );
		}
		memset( &stats, 0, sizeof( stats ));
		gpu_ns = 0;
		stats.last = now;
	}
}


void MTL_ShimShutdown( void )
{
	void (*destroy_view)( void * ) = (void (*)( void * ))dlsym( RTLD_DEFAULT, "SDL_Metal_DestroyView" );

	if( !device )
		return;

	closing = true; // no buffer is taken for a frame after this one
	if( in_frame )
		MTL_ShimEndFrame( vsync_on, frame_delay_on );
	ahead = nil;
	ahead_taken = false;

	// wait for the GPU to finish every frame
	for( int i = 0; i < FRAMES; i++ )
		dispatch_semaphore_wait( frame_sem, DISPATCH_TIME_FOREVER );
	for( int i = 0; i < FRAMES; i++ )
		dispatch_semaphore_signal( frame_sem );

	for( int i = 0; i < num_textures; i++ )
	{
		if( !textures[i] )
			continue;
		free_texture_data( textures[i] );
		textures[i]->tex = nil;
		textures[i]->sampler = nil;
		free( textures[i] );
	}
	free( textures );
	textures = NULL;
	num_textures = 0;

	free( imm ); imm = NULL; imm_cap = 0;
	free( bidx ); bidx = NULL; bidx_cap = 0;
	free( gather_buf ); gather_buf = NULL; gather_cap = 0;
	free( map_buf ); map_buf = NULL; map_cap = 0;

	for( int i = 0; i < FRAMES; i++ )
	{
		varena[i].bufs = nil;
		iarena[i].bufs = nil;
	}
	pipelines = nil;
	depth_states = nil;
	samplers = nil;
	white = nil;
	white_sampler = nil;
	depth_tex = nil;
	offscreen = nil;
	color_rt = nil;
	ff_vs = ff_fs = clear_vs = clear_fs = nil;
	vdesc = nil;
	queue = nil;
	layer = nil;
	if( sdl_view && destroy_view )
		destroy_view( sdl_view );
	sdl_view = NULL;
	device = nil;
	frame_sem = nil;

	// frames the screen still holds are none of the next renderer's
	pthread_mutex_lock( &pace_lock );
	pace.shown = pace.presented;
	pace.last_shown = 0.0;
	pthread_mutex_unlock( &pace_lock );
}
