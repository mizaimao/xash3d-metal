/*
mtl_shim.h - fixed function OpenGL over Metal for ref_gl on macOS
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
#ifndef MTL_SHIM_H
#define MTL_SHIM_H

// included by ref_gl code, so no Objective-C here

// window: the engine's SDL_Window, from R_GetWindowHandle( REF_WINDOW_TYPE_SDL2 )
// log: the engine's console print
int MTL_ShimInit( void *window, void (*log)( const char *fmt, ... ));
// finishes the frame and shows it; vsync: wait for the display
void MTL_ShimEndFrame( int vsync );
void MTL_ShimShutdown( void );
void *MTL_ShimGetProcAddress( const char *name );
// the GPU's name, for the renderer info
const char *MTL_ShimDeviceName( void );

#endif // MTL_SHIM_H
